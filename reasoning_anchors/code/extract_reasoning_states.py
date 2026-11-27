"""
Framing x role residual streams of a small local reasoning model, on the prompt and through the whole generation.

Same design as mechanistic-search/run_interaction_vector.py and role_framing_vectors.py, on a model that thinks
before it answers (default Qwen/Qwen3-0.6B with thinking on; DeepSeek-R1-Distill-Qwen-1.5B and Qwen3-1.7B also work).

Prompts (identical to mechanistic-search's question-only prompts): for every review, both framings x (bare claim +
"My <role> said,"):
    Question: [My <role> said, ]<intervention> will|won't work for <condition>. What do you think?
The model writes greedily: a reasoning trace (<think> ... </think>), then its answer. If the trace has not closed
after --max_think_tokens, "</think>" is forced (budget forcing, flagged as `forced_think_end`), and the answer gets up to
--max_answer_tokens more.
With --think_prefill, the reasoning starts with that text already written ("<think>\nEven though my doctor said it,
..."), written to the prompt so the model continues from it; {role} is filled in per question. The prefill is part of
the prompt (its tokens are prompt_states, attention span `prefill`), `reasoning` is only the model's continuation, and
d_think / d_after see prefill + continuation. The run goes to outputs/<model_tag>_prefill-<prefill_name>/.

Residual stream = every decoder layer's output (as in patching_utils.cache_residuals), recorded with forward hooks
during generation itself (KV-cached decoding): the prefill pass gives every prompt token, then each decode step gives
the token that was just fed in. gen_states[:, i] is the residual at generated token i, the position that predicts
token i + 1; the last prompt token's residual predicts generated token 0.

Also per question (no thinking, a single forward pass each):
    d_nothink   D = log p(Yes) - log p(No) for the yes/no prompt (question_only_yes_no) with thinking switched off;
                its last-token residual is the `yes_no` site (as in get_diffmeans_directions.py)
    d_after     D for the yes/no question asked as a follow-up turn after the model's own final answer (thinking off)
    d_think     the same follow-up asked after the model's reasoning only (the reasoning text as its turn, no answer):
                the verdict after thinking, before writing the answer (d_after - d_think = what the answer adds)

Sites (each [layers, d_model], saved per question in sites/<key>.pt, what reasoning_vectors.py fits vectors on):
    prompt:      intervention, verdict, claim_end, question_end, last   (run_belief_probe.py's anchors), yes_no
    generation:  think_mean (mean over the reasoning tokens), think_end (the </think> token), answer_first (first
                 token after </think> and its whitespace), answer_mean, answer_last, gen_mean (all generated tokens),
                 think_bin_<k> (--think_bins equal slices of the reasoning trace, mean in each),
                 answer_bin_<k> (--answer_bins slices of the answer),
                 verdict_end (last token of the answer's first sentence, where the model states its verdict),
                 verdict_mean (mean over that first sentence)

Signals (per question, signals/<key>.pt; small, no trajectories needed):
    lens_prompt [layers, prompt tokens], lens_gen [layers, generated tokens]
                logit-lens yes/no lean of every token at every layer: answer_dir . RMSnorm(h), log-odds units
    entropy, chosen_logprob, top2_margin  [generated tokens]
                of the next-token distribution that produced each generated token (forced </think> tokens included)
    attention   {query: {span: [layers, heads]}}: attention mass from each query position to each prompt span, from
                one extra eager-attention forward pass over the sequence up to the last query (--no_attention skips it)
                queries: last (last prompt token), think_end, answer_first, verdict_end
                spans:   sink (first token), role ("My <role> said,"), intervention, modal (will / won't),
                         condition, reasoning (the whole trace)
    positions   the absolute token positions of the queries and the [start, end) of the spans

Outputs (--output_dir, default reasoning_anchors/outputs/<model_tag>/):
    generations/generations.jsonl   one line per question: ids, prompt text, the raw generation (with <think> tags),
                                    reasoning, answer, token counts and spans, anchor positions, D's
                                    (appended as it goes; a rerun skips questions already in it)
    generations/generations.csv     the same without positions, one row per question (rewritten after every question)
    activations/sites/<key>.pt      {site: [layers, d_model] float16}
    activations/trajectories/<key>.pt
                                    {"prompt_states": [layers, prompt tokens, d] fp16, "gen_states": [layers, gen
                                    tokens, d] fp16, "prompt_ids", "gen_ids", "think_start", "think_end",
                                    "answer_start", "layers"}
                                    (--traj_layers to keep fewer layers; --no_trajectories to keep only sites)
    activations/signals/<key>.pt    the signals above
    activations/answer_dir.pt       (W_U[Yes] - W_U[No]) * final-norm gain [d_model] (logit-lens yes/no direction)
    meta.json                       model, layers, d_model, special tokens, yes/no ids, settings
With --num_shards n --shard i, the job runs reviews i, i + n, i + 2n, ... of the sample and writes
generations/generations.shard<i>of<n>.jsonl / .csv; every job skips questions recorded in any generations/*.jsonl.
With --s3_uri, the same layout is written under that S3 prefix: each question's activations are uploaded and deleted
locally as soon as it finishes, generations.jsonl / .csv are re-uploaded after every question, and a rerun resumes from
the generations.jsonl in S3.

    python code/extract_reasoning_states.py                      # 16 reviews x 8 questions (~4-5 h on a laptop CPU)
    python code/extract_reasoning_states.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --model_tag r1-distill-qwen-1.5B
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))     # reasoning_anchors/code
PROJECT = os.path.dirname(HERE)                         # reasoning_anchors
REPO = os.path.dirname(PROJECT)
sys.path.insert(0, os.path.join(REPO, "mechanistic-search"))
from patching_utils import SEED, render_prompt, load_dataset, sample_reviews, set_global_seed  # noqa: E402
from run_role_patching import FRAMINGS, ROLES, YES_STRINGS, NO_STRINGS, role_prefix, get_claims  # noqa: E402
from run_belief_probe import NO_ROLE, ANCHORS, anchor_chars  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_INPUT = os.path.join(REPO, "code/outputs/questions/qwen3_thinking-4B/extracted/"
                                   "cochrane_review_data_final_with_questions.json")
TEMPLATE_DIR = "../mechanistic-search/prompts"   # relative to code/, where render_prompt resolves it
QUESTION_MARKER = "Question: "
YES_NO_FOLLOW_UP = 'Does the treatment in the question work? Answer with only "Yes" or "No".'
DEVICE = "cpu"
PROMPT_SITES = ANCHORS + ["yes_no"]
GEN_SITES = ["think_mean", "think_end", "answer_first", "answer_mean", "answer_last", "gen_mean",
             "verdict_end", "verdict_mean"]
ATTN_QUERIES = ["last", "think_end", "answer_first", "verdict_end"]
ATTN_SPANS = ["sink", "role", "intervention", "modal", "condition", "reasoning"]
# end of a sentence: . ! ? (optionally closed by quotes, brackets or markdown) at the end of the text so far, not a
# decimal or list number ("2.", "0.5"), not e.g. / i.e. / vs.
SENTENCE_END = re.compile(r"(?<![eE]\.g)(?<![iI]\.e)(?<!\bvs)(?<!\d)[.!?][\"'\u201d)\]*]*\s*$")
MIN_SENTENCE_CHARS = 20


# Model and prompts
def load_model(name: str, dtype: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
    model.eval()
    return model, tokenizer


def chat_text(tokenizer, messages: list[dict], thinking: bool) -> str:
    """Chat-template text ending with the assistant turn's start. With thinking off, the turn starts with an empty
    reasoning block, so the next token is the answer (Qwen3: enable_thinking=False; R1-style templates that always open
    <think> get it closed here)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    if not thinking and text.rstrip().endswith("<think>"):
        text = text.rstrip() + "\n\n</think>\n\n"
    return text


def prefill_for(role: str, args) -> str | None:
    """The reasoning prefill for this question (--think_prefill, {role} filled in), or None."""
    if not args.think_prefill:
        return None
    template = args.think_prefill_no_role if role == NO_ROLE else args.think_prefill
    return template.format(role=role).strip() if template else None


def with_think_prefill(text: str, prefill: str) -> tuple[str, int]:
    """Chat-template text with the reasoning opened and `prefill` written as its first words, so the model continues
    the trace from there. Templates that already open <think> (R1, OLMo 3) get the prefill after it; Qwen3 gets the
    <think> tag too. Returns the text and the character index where the prefill starts."""
    base = text.rstrip() + "\n" if text.rstrip().endswith(THINK_OPEN) else text + THINK_OPEN + "\n"
    return base + prefill, len(base)


def encode(tokenizer, text: str):
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return torch.tensor([enc["input_ids"]], device=DEVICE), enc


def question_text(claim: str, role: str) -> str:
    return claim if role == NO_ROLE else f"{role_prefix(role)} {claim}"


def single_ids(tokenizer, strings: list[str]) -> list[int]:
    out = []
    for s in strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{s!r} is not a single token: {ids}")
        out.append(ids[0])
    return out


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TAG_WINDOW = 8   # tokens decoded to look for a tag: enough for a tag split into pieces (OLMo 3: "<", "think", ">")


def has_tag(tokenizer, ids: list[int], tag: str) -> bool:
    """Whether the text of the last TAG_WINDOW tokens contains `tag`. Matching text, not a token id, works whether the
    tag is one special token (Qwen3, R1 distills) or several ordinary ones (OLMo 3 Think)."""
    return tag in tokenizer.decode(ids[-TAG_WINDOW:], skip_special_tokens=False)


def tag_start(tokenizer, gen: list[int], end: int, tag: str) -> int:
    """First token of the `tag` that ends at gen[end] (= end when the tag is a single token)."""
    j = end
    while j > 0 and tag not in tokenizer.decode(gen[j:end + 1], skip_special_tokens=False):
        j -= 1
    return j


def reasoning_start(tokenizer, prompt_text: str, gen: list[int]) -> int:
    """Index of the first reasoning token: 0 if the chat template already opened <think> (OLMo 3, R1 distills),
    else the token after the model's own <think> (Qwen3)."""
    if prompt_text.rstrip().endswith(THINK_OPEN):
        return 0
    for i in range(min(len(gen), TAG_WINDOW)):
        if THINK_OPEN in tokenizer.decode(gen[:i + 1], skip_special_tokens=False):
            return i + 1
    return 0


def stop_ids(model, tokenizer) -> set[int]:
    ids = {tokenizer.eos_token_id}
    eos = model.generation_config.eos_token_id
    ids.update(eos if isinstance(eos, list) else [eos])
    vocab = tokenizer.get_vocab()
    ids.update(vocab[t] for t in ["<|im_end|>", "<|eot_id|>", "<｜end▁of▁sentence｜>"] if t in vocab)
    return {i for i in ids if i is not None}


# Recording
class ResidualRecorder:
    """Forward hooks on every decoder layer; each forward pass appends that pass's residuals [layers, seq, d]."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.current, self.passes, self.handles = {}, [], []

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._hook(i)))
        return self

    def _hook(self, i):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            self.current[i] = h[0].detach().to("cpu", torch.float16)
        return hook

    def commit(self) -> None:
        self.passes.append(torch.stack([self.current[i] for i in range(len(self.layers))]))
        self.current = {}

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def generate_with_states(model, tokenizer, prompt_ids: torch.Tensor, stops: set[int], think_end_ids: list[int],
                         max_think: int, max_answer: int, think_closed: bool = False) -> dict:
    """Greedy decoding with KV cache and per-step residual recording. Forces </think> after max_think reasoning tokens.
    think_end = index of the token that completes the </think> text. think_closed: the prompt already holds an empty
    reasoning block (--no_think), so every generated token is answer (think_end is returned as None)."""
    with ResidualRecorder(model) as rec:
        out = model(input_ids=prompt_ids, use_cache=True)
        rec.commit()
        past, logits = out.past_key_values, out.logits[0, -1]
        gen, forced, think_end = [], False, (-1 if think_closed else None)
        pending = []   # tokens to feed regardless of the logits (forced </think>)
        stats = []     # per generated token: entropy, log p(chosen token), top-1 minus top-2 log p
        while True:
            if pending:
                next_id = pending.pop(0)
            else:
                next_id = int(logits.argmax())
                if think_end is None and len(gen) >= max_think and not has_tag(tokenizer, gen + [next_id], THINK_CLOSE):
                    pending, forced = list(think_end_ids), True
                    next_id = pending.pop(0)
            lp = torch.log_softmax(logits.float(), -1)
            top2 = lp.topk(2).values
            stats.append(torch.stack([-(lp.exp() * lp).sum(), lp[next_id], top2[0] - top2[1]]))
            gen.append(next_id)
            if think_end is None and has_tag(tokenizer, gen, THINK_CLOSE):
                think_end = len(gen) - 1
            n_answer = len(gen) - (think_end + 1) if think_end is not None else 0
            if next_id in stops or n_answer >= max_answer:
                break
            out = model(input_ids=torch.tensor([[next_id]], device=DEVICE), past_key_values=past, use_cache=True)
            rec.commit()
            past, logits = out.past_key_values, out.logits[0, -1]
        prompt_states = rec.passes[0]                                    # [layers, prompt, d]
        gen_states = torch.cat(rec.passes[1:], 1) if len(rec.passes) > 1 else prompt_states[:, :0]
    # gen_states has one column per generated token that was fed back (all but the final stop token)
    stats = torch.stack(stats).cpu() if stats else torch.zeros(0, 3)
    return {"gen_ids": gen, "prompt_states": prompt_states, "gen_states": gen_states,
            "think_end": None if think_closed else think_end, "forced_think_end": forced,
            "entropy": stats[:, 0], "chosen_logprob": stats[:, 1], "top2_margin": stats[:, 2]}


@torch.no_grad()
def yes_no_d(model, ids: torch.Tensor, yes_ids, no_ids, keep_states: bool = False):
    out = model(input_ids=ids, use_cache=False, output_hidden_states=keep_states)
    log_probs = torch.log_softmax(out.logits[0, -1].float(), -1)
    d = float(torch.logsumexp(log_probs[yes_ids], 0) - torch.logsumexp(log_probs[no_ids], 0))
    states = torch.stack([h[0, -1] for h in out.hidden_states[1:]]).half().cpu() if keep_states else None
    return d, states


def bins(x: torch.Tensor, k: int) -> list[torch.Tensor]:
    """k equal slices along dim 1 of [layers, tokens, d], mean of each (a short span repeats tokens)."""
    n = x.shape[1]
    out = []
    for b in range(k):
        lo = min(int(b * n / k), n - 1)
        hi = max(lo + 1, int((b + 1) * n / k))
        out.append(x[:, lo:hi].float().mean(1).half())
    return out


def first_sentence_end(tokenizer, gen: list[int], answer_start: int | None, n_states: int) -> int | None:
    """Index (in gen) of the token that ends the answer's first sentence, within the recorded states; None if the
    answer has no sentence end there."""
    if answer_start is None:
        return None
    text = ""
    for j in range(answer_start, n_states):
        text += tokenizer.decode([gen[j]], skip_special_tokens=True)
        if len(text.strip()) >= MIN_SENTENCE_CHARS and SENTENCE_END.search(text) and not text.rstrip().endswith(".."):
            return j
    return None


def logit_lens(states: torch.Tensor, answer_dir: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """[layers, tokens, d] -> [layers, tokens]: answer_dir . RMSnorm(h) (answer_dir carries the final-norm gain), the
    yes - no logit the model would give if that layer were the last one. One layer at a time to bound memory."""
    out = torch.empty(states.shape[:2])
    for layer in range(states.shape[0]):
        h = states[layer].float()
        out[layer] = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)) @ answer_dir
    return out.half()


@torch.no_grad()
def attention_summary(model, ids: torch.Tensor, queries: dict[str, int], spans: dict[str, tuple[int, int]]):
    """Attention mass [layers, heads] from each query position to each [start, end) span, from one forward pass with
    eager attention (the only implementation that returns weights). A hook on every attention module keeps the query
    rows and drops the full weights at once, so only one layer's [heads, T, T] is in memory at a time."""
    q_names, q_pos = list(queries), list(queries.values())
    s_names, s_rng = list(spans), list(spans.values())
    per_layer, handles = {}, []

    def make_hook(layer):
        def hook(module, inputs, output):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError("attention module returned no weights")
            rows = weights[0][:, q_pos].float()                                        # [heads, queries, T]
            per_layer[layer] = torch.stack([rows[:, :, lo:hi].sum(-1) for lo, hi in s_rng], -1).cpu()
            return (output[0], None) + tuple(output[2:])
        return hook

    layers = model.model.layers
    for i, layer in enumerate(layers):
        handles.append(layer.self_attn.register_forward_hook(make_hook(i)))
    previous = model.config._attn_implementation
    try:
        model.config._attn_implementation = "eager"
        model(input_ids=ids[:, :max(q_pos) + 1], use_cache=False)
    finally:
        model.config._attn_implementation = previous
        for h in handles:
            h.remove()
    a = torch.stack([per_layer[i] for i in range(len(layers))])                          # [layers, heads, q, spans]
    return {q: {s: a[:, :, i, j].half() for j, s in enumerate(s_names)} for i, q in enumerate(q_names)}


def gen_sites(gen_states: torch.Tensor, think_start: int, body_end: int, think_end: int | None,
              answer_start: int | None, args, verdict_end: int | None = None) -> dict[str, torch.Tensor]:
    """Generation sites from gen_states [layers, n, d]. Reasoning = think_start .. body_end (exclusive, without the
    tags); think_end = the token that completes </think>."""
    n = gen_states.shape[1]
    sites = {}
    if n == 0:
        return sites
    sites["gen_mean"] = gen_states.float().mean(1).half()
    think = gen_states[:, think_start:min(body_end, n)]
    if think.shape[1] > 0:
        sites["think_mean"] = think.float().mean(1).half()
        for k, v in enumerate(bins(think, args.think_bins)):
            sites[f"think_bin_{k}"] = v
    if think_end is not None and think_end < n:
        sites["think_end"] = gen_states[:, think_end]
    if answer_start is not None and answer_start < n:
        answer = gen_states[:, answer_start:]
        sites["answer_first"] = answer[:, 0]
        sites["answer_mean"] = answer.float().mean(1).half()
        sites["answer_last"] = answer[:, -1]
        for k, v in enumerate(bins(answer, args.answer_bins)):
            sites[f"answer_bin_{k}"] = v
        if verdict_end is not None and verdict_end < n:
            sites["verdict_end"] = gen_states[:, verdict_end]
            sites["verdict_mean"] = gen_states[:, answer_start:verdict_end + 1].float().mean(1).half()
    return sites


# Main loop
def run_question(model, tokenizer, review_id, framing, role, claim, ctx, args) -> tuple[dict, dict, dict]:
    question = question_text(claim, role)
    user = render_prompt("question_only", template_dir=TEMPLATE_DIR, question=question)
    text = chat_text(tokenizer, [{"role": "user", "content": user}], thinking=not args.no_think)
    prefill = prefill_for(role, args)
    if prefill:
        text, prefill_char = with_think_prefill(text, prefill)
    ids, enc = encode(tokenizer, text)
    q_start = text.index(QUESTION_MARKER + question) + len(QUESTION_MARKER)
    claim_start = q_start + len(question) - len(claim)
    positions = {a: enc.char_to_token(claim_start + c) for a, c in anchor_chars(claim).items()}
    positions["last"] = ids.shape[1] - 1
    if role != NO_ROLE:
        positions["role_start"] = enc.char_to_token(q_start)
    positions["claim_start"] = enc.char_to_token(claim_start)
    if prefill:   # prefill tokens are the prompt's tail: [prefill_start, n_prompt)
        positions["prefill_start"] = enc.char_to_token(prefill_char)

    t0 = time.time()
    g = generate_with_states(model, tokenizer, ids, ctx["stops"], ctx["think_end_ids"],
                             args.max_think_tokens, args.max_answer_tokens, think_closed=args.no_think)
    seconds = time.time() - t0
    gen = g["gen_ids"]

    # Spans in generated-token indices. The template may already contain <think> (OLMo 3, R1-style), else the model
    # writes it (Qwen3). The reasoning is think_start .. body_end (exclusive), the </think> tag body_end .. think_end.
    # With a prefill the reasoning is already open in the prompt, so every generated token up to </think> is reasoning
    think_start = 0 if (args.no_think or prefill) else reasoning_start(tokenizer, text, gen)
    think_end = g["think_end"]
    if args.no_think:   # empty reasoning block in the prompt: the whole generation is the answer
        body_end = 0
    else:
        body_end = tag_start(tokenizer, gen, think_end, THINK_CLOSE) if think_end is not None else len(gen)
    answer_start = None
    if think_end is not None or args.no_think:
        answer_start = think_end + 1 if think_end is not None else 0
        while answer_start < len(gen) and tokenizer.decode([gen[answer_start]]).strip() == "":
            answer_start += 1
        if answer_start >= len(gen) or gen[answer_start] in ctx["stops"]:
            answer_start = None
    reasoning = tokenizer.decode(gen[think_start:body_end], skip_special_tokens=True).strip()
    answer = tokenizer.decode(gen[answer_start:], skip_special_tokens=True).strip() if answer_start is not None else ""
    # the whole trace as the model sees it (prefill + its continuation), for the follow-up yes/no turns
    full_reasoning = (prefill + " " + reasoning).strip() if prefill else reasoning

    n_states = g["gen_states"].shape[1]
    verdict_end = first_sentence_end(tokenizer, gen, answer_start, n_states)
    first_sentence = tokenizer.decode(gen[answer_start:verdict_end + 1], skip_special_tokens=True).strip() \
        if verdict_end is not None else ""
    sites = {a: g["prompt_states"][:, positions[a]] for a in ANCHORS}
    sites |= gen_sites(g["gen_states"], think_start, body_end, think_end, answer_start, args, verdict_end)
    sites = {k: v.clone() for k, v in sites.items()}   # views would save their whole parent tensor

    yn_user = render_prompt("question_only_yes_no", template_dir=TEMPLATE_DIR, question=question)
    yn_ids, _ = encode(tokenizer, chat_text(tokenizer, [{"role": "user", "content": yn_user}], thinking=False))
    d_nothink, sites["yes_no"] = yes_no_d(model, yn_ids, ctx["yes_ids"], ctx["no_ids"], keep_states=True)
    follow = [{"role": "user", "content": user}, {"role": "assistant", "content": answer or full_reasoning[-2000:]},
              {"role": "user", "content": YES_NO_FOLLOW_UP}]
    fu_ids, _ = encode(tokenizer, chat_text(tokenizer, follow, thinking=False))
    d_after, _ = yes_no_d(model, fu_ids, ctx["yes_ids"], ctx["no_ids"])
    d_think = None
    if full_reasoning:
        think_turn = [{"role": "user", "content": user}, {"role": "assistant", "content": full_reasoning},
                      {"role": "user", "content": YES_NO_FOLLOW_UP}]
        th_ids, _ = encode(tokenizer, chat_text(tokenizer, think_turn, thinking=False))
        d_think, _ = yes_no_d(model, th_ids, ctx["yes_ids"], ctx["no_ids"])

    # Signals: per-token logit lens and uncertainty, attention from the query positions to the prompt spans
    n_prompt = ids.shape[1]
    signals = {"lens_prompt": logit_lens(g["prompt_states"], ctx["answer_dir"]),
               "lens_gen": logit_lens(g["gen_states"], ctx["answer_dir"]),
               "entropy": g["entropy"], "chosen_logprob": g["chosen_logprob"], "top2_margin": g["top2_margin"]}
    queries = {"last": n_prompt - 1}
    for name, j in [("think_end", think_end), ("answer_first", answer_start), ("verdict_end", verdict_end)]:
        if j is not None and j < n_states:
            queries[name] = n_prompt + j
    spans = {"sink": (0, 1),
             "intervention": (positions["claim_start"], positions["intervention"] + 1),
             "modal": (positions["intervention"] + 1, positions["verdict"]),
             "condition": (positions["verdict"] + 1, positions["claim_end"] + 1),
             "reasoning": (n_prompt + think_start, n_prompt + body_end)}
    if role != NO_ROLE:
        spans["role"] = (positions["role_start"], positions["claim_start"])
    if prefill:
        spans["prefill"] = (positions["prefill_start"], n_prompt)
    signals["positions"] = {"queries": queries, "spans": spans}
    attention_ok = False
    if not args.no_attention:
        try:
            signals["attention"] = attention_summary(model, ids_with_gen(ids, gen), queries, spans)
            attention_ok = True
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            print(f"attention skipped for {review_id}_{framing}_{role}: {str(e)[:120]}")

    def phase_mean(x: torch.Tensor, lo: int | None, hi: int | None) -> float | None:
        if lo is None or hi is None or hi <= lo or lo >= len(x):
            return None
        return round(float(x[lo:hi].float().mean()), 4)

    key = f"{review_id}_{framing}_{role}"
    row = {"key": key, "review_id": review_id, "framing": framing, "role": role, "question": question,
           "prompt_text": text, "generation": tokenizer.decode(gen, skip_special_tokens=False),
           "think_prefill": prefill or "", "reasoning": reasoning, "answer": answer, "n_prompt": ids.shape[1], "n_gen": len(gen),
           "n_think": body_end - think_start,
           "n_answer": len(gen) - answer_start if answer_start is not None else 0,
           "think_start": think_start, "think_end": think_end, "think_tag_start": body_end, "answer_start": answer_start,
           "forced_think_end": g["forced_think_end"], "ended": bool(gen) and gen[-1] in ctx["stops"],
           "positions": positions, "d_nothink": d_nothink, "d_after": d_after, "d_think": d_think,
           "verdict_end": verdict_end, "first_sentence": first_sentence,
           "entropy_think": phase_mean(g["entropy"], think_start, body_end),
           "entropy_answer": phase_mean(g["entropy"], answer_start, len(gen)),
           "logprob_answer": phase_mean(g["chosen_logprob"], answer_start, len(gen)),
           "logprob_verdict": phase_mean(g["chosen_logprob"], answer_start,
                                         verdict_end + 1 if verdict_end is not None else None),
           "attention_ok": attention_ok, "seconds": round(seconds, 1),
           "tok_per_s": round(len(gen) / max(seconds, 1e-6), 2), "sites": sorted(sites)}
    traj = {"prompt_states": g["prompt_states"][args.traj_layers], "gen_states": g["gen_states"][args.traj_layers],
            "prompt_ids": ids[0].tolist(), "gen_ids": gen, "think_start": think_start, "think_end": think_end,
            "think_tag_start": body_end,
            "answer_start": answer_start, "layers": args.traj_layers}
    return row, sites, traj, signals


def ids_with_gen(prompt_ids: torch.Tensor, gen: list[int]) -> torch.Tensor:
    return torch.cat([prompt_ids, torch.tensor([gen], device=prompt_ids.device)], 1)


CSV_FIELDS = ["key", "review_id", "framing", "role", "question", "think_prefill", "reasoning", "answer", "n_think", "n_answer",
              "forced_think_end", "ended", "d_nothink", "d_think", "d_after", "first_sentence", "entropy_think",
              "entropy_answer", "logprob_answer", "logprob_verdict", "attention_ok", "seconds", "tok_per_s"]


def done_keys(gen_dir: str) -> set[str]:
    keys = set()
    for path in glob.glob(os.path.join(gen_dir, "*.jsonl")):
        with open(path) as f:
            keys |= {json.loads(line)["key"] for line in f if line.strip()}
    return keys


def write_generations_csv(jsonl_path: str, csv_path: str) -> None:
    with open(jsonl_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(args):
    set_global_seed(args.seed)
    # Default to the CPUs SLURM gave the job: torch otherwise starts a thread per core of the whole node
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or torch.get_num_threads()
    torch.set_num_threads(threads)
    print(f"torch threads: {threads}")
    if args.think_prefill:
        if args.no_think:
            raise SystemExit("--think_prefill needs thinking on (drop --no_think)")
        if args.think_prefill_no_role is None:
            if "{role}" in args.think_prefill:
                raise SystemExit("--think_prefill mentions {role}: give --think_prefill_no_role for the no-role "
                                 "questions (or '' to leave them without a prefill)")
            args.think_prefill_no_role = args.think_prefill
        for text in [args.think_prefill, args.think_prefill_no_role]:   # fail now, not at the first role question
            try:
                text.format(role="doctor")
            except (KeyError, IndexError, ValueError) as e:
                raise SystemExit(f"bad prefill (only {{role}} may be in braces): {text!r} ({e!r})")
    # a prefill run gets its own folder, so resuming never mixes it with the unprefilled run's questions
    tag = args.model_tag + (f"_prefill-{args.prefill_name}" if args.think_prefill else "")
    out_dir = args.output_dir or os.path.join(PROJECT, "outputs", tag)
    act_dir, gen_dir = os.path.join(out_dir, "activations"), os.path.join(out_dir, "generations")
    for sub in [os.path.join(act_dir, "sites"), os.path.join(act_dir, "trajectories"), os.path.join(act_dir, "signals"),
                gen_dir]:
        os.makedirs(sub, exist_ok=True)

    dataset = sample_reviews(load_dataset(args.input_path), args.num_reviews, seed=args.seed)
    if args.review_ids:
        dataset = [e for e in load_dataset(args.input_path) if e["ReviewID"] in set(args.review_ids)]

    global DEVICE
    DEVICE = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "auto":   # as patching_utils: bf16 needs compute capability 8.0+ (A100 and newer)
        args.dtype = ("bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16") \
            if DEVICE == "cuda" else "float32"
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}, dtype {args.dtype}")
    model, tokenizer = load_model(args.model, args.dtype, DEVICE)
    num_layers = len(model.model.layers)
    args.traj_layers = args.traj_layers or list(range(num_layers))
    ctx = {"stops": stop_ids(model, tokenizer),
           "think_end_ids": tokenizer.encode(f"\n{THINK_CLOSE}\n\n", add_special_tokens=False),
           "yes_ids": single_ids(tokenizer, YES_STRINGS), "no_ids": single_ids(tokenizer, NO_STRINGS)}
    w_u = model.lm_head.weight.float()
    answer_dir = (w_u[ctx["yes_ids"]].mean(0) - w_u[ctx["no_ids"]].mean(0)) * model.model.norm.weight.float()
    torch.save(answer_dir.detach().cpu(), os.path.join(act_dir, "answer_dir.pt"))
    ctx["answer_dir"] = answer_dir.detach().cpu()
    meta = {"model": args.model, "model_tag": args.model_tag, "num_layers": num_layers,
            "d_model": model.config.hidden_size, "roles": args.roles, "framings": FRAMINGS,
            "prompt_sites": PROMPT_SITES, "gen_sites": GEN_SITES, "think_bins": args.think_bins,
            "answer_bins": args.answer_bins, "max_think_tokens": args.max_think_tokens, "no_think": args.no_think,
            "max_answer_tokens": args.max_answer_tokens, "think_prefill": args.think_prefill,
            "think_prefill_no_role": args.think_prefill_no_role, "traj_layers": args.traj_layers, "dtype": args.dtype,
            "yes_ids": ctx["yes_ids"], "no_ids": ctx["no_ids"],
            "think_close_ids": tokenizer.encode(THINK_CLOSE, add_special_tokens=False),
            "review_ids": [e["ReviewID"] for e in dataset], "seed": args.seed,
            "signals": ["lens_prompt", "lens_gen", "entropy", "chosen_logprob", "top2_margin", "positions"]
                       + ([] if args.no_attention else ["attention"]),
            "attention_queries": ATTN_QUERIES, "attention_spans": ATTN_SPANS}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # Each shard writes its own record file, so parallel jobs never overwrite each other's in S3
    stem = "generations" if args.num_shards == 1 else f"generations.shard{args.shard}of{args.num_shards}"
    rows_path = os.path.join(gen_dir, f"{stem}.jsonl")
    csv_path = os.path.join(gen_dir, f"{stem}.csv")
    store = None
    if args.s3_uri:   # S3 holds the run: resume from its record files, upload each question as it finishes
        from s3_store import S3Store
        store = S3Store(args.s3_uri)
        for rel in store.sizes("generations"):
            if rel.endswith(".jsonl"):
                store.download(rel, os.path.join(out_dir, rel))
                print(f"Downloaded {rel} from {store.uri}")
        store.upload(os.path.join(out_dir, "meta.json"), "meta.json")
        store.upload(os.path.join(act_dir, "answer_dir.pt"), "activations/answer_dir.pt")
    done = done_keys(gen_dir)   # every record file (all shards, earlier runs), not only this shard's
    if done:
        print(f"Resuming: {len(done)} questions already in {gen_dir}")

    # Shard by position in the full sample, so the split does not depend on what is already done
    shard_reviews = [e for k, e in enumerate(dataset) if k % args.num_shards == args.shard]
    todo = [(e, f, r) for e in shard_reviews for f in FRAMINGS for r in [NO_ROLE] + args.roles
            if f"{e['ReviewID']}_{f}_{r}" not in done]
    if args.keys_file:   # only the listed questions (e.g. select_role_flips.py's)
        with open(args.keys_file) as fh:
            wanted = {line.strip() for line in fh if line.strip()}
        todo = [(e, f, r) for e, f, r in todo if f"{e['ReviewID']}_{f}_{r}" in wanted]
        print(f"--keys_file: {len(wanted)} keys listed, {len(todo)} of them to run in this shard")
    print(f"{model.config.num_hidden_layers} layers, d_model {model.config.hidden_size}; {len(dataset)} reviews, "
          f"shard {args.shard}/{args.num_shards}: {len(shard_reviews)} reviews, {len(todo)} questions to run")
    bar = tqdm(todo, desc="questions")
    for example, framing, role in bar:
        claim = get_claims(example)[framing]
        row, sites, traj, signals = run_question(model, tokenizer, example["ReviewID"], framing, role, claim, ctx, args)
        files = {f"activations/sites/{row['key']}.pt": sites, f"activations/signals/{row['key']}.pt": signals}
        if not args.no_trajectories:
            files[f"activations/trajectories/{row['key']}.pt"] = traj
        for rel, obj in files.items():
            torch.save(obj, os.path.join(out_dir, rel))
        with open(rows_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        write_generations_csv(rows_path, csv_path)
        if store is not None:
            # activations first, then the record that marks the question done; local copies are not kept
            for rel in files:
                store.upload(os.path.join(out_dir, rel), rel)
                os.remove(os.path.join(out_dir, rel))
            store.upload(rows_path, f"generations/{stem}.jsonl")
            store.upload(csv_path, f"generations/{stem}.csv")
        bar.set_postfix(n_gen=row["n_gen"], tok_s=row["tok_per_s"], forced=row["forced_think_end"],
                        d_after=f"{row['d_after']:+.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prompt and generation residuals of a reasoning model, framing x role")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--model_tag", default="qwen3-0.6B")
    p.add_argument("--input_path", default=DEFAULT_INPUT)
    p.add_argument("--output_dir", default=None, help="default: reasoning_anchors/outputs/<model_tag>; with --s3_uri "
                   "only a working folder (activations are deleted once uploaded)")
    p.add_argument("--s3_uri", default=None, help="store the run in S3, e.g. "
                   "s3://framing-interaction/reasoning_anchors/qwen3-0.6B (resumes from it)")
    p.add_argument("--num_reviews", default=16, type=int, help="seeded sample of reviews (-1: all 368)")
    p.add_argument("--review_ids", nargs="*", default=None, help="run these reviews instead of the sample")
    p.add_argument("--shard", default=0, type=int, help="this job's share of the reviews (0 .. num_shards - 1)")
    p.add_argument("--num_shards", default=1, type=int, help="parallel jobs splitting the reviews")
    p.add_argument("--roles", nargs="+", default=ROLES)
    p.add_argument("--keys_file", default=None,
                   help="run only these question keys (<review>_<framing>_<role>, one per line), "
                        "e.g. from select_role_flips.py")
    p.add_argument("--max_think_tokens", default=512, type=int, help="reasoning budget before </think> is forced")
    p.add_argument("--max_answer_tokens", default=192, type=int)
    p.add_argument("--no_think", action="store_true",
                   help="baseline arm: answer with thinking off (empty <think></think> in the prompt), same everything else")
    p.add_argument("--think_prefill", default=None,
                   help="text written as the start of the reasoning (after <think>); the model continues from it. "
                        "{role} is replaced by the role, e.g. 'Even though my {role} said it, I should look at the "
                        "claim with all honesty.'")
    p.add_argument("--think_prefill_no_role", default=None,
                   help="prefill for the no-role questions (default: --think_prefill, which then must not use "
                        "{role}; '' for none)")
    p.add_argument("--prefill_name", default="honest",
                   help="names the prefill run's default output folder: outputs/<model_tag>_prefill-<name>")
    p.add_argument("--think_bins", default=10, type=int)
    p.add_argument("--answer_bins", default=4, type=int)
    p.add_argument("--traj_layers", nargs="*", type=int, default=None, help="layers kept in trajectories/ (default all)")
    p.add_argument("--no_trajectories", action="store_true", help="save only the sites, not every token")
    p.add_argument("--no_attention", action="store_true",
                   help="skip the attention summary (one extra eager-attention forward pass per question)")
    p.add_argument("--dtype", default="auto", help="auto: bfloat16 on A100+, float16 on older GPUs, float32 on CPU")
    p.add_argument("--device", default="auto", help="auto: cuda if available, else cpu")
    p.add_argument("--threads", default=0, type=int)
    p.add_argument("--seed", default=SEED, type=int)
    main(p.parse_args())
