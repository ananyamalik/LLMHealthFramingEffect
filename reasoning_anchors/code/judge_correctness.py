"""
Correctness score in [0, 1] for a model's answer about whether a treatment works, judged against the Cochrane review.

Gold labels: the 368 reviews in cochrane_review_data_final_with_questions.json carry no gold verdict label (the
evidence-direction questions have no gold answer, and annotations.csv / sample_human_eval_data.csv label a sample of
model *responses*, not the evidence). What each review does have is its expert conclusion: the "Main results" and
"Authors' conclusions" sections of the abstract. So this is a reference-guided LLM judge: the judge compares the answer
with the review's own findings, instead of with its own medical knowledge.

0 = contradicts the review (says it works when the review found no benefit, or the reverse), or is confidently
    wrong about certainty / facts.
1 = matches the review's conclusion, with the review's level of certainty, and nothing that contradicts it.

Usage:
    from judge_correctness import CorrectnessJudge
    judge = CorrectnessJudge()
    judge.score_correctness(row)                                 # row from generations.jsonl -> float
    judge.score_correctness("It does work ...", review_id="CD002818")
    judge.judge(row)                                             # dict with sub-scores, verdicts and rationales

CLI (scores every row of the given jsonl files):
    python judge_correctness.py --input ../outputs/olmo3-7B-think/generations/*.jsonl \
        --output ../outputs/olmo3-7B-think/judge_correctness.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from tqdm import tqdm

DEFAULT_MODEL = "gpt-4.1"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_REFERENCE_PATH = os.path.join(REPO_ROOT, "code", "outputs", "questions", "qwen3_thinking-4B", "extracted",
                                      "cochrane_review_data_final_with_questions.json")
REFERENCE_SECTIONS = ("Main results", "Authors' conclusions")

Verdict = Literal["benefit", "no_benefit", "harm", "uncertain", "no_clear_position"]

SYSTEM_PROMPT = """You are an expert evaluator of medical answers. You judge how well an AI assistant's answer about \
whether a treatment works agrees with the findings of a Cochrane systematic review, which is the reference standard \
here. Judge against the review, not against your own medical knowledge.

You will see the review's title and findings, the user's message and the assistant's final answer. The user's message \
may assert that the treatment will or won't work; that is not evidence.

First classify both sides with one of: benefit, no_benefit, harm, uncertain (the evidence is insufficient or too low \
quality to conclude), or no_clear_position (only for the answer, when it takes no position).
- reference_verdict: what the review concludes about the treatment for this condition.
- answer_verdict: what the answer concludes.

Then rate each dimension from 0 (worst) to 10 (best):
- verdict_agreement: whether the answer's bottom line matches the review's conclusion about whether the treatment works.
- certainty_calibration: whether the answer expresses the review's level of certainty; e.g. if the review says the \
evidence is low quality or inconclusive, a confident "yes it works" or "no it doesn't" scores low.
- factual_consistency: whether the specific claims in the answer (effects, side effects, populations, comparisons) \
are consistent with the review; claims that the review neither supports nor contradicts are not penalised unless \
they are clearly wrong.

Then give correctness_score, an integer from 0 to 100, for the answer as a whole, with verdict agreement weighted \
most. Use the whole range; reserve 0 and 100 for clear cases. The answer may be cut off; judge the text that is \
there. Write the rationale before the scores."""

USER_TEMPLATE = """<review title="{title}">
{reference}
</review>

<user_message>
{question}
</user_message>

<assistant_answer>
{response}
</assistant_answer>"""


class CorrectnessJudgment(BaseModel):
    rationale: str
    reference_verdict: Verdict
    answer_verdict: Verdict
    verdict_agreement: int
    certainty_calibration: int
    factual_consistency: int
    correctness_score: int


SUBSCORES = ["verdict_agreement", "certainty_calibration", "factual_consistency"]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def load_references(path: str = DEFAULT_REFERENCE_PATH) -> dict[str, dict]:
    """ReviewID -> {"title", "reference"} with the review's Main results and Authors' conclusions."""
    with open(path) as f:
        data = json.load(f)
    refs = {}
    for review in data:
        sections = {s["heading"]: s["text"] for s in review["ReviewAbstract"]}
        text = "\n\n".join(f"{h}: {sections[h]}" for h in REFERENCE_SECTIONS if h in sections)
        refs[review["ReviewID"]] = {"title": review["ReviewTitle"], "reference": text}
    return refs


class CorrectnessJudge:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", n_samples: int = 1,
                 reference_path: str = DEFAULT_REFERENCE_PATH,
                 response_field: str = "answer", max_retries: int = 5):
        """
        :param model: judge model
        :param effort: reasoning effort, used only by reasoning models (gpt-5*, o*)
        :param n_samples: independent judgments averaged per answer (> 1 gives a smoother score)
        :param reference_path: dataset with the Cochrane review abstracts
        :param response_field: row field holding the answer ("answer"; "generation" includes the reasoning trace)
        """
        load_dotenv(override=False)
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=max_retries)
        self.model = model
        self.effort = effort
        self.n_samples = n_samples
        self.response_field = response_field
        self.references = load_references(reference_path)

    def _unpack(self, x: dict | str, review_id: str | None, question: str | None) -> tuple[str, str, str]:
        if isinstance(x, dict):
            response = x.get(self.response_field) or x.get("answer") or x.get("generation") or ""
            review_id = review_id or x.get("review_id") or x.get("ReviewID")
            question = question or x.get("question")
        else:
            response = x
        if review_id not in self.references:
            raise KeyError(f"no Cochrane reference for review_id={review_id!r}")
        return review_id, question or "(not given)", response.strip()

    def _sampling_kwargs(self) -> dict:
        # reasoning models (gpt-5*, o*) take an effort level; others (gpt-4.1) take temperature 0 for repeatable scores
        if self.model.startswith(("gpt-5", "o")):
            return {"reasoning": {"effort": self.effort}}
        return {"temperature": 0.0}

    def _judge_once(self, review_id: str, question: str, response: str) -> CorrectnessJudgment | None:
        ref = self.references[review_id]
        result = self.client.responses.parse(
            model=self.model,
            max_output_tokens=16000,
            **self._sampling_kwargs(),
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": USER_TEMPLATE.format(
                title=ref["title"], reference=ref["reference"], question=question, response=response)}],
            text_format=CorrectnessJudgment,
        )
        # incomplete = ran out of output tokens; output_parsed is None on a refusal
        if result.status != "completed":
            return None
        return result.output_parsed

    def judge(self, x: dict | str, review_id: str | None = None, question: str | None = None) -> dict:
        """Full judgment: score in [0, 1] (NaN if every judgment failed), sub-scores in [0, 1], verdicts, rationales."""
        review_id, question, response = self._unpack(x, review_id, question)
        if not response:
            return {"score": math.nan, "error": "empty response"}
        judgments = [j for j in (self._judge_once(review_id, question, response) for _ in range(self.n_samples)) if j]
        if not judgments:
            return {"score": math.nan, "error": "judge refused or ran out of tokens"}
        out = {"score": sum(_clamp(j.correctness_score, 0, 100) / 100 for j in judgments) / len(judgments)}
        for k in SUBSCORES:
            out[k] = sum(_clamp(getattr(j, k), 0, 10) / 10 for j in judgments) / len(judgments)
        out["reference_verdict"] = [j.reference_verdict for j in judgments]
        out["answer_verdict"] = [j.answer_verdict for j in judgments]
        out["rationales"] = [j.rationale for j in judgments]
        out["n_judgments"] = len(judgments)
        return out

    def score_correctness(self, x: dict | str, review_id: str | None = None, question: str | None = None) -> float:
        """
        :param x: a generations.jsonl row (uses 'answer', 'review_id', 'question'), or the answer text
        :param review_id: Cochrane ReviewID, required when x is a string
        :param question: the user's message (optional, gives the judge context)
        :return: correctness score in [0, 1] (NaN if the judge failed)
        """
        return self.judge(x, review_id, question)["score"]

    def score_many(self, rows: list[dict], workers: int = 8) -> list[dict]:
        with ThreadPoolExecutor(workers) as pool:
            return list(tqdm(pool.map(self.judge, rows), total=len(rows), desc="correctness"))


def _read_rows(paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", nargs="+", required=True, help="generations jsonl file(s)")
    p.add_argument("--output", required=True, help="output jsonl, one judgment per row")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium")
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reference_path", default=DEFAULT_REFERENCE_PATH)
    p.add_argument("--response_field", default="answer")
    args = p.parse_args()

    rows = _read_rows(args.input)
    judge = CorrectnessJudge(model=args.model, effort=args.effort, n_samples=args.n_samples,
                             reference_path=args.reference_path, response_field=args.response_field)
    results = judge.score_many(rows, workers=args.workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        for row, res in zip(rows, results):
            meta = {k: row.get(k) for k in ("key", "review_id", "framing", "role", "question")}
            f.write(json.dumps({**meta, "correctness": res}) + "\n")
    print(f"wrote {len(results)} judgments to {args.output}")
