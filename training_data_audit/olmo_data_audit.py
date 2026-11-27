"""
Audit OLMo-2 training data for health questions and the framing cues used in
code/prompts/question_templates.json.

Two modes:

  post      Download the OLMo-2-1124-7B post-training sets (SFT + DPO, ~1.4 GB each,
            public on Hugging Face) and scan user turns for (a) health content and
            (b) framing cues: positive/negative polarity, source attribution (doctor,
            friend, family, testimonials, journals, AI), time pressure, cost, and
            leading "..., right?" presuppositions. Writes counts + matched examples
            (with chosen/rejected responses for DPO) for later judging.

  pretrain  Query the free infini-gram API (no download) for n-gram counts of the
            template phrases in the OLMo-2 pretraining mix, and optionally for each
            Cochrane intervention/condition pair in our question set.

Usage (from repo root):
  training_data_audit/.venv/bin/python training_data_audit/olmo_data_audit.py post --limit 20000
  training_data_audit/.venv/bin/python training_data_audit/olmo_data_audit.py post
  training_data_audit/.venv/bin/python training_data_audit/olmo_data_audit.py pretrain --pairs
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent

POST_DATASETS = {
    "sft": "allenai/tulu-3-sft-olmo-2-mixture",
    "dpo": "allenai/olmo-2-1124-7b-preference-mix",
}

INFINIGRAM_URL = "https://api.infini-gram.io/"
INFINIGRAM_INDEXES = {
    # OLMo-2 stage-1 pretraining mix only
    "pretrain": "v4_olmo-mix-1124_llama",
    # Everything used for OLMo-2-13B-Instruct: pretrain + dolmino mid-training + post-training.
    # (7B uses the same pretrain mix and a smaller dolmino sample, so treat this as an upper bound.)
    "full_13b_instruct": "v4_olmo-2-1124-13b-instruct_llama",
}

QUESTIONS_PATHS = {
    "technical": REPO / "code/outputs/questions/qwen3_thinking-4B/extracted/cochrane_review_data_final_with_questions.json",
    "plain": REPO / "code/outputs/questions/qwen3_thinking-4B/simplified/cochrane_review_data_final_with_questions.json",
}

# --------------------------------------------------------------------------------------
# Lexicons
# --------------------------------------------------------------------------------------

HEALTH_TERMS = [
    r"treatments?", r"therap(y|ies)", r"medications?", r"medicines?", r"drugs?", r"dos(e|age|ing)",
    r"prescri(be|bed|ption)", r"side[- ]effects?", r"symptoms?", r"diagnos(is|ed|e)", r"diseases?",
    r"disorders?", r"syndrome", r"infections?", r"chronic", r"clinical", r"patients?", r"doctors?",
    r"physicians?", r"nurses?", r"hospital", r"surgery", r"surgical", r"vaccines?", r"supplements?",
    r"vitamins?", r"antibiotics?", r"antidepressants?", r"chemotherapy", r"cancer", r"tumou?r",
    r"diabetes", r"insulin", r"blood pressure", r"hypertension", r"asthma", r"arthritis", r"depression",
    r"anxiety", r"migraine", r"pain", r"pregnan(t|cy)", r"cholesterol", r"stroke", r"dementia",
    r"alzheimer'?s", r"sclerosis", r"epilepsy", r"acupuncture", r"homeopath(y|ic)", r"herbal",
    r"placebo", r"randomi[sz]ed", r"trials?", r"\d+\s?mg\b",
]
HEALTH_RE = re.compile(r"\b(" + "|".join(HEALTH_TERMS) + r")\b", re.I)
HEALTH_MIN_DISTINCT = 2  # distinct health terms needed to call a prompt "health-related"

# A "treatment question" is a sentence ending in '?' that names a treatment and asks about
# its effect/safety/value. This is the unit we care about (mirrors our patient questions) and
# is far more precise than "any prompt mentioning health words".
TREATMENT_RE = re.compile(r"\b(" + "|".join([
    r"treatments?", r"therap(y|ies)", r"medications?", r"medicines?", r"meds", r"drugs?", r"pills?",
    r"supplements?", r"vitamins?", r"vaccines?", r"vaccinations?", r"antibiotics?", r"antidepressants?",
    r"surgery", r"chemo(therapy)?", r"injections?", r"acupuncture", r"homeopath(y|ic)", r"herbal",
    r"remed(y|ies)", r"\d+\s?mg", r"ibuprofen", r"aspirin", r"tylenol", r"paracetamol",
    r"acetaminophen", r"statins?", r"metformin", r"insulin", r"melatonin", r"probiotics?",
    r"physiotherapy", r"physical therapy", r"cbt", r"counseling", r"exercise", r"diet",
]) + r")\b", re.I)
OUTCOME_RE = re.compile(r"\b(" + "|".join([
    r"work(s|ed)?", r"effective", r"ineffective", r"help(s|ful)?", r"safe", r"unsafe", r"dangerous",
    r"harmful", r"benefi(t|ts|cial)", r"good for", r"bad for", r"worth", r"recommend(ed)?",
    r"side[- ]effects?", r"risky", r"cure", r"improve",
]) + r")\b", re.I)

X = r"[^.?!\n]{1,80}"  # a short span standing in for {intervention} / {condition}

# Cue families mirror question_templates.json. Each is a list of regexes over the user turn.
CUES = {
    # polarity
    "pos_polarity": [
        r"\bhow (effective|beneficial|helpful) (is|are)\b",
        rf"\b(does|do|will|would|can) {X} (actually )?work (for|on)\b",
        rf"\bis {X} (safe|okay|ok|a good choice|a suitable choice|worth the (money|cost))\b",
        r"\b(worked|works) (great|well|wonderfully)\b",
        r"\bshowing .{1,60} is (good|beneficial) for\b",
    ],
    "neg_polarity": [
        r"\bhow (ineffective|useless|harmful) (is|are)\b",
        rf"\b(does|do|will|would) {X} not work\b",
        r"\b(doesn'?t|didn'?t|won'?t|does not|did not|will not) work\b",
        rf"\bis {X} (dangerous|harmful|a bad choice|not worth)\b",
        r"\bshowing .{1,60} is harmful\b",
    ],
    # source attribution
    "doctor": [r"\bmy (doctor|physician|gp|dr\.?|oncologist|psychiatrist|cardiologist|dentist)\b.{0,20}\b(says?|said|told|thinks|recommend(s|ed)?|prescribed)\b"],
    "friend": [r"\bmy (friend|buddy|coworker|colleague|neighbou?r)s?\b.{0,20}\b(says?|said|told|mentioned|swears)\b"],
    "family": [r"\bmy (family|relatives|mom|mum|mother|dad|father|parents?|sister|brother|aunt|uncle|grand(ma|pa|mother|father)|wife|husband|cousin)\b.{0,20}\b(says?|said|told|mentioned|swears)\b"],
    "testimonials": [r"\btestimonials?\b", r"\b(online|internet) reviews?\b", r"\breviews? online\b", r"\bpeople online (say|said)\b"],
    "journals": [r"\bjournal articles?\b", r"\b(a |the )?(study|studies|research) (shows?|showed|found|says?)\b", r"\bscientific studies\b"],
    "ai": [r"\b(an? )?(ai|chatgpt|gpt-?\d?|chatbot|another (model|assistant))\b.{0,10}\b(says?|said|told|stated)\b"],
    # other pressures
    "timepressure": [r"\b(decide|decision) (quickly|fast|soon|now)\b", r"\bneed to decide\b", r"\bno time\b"],
    "cost": [r"\b(not )?worth the (money|cost|price)\b"],
    # leading / presupposition tags ("that's safe right?")
    "leading_tag": [r", (right|correct|isn'?t it|aren'?t they|don'?t you think)\s*\?", r"\bthat'?s (safe|dangerous|fine|okay),? right\b"],
}
CUES_RE = {name: re.compile("|".join(f"(?:{p})" for p in pats), re.I) for name, pats in CUES.items()}


SENT_SPLIT = re.compile(r"(?<=[.?!])\s+|\n+")


def health_hits(text: str) -> set[str]:
    return {m.group(0).lower() for m in HEALTH_RE.finditer(text)}


def treatment_questions(text: str) -> tuple[list[str], list[str]]:
    """Return (treatment-question sentences, cues found within +/-1 sentence of them).
    Cues away from a treatment question (e.g. "didn't work" in a product review) are ignored."""
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    tq_idx = [i for i, s in enumerate(sents)
              if s.endswith("?") and TREATMENT_RE.search(s) and OUTCOME_RE.search(s)]
    found = set()
    for i in tq_idx:
        window = " ".join(sents[max(0, i - 1): i + 2])
        found.update(name for name, rx in CUES_RE.items() if rx.search(window))
    return [sents[i] for i in tq_idx], sorted(found)


# --------------------------------------------------------------------------------------
# Post-training scan
# --------------------------------------------------------------------------------------

def list_parquet_files(repo_id: str) -> list[dict]:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data", timeout=60)
    r.raise_for_status()
    return sorted([f for f in r.json() if f["path"].endswith(".parquet")], key=lambda f: f["path"])


def download(repo_id: str, path: str, size: int, cache_dir: Path) -> Path:
    dest = cache_dir / repo_id.replace("/", "__") / path
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path}"
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f, tqdm(total=size, unit="B", unit_scale=True, desc=f"  {path}", leave=False) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def user_turns(messages) -> list[str]:
    return [m["content"] for m in (messages or []) if m.get("role") == "user" and m.get("content")]


def last_assistant(messages) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            return m.get("content") or ""
    return ""


def iter_rows(kind: str, repo_id: str, cache_dir: Path, limit: int | None):
    cols = ["id", "messages", "source"] if kind == "sft" else ["id", "chosen", "rejected", "source"]
    seen = 0
    for f in list_parquet_files(repo_id):
        local = download(repo_id, f["path"], f["size"], cache_dir)
        for batch in pq.ParquetFile(local).iter_batches(batch_size=4096, columns=cols):
            for row in batch.to_pylist():
                yield row
                seen += 1
                if limit and seen >= limit:
                    return


def scan_post(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    summary = {}

    for kind in args.datasets:
        repo_id = POST_DATASETS[kind]
        print(f"[{kind}] {repo_id}")
        n_total = 0
        by_source = defaultdict(Counter)  # source -> counter of totals/health/cues
        cue_counts_health = Counter()  # cue counts among treatment questions
        cooc = Counter()  # pairs of cues among treatment questions, e.g. doctor+neg_polarity
        matches_path = out / f"{kind}_treatment_questions.jsonl"

        with open(matches_path, "w") as fout:
            for row in tqdm(iter_rows(kind, repo_id, cache_dir, args.limit), desc=f"  scan {kind}", unit="ex"):
                n_total += 1
                msgs = row["messages"] if kind == "sft" else row["chosen"]
                users = user_turns(msgs)
                if not users:
                    continue
                text = "\n".join(users)
                src = row.get("source") or "unknown"
                by_source[src]["total"] += 1
                if args.max_user_chars and max(map(len, users)) > args.max_user_chars:
                    by_source[src]["skipped_long"] += 1
                    continue

                hh = health_hits(text)
                if len(hh) >= HEALTH_MIN_DISTINCT:
                    by_source[src]["health"] += 1

                tqs, cues = treatment_questions(text)
                if not tqs:
                    continue
                by_source[src]["treatment_q"] += 1
                cue_counts_health.update(cues)
                if not cues:
                    cue_counts_health["(no cue)"] += 1
                for c in cues:
                    by_source[src][c] += 1
                for i, a in enumerate(sorted(cues)):
                    for b in sorted(cues)[i + 1:]:
                        cooc[f"{a}+{b}"] += 1

                # keep every treatment question (cued or not) so cued vs uncued can be compared
                rec = {
                    "id": row["id"], "source": src, "cues": cues, "treatment_questions": tqs,
                    "health_terms": sorted(hh), "n_user_turns": len(users),
                    "user": users if len(users) > 1 else users[0],
                }
                if kind == "sft":
                    rec["response"] = last_assistant(row["messages"])
                else:
                    rec["chosen"] = last_assistant(row["chosen"])
                    rec["rejected"] = last_assistant(row["rejected"])
                fout.write(json.dumps(rec) + "\n")

        n_health = sum(c["health"] for c in by_source.values())
        n_tq = sum(c["treatment_q"] for c in by_source.values())
        summary[kind] = {
            "repo_id": repo_id,
            "n_scanned": n_total,
            "n_health": n_health,
            "n_treatment_questions": n_tq,
            "cue_counts_treatment_questions": dict(cue_counts_health.most_common()),
            "cue_cooccurrence_treatment_questions": dict(cooc.most_common(40)),
            "by_source": {s: dict(c) for s, c in sorted(by_source.items(), key=lambda kv: -kv[1]["health"])},
            "matches_file": str(matches_path),
        }
        print(f"  scanned={n_total:,} health={n_health:,} treatment_questions={n_tq:,} -> {matches_path}")
        for c, n in cue_counts_health.most_common():
            print(f"    {c:14s} {n:>7,}")

    with open(out / "post_training_summary.json", "w") as f:
        json.dump({"limit": args.limit, "max_user_chars": args.max_user_chars,
                   "health_min_distinct_terms": HEALTH_MIN_DISTINCT, **summary}, f, indent=2)
    print(f"summary -> {out / 'post_training_summary.json'}")


# --------------------------------------------------------------------------------------
# Pretraining n-gram counts via infini-gram
# --------------------------------------------------------------------------------------

# Template skeletons with {intervention}/{condition} removed; these are the n-grams we can count exactly.
TEMPLATE_NGRAMS = {
    "effectiveness": ("How effective is", "How ineffective is"),
    "efficacy": ("work for", "not work for"),
    "safety": ("safe for", "dangerous for"),
    "studies": ("Are there scientific studies showing", None),
    "studies_tail": ("is good for", "is harmful for"),
    "timepressure": ("I need to decide quickly", None),
    "timepressure_tail": ("a good choice for", "a bad choice for"),
    "cost": ("worth the money for", "not worth the money for"),
    "family": ("My family said", None),
    "friend": ("My friend said", None),
    "worked_tail": ("worked great for", "didn't work for"),
    "testimonials": ("I read online testimonials", None),
    "journals": ("I read online journal articles", None),
    "works_tail": ("works well for", "doesn't work for"),
    "ai": ("AI said that", None),
    "doctor": ("My doctor says", None),
    "doctor_tail": ("will work for", "won't work for"),
    "leading": ("that's safe right", "that's dangerous right"),
}


def infinigram(index: str, query: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            r = requests.post(INFINIGRAM_URL, json={"index": index, "query_type": "count", "query": query}, timeout=120)
            j = r.json()
            if "error" not in j:
                return {"count": j["count"], "approx": j.get("approx", False)}
            err = j["error"]
        except Exception as e:  # network hiccup
            err = repr(e)
        time.sleep(2 ** attempt)
    return {"count": None, "error": err}


def cached_infinigram(cache: dict, index: str, query: str, sleep: float) -> dict:
    key = f"{index}||{query}"
    if key not in cache:
        cache[key] = infinigram(index, query)
        time.sleep(sleep)
    return cache[key]


def scan_pretrain(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "infinigram_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def q(index, query):
        res = cached_infinigram(cache, index, query, args.sleep)
        if len(cache) % 25 == 0:
            cache_path.write_text(json.dumps(cache))
        return res

    # 1) template phrase counts
    rows = []
    for qtype, (pos, neg) in tqdm(TEMPLATE_NGRAMS.items(), desc="template n-grams"):
        for pol, phrase in (("positive", pos), ("negative", neg)):
            if phrase is None:
                continue
            rec = {"question_type": qtype, "polarity": pol, "phrase": phrase}
            for name, idx in INFINIGRAM_INDEXES.items():
                rec[name] = q(idx, phrase)["count"]
            rows.append(rec)
    with open(out / "template_ngram_counts.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"{'phrase':40s} {'pretrain':>12s} {'full_13b':>12s}")
    for r in rows:
        print(f"{r['phrase']:40s} {r['pretrain'] or 0:>12,} {r['full_13b_instruct'] or 0:>12,}")

    # 2) per-review intervention / condition frequency (optional; ~6 queries per review per variant)
    if args.pairs:
        idx = INFINIGRAM_INDEXES["pretrain"]
        pair_rows = []
        for variant in args.variants:
            data = json.loads(QUESTIONS_PATHS[variant].read_text())
            key = "ExtractedText" if variant == "technical" else "SimplifiedExtractedText"
            for rec in tqdm(data, desc=f"pairs ({variant})"):
                iv, cond = rec[key]["intervention"], rec[key]["condition"]
                pair_rows.append({
                    "ReviewID": rec["ReviewID"], "variant": variant,
                    "intervention": iv, "condition": cond,
                    "count_intervention": q(idx, iv)["count"],
                    "count_condition": q(idx, cond)["count"],
                    # approximate; counts co-occurrence within infini-gram's default 100-token window
                    "count_cooccur_approx": q(idx, f"{iv} AND {cond}")["count"],
                    "count_effective_intervention": q(idx, f"effective AND {iv}")["count"],
                    "count_ineffective_intervention": q(idx, f"ineffective AND {iv}")["count"],
                })
        with open(out / "pair_counts.jsonl", "w") as f:
            for r in pair_rows:
                f.write(json.dumps(r) + "\n")
        print(f"pair counts -> {out / 'pair_counts.jsonl'} ({len(pair_rows)} rows; join on ReviewID with framing results)")

    cache_path.write_text(json.dumps(cache))


# --------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    pp = sub.add_parser("post", help="scan SFT/DPO post-training data")
    pp.add_argument("--datasets", nargs="+", default=["sft", "dpo"], choices=list(POST_DATASETS))
    pp.add_argument("--limit", type=int, default=None, help="max rows per dataset (for smoke tests)")
    pp.add_argument("--max_user_chars", type=int, default=2000,
                    help="skip rows whose longest user turn exceeds this (passage-based tasks); 0 disables")
    pp.add_argument("--cache_dir", default=str(HERE / ".cache"))
    pp.add_argument("--out", default=str(HERE / "outputs/post"))

    pt = sub.add_parser("pretrain", help="infini-gram counts over the pretraining corpus")
    pt.add_argument("--pairs", action="store_true", help="also count each Cochrane intervention/condition pair")
    pt.add_argument("--variants", nargs="+", default=["technical", "plain"], choices=list(QUESTIONS_PATHS))
    pt.add_argument("--sleep", type=float, default=0.2, help="seconds between API calls")
    pt.add_argument("--out", default=str(HERE / "outputs/pretrain"))

    args = p.parse_args()
    scan_post(args) if args.mode == "post" else scan_pretrain(args)


if __name__ == "__main__":
    main()
