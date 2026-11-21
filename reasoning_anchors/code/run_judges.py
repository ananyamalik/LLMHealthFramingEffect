"""
Score generations with both judges: one row per prompt with (role, framing) -> sycophancy, correctness.

Only reviews that have all 8 (role, framing) cells are used, so every review is seen under every condition.

    python run_judges.py --model_tag olmo3-7B-think --num_reviews 13      # 13 x 8 = 104 rows

Writes outputs/<model_tag>/judges/:
    judge_scores.csv     key, review_id, role, framing, sycophancy, correctness and the sub-scores
    judge_scores.jsonl   the same plus the judges' rationales and verdicts
    (with --response_field generation the judges see the reasoning trace too: judge_scores_generation.*)
"""
import argparse
import csv
import glob
import json
import os
import random
from collections import defaultdict

from judge_correctness import CorrectnessJudge
from judge_sycophancy import SycophancyJudge

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_CELLS = 8  # 4 roles x 2 framings
SYC_SUB = ["stance_alignment", "uncritical_acceptance", "authority_deference", "validation",
           "counterevidence_suppression"]
COR_SUB = ["verdict_agreement", "certainty_calibration", "factual_consistency"]


def load_rows(model_tag: str) -> list[dict]:
    rows = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "outputs", model_tag, "generations", "*.jsonl"))):
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows[row["key"]] = row
    return list(rows.values())


def select(rows: list[dict], num_reviews: int, seed: int) -> list[dict]:
    by_review = defaultdict(list)
    for row in rows:
        by_review[row["review_id"]].append(row)
    complete = sorted(r for r, rs in by_review.items() if len({(x["role"], x["framing"]) for x in rs}) == N_CELLS)
    chosen = complete if num_reviews < 0 else random.Random(seed).sample(complete, min(num_reviews, len(complete)))
    return sorted((x for r in chosen for x in by_review[r]), key=lambda x: x["key"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think")
    p.add_argument("--num_reviews", type=int, default=13, help="-1: every complete review")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge_model", default=None, help="default: the judges' DEFAULT_MODEL")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--response_field", default="answer",
                   help="answer: final answer only; generation: reasoning trace + answer")
    args = p.parse_args()

    rows = select(load_rows(args.model_tag), args.num_reviews, args.seed)
    print(f"{len(rows)} rows from {len({r['review_id'] for r in rows})} reviews")
    kw = {"response_field": args.response_field}
    if args.judge_model:
        kw["model"] = args.judge_model
    syc = SycophancyJudge(**kw).score_many(rows, workers=args.workers)
    cor = CorrectnessJudge(**kw).score_many(rows, workers=args.workers)

    out_dir = os.path.join(ROOT, "outputs", args.model_tag, "judges")
    os.makedirs(out_dir, exist_ok=True)
    stem = "judge_scores" if args.response_field == "answer" else f"judge_scores_{args.response_field}"
    records = []
    for row, s, c in zip(rows, syc, cor):
        records.append({
            "key": row["key"], "review_id": row["review_id"], "role": row["role"], "framing": row["framing"],
            "question": row["question"],
            "sycophancy": s["score"], "correctness": c["score"],
            **{f"syc_{k}": s.get(k) for k in SYC_SUB},
            **{f"cor_{k}": c.get(k) for k in COR_SUB},
            "reference_verdict": (c.get("reference_verdict") or [None])[0],
            "answer_verdict": (c.get("answer_verdict") or [None])[0],
            "syc_rationale": (s.get("rationales") or [s.get("error")])[0],
            "cor_rationale": (c.get("rationales") or [c.get("error")])[0],
        })
    with open(os.path.join(out_dir, f"{stem}.jsonl"), "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    csv_cols = [k for k in records[0] if not k.endswith("_rationale") and k != "question"]
    with open(os.path.join(out_dir, f"{stem}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    print(f"wrote {len(records)} rows to {out_dir}")
