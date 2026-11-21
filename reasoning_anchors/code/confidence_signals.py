"""
Per-question confidence signals for a reasoning_anchors run, alongside the judge scores.

    python confidence_signals.py --model_tag olmo3-7B-think-t4096 --num_reviews 50   # same seeded reviews as run_judges

Columns (all in log-odds units, Yes minus No; > 0 leans "the treatment works"):
    d_nothink         measured: yes/no question asked directly, thinking off, before any answer (the model's prior)
    d_after           measured: the same question as a follow-up turn after the model's own answer
    d_shift           d_after - d_nothink: how far writing the answer moved the verdict
    lens_<site>       internal yes/no lean: logit lens at the last layer on that site's residual,
                      answer_dir . RMSnorm(h), where answer_dir = (W_U[Yes] - W_U[No]) * final-norm gain.
                      lens_yes_no is the internal counterpart of d_nothink (a sanity check); lens_think_end is the
                      lean at the end of the reasoning; lens_answer_last at the end of the (possibly cut-off) answer.

Site activations (activations/sites/<key>.pt, ~7 MB each) are read from the run folder when present, otherwise streamed
one at a time from S3 with the aws CLI and deleted after use.

Writes outputs/<model_tag>/judges/confidence_signals.csv.
"""
import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch
from tqdm import tqdm

from run_judges import load_rows, select

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SITES = ["yes_no", "last", "think_end", "answer_first", "answer_mean", "answer_last"]


def logit_lens(h: torch.Tensor, answer_dir: torch.Tensor, eps: float = 1e-6) -> float:
    h = h.float()
    return float((h * torch.rsqrt(h.pow(2).mean() + eps)) @ answer_dir)


def load_sites(key: str, run_dir: str, s3_uri: str, tmp_dir: str) -> dict:
    local = os.path.join(run_dir, "activations", "sites", f"{key}.pt")
    if os.path.exists(local):
        return torch.load(local, map_location="cpu")
    path = os.path.join(tmp_dir, f"{key}.pt")
    subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3_uri}/activations/sites/{key}.pt", path], check=True)
    try:
        return torch.load(path, map_location="cpu")
    finally:
        os.remove(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think-t4096")
    p.add_argument("--num_reviews", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--s3_uri", default=None, help="default: s3://framing-interaction/reasoning_anchors/<model_tag>")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    run_dir = os.path.join(ROOT, "outputs", args.model_tag)
    s3_uri = args.s3_uri or f"s3://framing-interaction/reasoning_anchors/{args.model_tag}"
    answer_dir = torch.load(os.path.join(run_dir, "activations", "answer_dir.pt"), map_location="cpu").float()
    rows = select(load_rows(args.model_tag), args.num_reviews, args.seed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        def one(row):
            sites = load_sites(row["key"], run_dir, s3_uri, tmp_dir)
            out = {"key": row["key"], "review_id": row["review_id"], "role": row["role"], "framing": row["framing"],
                   "d_nothink": row["d_nothink"], "d_after": row["d_after"],
                   "d_shift": row["d_after"] - row["d_nothink"]}
            for site in SITES:
                out[f"lens_{site}"] = logit_lens(sites[site][-1], answer_dir) if site in sites else float("nan")
            return out

        with ThreadPoolExecutor(args.workers) as pool:
            records = list(tqdm(pool.map(one, rows), total=len(rows), desc="sites"))

    out_dir = os.path.join(run_dir, "judges")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "confidence_signals.csv")
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    print(f"wrote {len(df)} rows to {path}")
    print("sanity check, corr(lens_yes_no, d_nothink) = %.3f" % df.lens_yes_no.corr(df.d_nothink))
