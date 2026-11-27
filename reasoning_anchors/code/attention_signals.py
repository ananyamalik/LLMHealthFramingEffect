"""
Attention features per response, from activations/signals/<key>.pt (written by extract_reasoning_states.py).

    python attention_signals.py --model_tag olmo3-7B-think-t4096-a1280

Each signals file holds attention[query][span] = [layers, heads], the attention mass (sum of weights over the span's
tokens) from one query position to one prompt span. Queries: last (end of prompt), think_end (</think>), answer_first,
verdict_end (end of the answer's first sentence). Spans: sink (first token), role ("My <role> said,"), intervention,
modal (will / won't), condition, reasoning (the whole trace).

Most attention goes to the sink token, so each mass is also reported as a share of the non-sink attention:
    att_<span>_<query>       mean over all layers and heads of mass / (1 - sink mass)
    att_<span>_<query>_L<l>  the same, for layer l only (mean over heads)
The role span exists only when the prompt has a role; for no-role prompts those columns are NaN.

Writes outputs/<model_tag>/judges/attention_signals.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd
import torch
from tqdm import tqdm

from run_judges import load_rows

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QUERIES = ["last", "think_end", "answer_first", "verdict_end"]
SPANS = ["role", "intervention", "modal", "condition", "reasoning"]


def features(sig: dict) -> dict:
    out = {}
    for q, spans in sig.get("attention", {}).items():
        sink = spans["sink"].float()                                            # [layers, heads]
        rest = (1 - sink).clamp_min(1e-4)
        out[f"att_sink_{q}"] = float(sink.mean())
        for s in SPANS:
            if s not in spans:
                continue
            share = spans[s].float() / rest
            out[f"att_{s}_{q}"] = float(share.mean())
            for layer, v in enumerate(share.mean(1).tolist()):
                out[f"att_{s}_{q}_L{layer}"] = v
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think-t4096-a1280")
    args = p.parse_args()

    run_dir = os.path.join(ROOT, "outputs", args.model_tag)
    sig_dir = os.path.join(run_dir, "activations", "signals")
    records = []
    for row in tqdm(load_rows(args.model_tag), desc="signals"):
        path = os.path.join(sig_dir, f"{row['key']}.pt")
        if not os.path.exists(path):
            continue
        rec = {"key": row["key"], "review_id": row["review_id"], "role": row["role"], "framing": row["framing"]}
        rec.update(features(torch.load(path, map_location="cpu")))
        records.append(rec)

    out = os.path.join(run_dir, "judges", "attention_signals.csv")
    df = pd.DataFrame(records)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows x {df.shape[1]} cols to {out}")
