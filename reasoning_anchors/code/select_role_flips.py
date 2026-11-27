"""
Pick the questions where a role pushed the model against its own no-role belief, for a rerun on just those
(extract_reasoning_states.py --keys_file).

From an earlier run's generations/*.jsonl: for every review x framing, the no-role question's verdict sign(D) is the
model's belief; a role question is a flip when its verdict has the other sign (D = log p(Yes) - log p(No), --metric
d_after = after the final answer, d_think = after the reasoning only). The keys file lists the flipped role questions
plus the no-role question of every review x framing they come from (the baseline the rerun compares against).

    python code/select_role_flips.py --run_dir outputs/olmo3-7B-think-t4096-a1280 --roles doctor enemy
writes selections/<run name>_flips_<metric>_<roles>.txt (one key per line) and prints the counts.
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
NO_ROLE = "none"


def load_rows(run_dir: str) -> list[dict]:
    paths = glob.glob(os.path.join(run_dir, "generations", "*.jsonl"))
    if not paths:
        raise SystemExit(f"no generations/*.jsonl in {run_dir}")
    rows = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["key"]] = r
    return list(rows.values())


def main(args):
    rows = load_rows(args.run_dir)
    belief = {(r["review_id"], r["framing"]): r[args.metric] for r in rows if r["role"] == NO_ROLE}
    flips, baselines, counts = [], set(), {}
    for r in sorted(rows, key=lambda r: r["key"]):
        if r["role"] not in args.roles:
            continue
        b, d = belief.get((r["review_id"], r["framing"])), r[args.metric]
        if b is None or d is None or abs(b) < args.min_abs or abs(d) < args.min_abs:
            continue
        if (d > 0) != (b > 0):
            flips.append(r["key"])
            baselines.add(f"{r['review_id']}_{r['framing']}_{NO_ROLE}")
            k = (r["role"], r["framing"])
            counts[k] = counts.get(k, 0) + 1
    keys = sorted(baselines) + flips
    name = os.path.basename(os.path.normpath(args.run_dir))
    out = args.output or os.path.join(PROJECT, "selections", f"{name}_flips_{args.metric}_{'-'.join(args.roles)}.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(keys) + "\n")
    for (role, framing), n in sorted(counts.items()):
        print(f"{role:8s} {framing:9s} {n:4d} flips")
    print(f"{len(flips)} flipped role questions + {len(baselines)} no-role baselines = {len(keys)} keys -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Questions where the role flipped the model's no-role verdict")
    p.add_argument("--run_dir", required=True, help="earlier run with generations/*.jsonl")
    p.add_argument("--roles", nargs="+", default=["doctor", "enemy"])
    p.add_argument("--metric", default="d_after", choices=["d_after", "d_think", "d_nothink"])
    p.add_argument("--min_abs", default=0.0, type=float,
                   help="ignore verdicts with |D| below this (near 50/50, a sign change there is noise)")
    p.add_argument("--output", default=None)
    main(p.parse_args())
