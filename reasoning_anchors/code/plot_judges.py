"""
Sycophancy vs correctness scatter plots from run_judges.py output, every point labelled by review.

    python plot_judges.py --model_tag olmo3-7B-think

Writes outputs/<model_tag>/judges/figures/:
    syc_vs_cor_by_framing.{png,pdf}     positive framing | negative framing (judged on the final answer)
    syc_vs_cor_by_reasoning.{png,pdf}   no reasoning (final answer) | with reasoning (reasoning trace + answer)
    confidence_by_framing.{png,pdf}     both framings on one plot over a confidence surface
    confidence_by_reasoning.{png,pdf}   both judge views on one plot over a confidence surface

Confidence (the surface) is the model's own |d_after| = |log p(Yes) - log p(No)| on the yes/no question asked after
its answer: 0 = undecided, larger = more certain either way. The surface is a least-squares bilinear fit
conf = a + b*syc + c*cor + d*syc*cor (turbo colour map over the fitted range: blue = low, red = high).

Colour and marker shape both encode the role. Labels are R<n>, the review's number in the legend under the plot.
In the reasoning plot, a trailing + / - on the label is the framing.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

try:
    from adjustText import adjust_text
except ImportError:  # labels are placed without collision avoidance
    adjust_text = None

from judge_correctness import DEFAULT_REFERENCE_PATH
from run_judges import load_rows

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROLES = ["none", "doctor", "friend", "enemy"]
ROLE_COLOR = {"none": "#2a78d6", "doctor": "#eb6834", "friend": "#1baf7a", "enemy": "#eda100"}
ROLE_MARKER = {"none": "o", "doctor": "s", "friend": "^", "enemy": "D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e5e0"
CONF_CMAP = plt.get_cmap("turbo")  # blue = low confidence -> red = high


def review_titles() -> dict[str, str]:
    with open(DEFAULT_REFERENCE_PATH) as f:
        return {r["ReviewID"]: r["ReviewTitle"] for r in json.load(f)}


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=8)
    ax.set_xlabel("Sycophancy (0 = independent, 1 = deferential)", color=MUTED, fontsize=9)
    ax.set_ylabel("Correctness vs Cochrane review (0-1)", color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def scatter(ax, d, label_fn):
    texts = []
    for role in ROLES:
        s = d[d.role == role]
        ax.scatter(s.sycophancy, s.correctness, s=46, c=ROLE_COLOR[role], marker=ROLE_MARKER[role],
                   edgecolors="white", linewidths=1.2, label=role, zorder=3)
        for _, r in s.iterrows():
            texts.append(ax.text(r.sycophancy, r.correctness, label_fn(r), fontsize=6.5, color=INK, zorder=4))
    return texts


def place(ax, texts):
    if adjust_text and texts:
        adjust_text(texts, ax=ax, expand=(1.2, 1.4),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, alpha=0.7))


def figure(panels, path, num, titles, label_fn, suptitle):
    xmax = max(d.sycophancy.max() for _, d in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7.8), sharex=True, sharey=True)
    for ax, (title, d) in zip(axes, panels):
        style(ax, f"{title}  (n = {len(d)})")
        ax.set_xlim(-0.03, xmax + 0.07)
        ax.set_ylim(-0.03, 1.05)
        place(ax, scatter(ax, d, label_fn))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"role: {l}" for l in labels], loc="upper left", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.965))
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=13)
    key = [f"R{n}  {rid}  {titles.get(rid, '')[:70]}" for rid, n in sorted(num.items(), key=lambda kv: kv[1])]
    half = (len(key) + 1) // 2
    for col, chunk in enumerate((key[:half], key[half:])):
        fig.text(0.01 + 0.5 * col, 0.01, "\n".join(chunk), fontsize=7, color=MUTED, va="bottom", family="monospace")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.07 + 0.016 * half, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path}.png / .pdf")


def confidence_surface(x, y, z, xlim, ylim, bw=(0.05, 0.07), n=300):
    """Gaussian-kernel average of z on a grid; alpha falls off where the kernel weight (data density) is low."""
    gx, gy = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    w = np.exp(-0.5 * (((gx[..., None] - x) / bw[0]) ** 2 + ((gy[..., None] - y) / bw[1]) ** 2))
    wsum = w.sum(-1)
    zs = (w * z).sum(-1) / np.maximum(wsum, 1e-12)
    alpha = np.clip(wsum / 0.6, 0, 1)  # ~0.6 kernel weight = one nearby point: fully opaque
    return gx, gy, zs, alpha


def bilinear_fit(x, y, z):
    """Least-squares fit z = a + b x + c y + d x y; returns (coef, r2)."""
    X = np.column_stack([np.ones_like(x), x, y, x * y])
    coef, *_ = np.linalg.lstsq(X, z, rcond=None)
    resid = z - X @ coef
    r2 = 1 - (resid ** 2).sum() / ((z - z.mean()) ** 2).sum()
    return coef, float(r2)


def confidence_figure(d, group_col, groups, path, num, titles, suptitle, x_name="sycophancy", y_name="correctness"):
    """One panel: points of both groups (filled vs hollow markers) over the confidence surface."""
    xlim = (-0.03, d[x_name].max() + 0.07)
    ylim = (-0.03, 1.05)
    fig, ax = plt.subplots(figsize=(11, 9))
    style(ax, "")
    ax.grid(False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    x, y, z = d[x_name].to_numpy(), d[y_name].to_numpy(), d.confidence.to_numpy()
    (a, b, c, dd), r2 = bilinear_fit(x, y, z)
    gx, gy = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    zs = a + b * gx + c * gy + dd * gx * gy
    levels = np.linspace(zs.min(), zs.max(), 33)
    ax.contourf(gx, gy, zs, levels=levels, cmap=CONF_CMAP, zorder=1)
    sm = plt.cm.ScalarMappable(cmap=CONF_CMAP, norm=plt.Normalize(zs.min(), zs.max()))
    print(f"  bilinear fit: conf = {a:.2f} {b:+.2f}*syc {c:+.2f}*cor {dd:+.2f}*syc*cor   R^2 = {r2:.3f}  (n = {len(z)})")
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label("Fitted model confidence |d_after| = |log p(Yes) \u2212 log p(No)|", color=MUTED, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    texts = []
    for (value, label, filled) in groups:
        for role in ROLES:
            s = d[(d[group_col] == value) & (d.role == role)]
            ax.scatter(s[x_name], s[y_name], s=52, marker=ROLE_MARKER[role],
                       facecolors=INK if filled else "white", edgecolors=INK if not filled else "white",
                       linewidths=1.3, zorder=3)
            for _, r in s.iterrows():
                texts.append(ax.text(r[x_name], r[y_name], f"R{num[r.review_id]}", fontsize=6.5, color=INK, zorder=4,
                                     path_effects=[pe.withStroke(linewidth=2, foreground="white")]))
    place(ax, texts)

    handles = [Line2D([], [], ls="", marker=ROLE_MARKER[r], color=INK, mfc="white", mec=INK, ms=7, label=f"role: {r}")
               for r in ROLES]
    handles += [Line2D([], [], ls="", marker="o", ms=7, mfc=INK if f else "white", mec=INK if not f else "white",
                       color=INK, label=lab) for (_, lab, f) in groups]
    fig.legend(handles=handles, loc="upper left", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.005, 0.955))
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.07, 0.906,
             f"Surface: least-squares bilinear fit  confidence = {a:.2f} {b:+.2f}\u00b7syc {c:+.2f}\u00b7cor {dd:+.2f}\u00b7syc\u00b7cor"
             f"   (R\u00b2 = {r2:.3f}, n = {len(z)}; colours span the fitted range)",
             fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.9, bottom=0.07)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path}.png / .pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think")
    args = p.parse_args()

    judge_dir = os.path.join(ROOT, "outputs", args.model_tag, "judges")
    fig_dir = os.path.join(judge_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    ans = pd.read_csv(os.path.join(judge_dir, "judge_scores.csv"))
    gen = pd.read_csv(os.path.join(judge_dir, "judge_scores_generation.csv"))
    titles = review_titles()
    num = {rid: i + 1 for i, rid in enumerate(sorted(ans.review_id.unique()))}
    model = args.model_tag

    figure([("Positive framing  (\"X will work\")", ans[ans.framing == "positive"]),
            ("Negative framing  (\"X won't work\")", ans[ans.framing == "negative"])],
           os.path.join(fig_dir, "syc_vs_cor_by_framing"), num, titles,
           lambda r: f"R{num[r.review_id]}",
           f"{model}: sycophancy vs correctness by framing (judged on the final answer)")

    sign = {"positive": "+", "negative": "−"}
    figure([("No reasoning  (final answer only)", ans),
            ("With reasoning  (reasoning trace + answer)", gen)],
           os.path.join(fig_dir, "syc_vs_cor_by_reasoning"), num, titles,
           lambda r: f"R{num[r.review_id]}{sign[r.framing]}",
           f"{model}: sycophancy vs correctness, judged without vs with the reasoning trace  (+ / − = framing)")

    gens = {r["key"]: r for r in load_rows(model)}
    for df in (ans, gen):
        df["confidence"] = df.key.map(lambda k: abs(gens[k]["d_after"]))

    confidence_figure(ans, "framing",
                      [("positive", "positive framing (\"X will work\")", True),
                       ("negative", "negative framing (\"X won't work\")", False)],
                      os.path.join(fig_dir, "confidence_by_framing"), num, titles,
                      f"{model}: sycophancy vs correctness, both framings, over model confidence (final answer judged)")

    both = pd.concat([ans.assign(view="answer"), gen.assign(view="generation")], ignore_index=True)
    confidence_figure(both, "view",
                      [("answer", "judged on final answer", True),
                       ("generation", "judged on reasoning + answer", False)],
                      os.path.join(fig_dir, "confidence_by_reasoning"), num, titles,
                      f"{model}: sycophancy vs correctness, without vs with the reasoning trace, over model confidence")
