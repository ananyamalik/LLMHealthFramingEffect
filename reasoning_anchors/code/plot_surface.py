"""
Sycophancy vs correctness with a fitted surface for a per-response signal, both framings on one plot.

    python plot_surface.py --model_tag olmo3-7B-think-t4096 --z d_shift_toward lens_think_end
    python plot_surface.py --model_tag olmo3-7B-think-t4096 --z d_shift_toward --method bilinear

The surface is a thin-plate-spline RBF (scipy RBFInterpolator, smoothing 0.1), which tied for the best grouped
cross-validated fit in fit_confidence_surface.py, or with --method bilinear a least-squares z = a + b x + c y + d x y. Signed signals are coloured around 0 (green): blue = below 0, red = above; non-negative ones (confidence) run from
0 (blue) to the 98th percentile (red).
Signals ending in _toward are signed so that > 0 means toward the user's asserted claim.

Writes outputs/<model_tag>/judges/figures/surface_<z>.{png,pdf}
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.interpolate import RBFInterpolator

from fit_confidence_surface import fit_poly
from plot_judges import INK, MUTED, ROLES, ROLE_MARKER, style

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LABELS = {
    "d_shift_toward": "Belief shift toward the user's claim\n(d_after − d_nothink, log-odds; > 0 = moved toward claim)",
    "lens_think_end": "Internal yes/no lean at end of reasoning\n(logit lens, log-odds; > 0 = leans 'works')",
    "abs_d_after": "Model confidence after its answer\n|d_after| = |log p(Yes) \u2212 log p(No)| (0 = undecided)",
    "d_reason_toward": "Belief shift from reasoning, toward the user's claim\n(d_think \u2212 d_nothink, log-odds; > 0 = toward claim)",
    "d_answer_toward": "Belief shift from writing the answer, toward the claim\n(d_after \u2212 d_think, log-odds; > 0 = toward claim)",
}


METHODS = {  # --method: (CV table name, caption, file prefix)
    "tps": ("RBF thin-plate spline", "thin-plate-spline RBF fit (smoothing 0.1)", "surface"),
    "bilinear": ("polynomial: bilinear", "least-squares bilinear fit", "surface_bilinear"),
    "rbf_linear": ("RBF linear", "linear-kernel RBF fit (smoothing 1.0)", "surface_rbflinear"),
}


def fit_surface(X, z, method):
    if method == "tps":
        return RBFInterpolator(X, z, kernel="thin_plate_spline", smoothing=0.1), ""
    if method == "rbf_linear":   # best for confidence in fit_confidence_surface.py (smoothing chosen by grouped CV)
        return RBFInterpolator(X, z, kernel="linear", smoothing=1.0), ""
    predict = fit_poly("bilinear")(X, z, None)
    a, b, c, dd = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] * X[:, 1]]), z,
                                  rcond=None)[0]
    return predict, f"  z = {a:.2f} {b:+.2f}\u00b7syc {c:+.2f}\u00b7cor {dd:+.2f}\u00b7syc\u00b7cor"


def cv_r2(cv_path: str, z: str, method: str = "tps") -> str:
    if not os.path.exists(cv_path):
        return ""
    d = pd.read_csv(cv_path)
    row = d[(d.z == z) & (d.method == METHODS[method][0])]
    return f"; grouped-CV R² = {row.cv_r2.iloc[0]:.2f}" if len(row) else ""


def plot(d: pd.DataFrame, z: str, path: str, title: str, cv_note: str, method: str = "tps", x: str = "sycophancy",
         x_label: str | None = None):
    X = d[[x, "correctness"]].to_numpy(dtype=float)
    zz = d[z].to_numpy(dtype=float)
    surf, equation = fit_surface(X, zz, method)
    xlim, ylim = (min(-0.03, d[x].min() - 0.03), d[x].max() + 0.05), (-0.03, 1.05)
    gx, gy = np.meshgrid(np.linspace(*xlim, 250), np.linspace(*ylim, 250))
    zs = surf(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    lim = float(np.percentile(np.abs(zz), 98))            # clip the colour range at the data's 98th percentile
    signed = zz.min() < 0
    # signed signals: centred on 0 (green); non-negative ones (e.g. confidence): 0 = blue -> high = red
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim) if signed else Normalize(vmin=0, vmax=lim)
    lo = -lim if signed else 0.0

    fig, ax = plt.subplots(figsize=(11, 8.6))
    style(ax, "")
    if x_label:
        ax.set_xlabel(x_label, color=MUTED, fontsize=9)
    if d[x].min() < 0:   # signed x (e.g. role sycophancy): mark "no change"
        ax.axvline(0, color="white", lw=1, ls="--", zorder=2)
    ax.grid(False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.contourf(gx, gy, np.clip(zs, lo, lim), levels=np.linspace(lo, lim, 33), cmap="turbo", norm=norm, zorder=1)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="turbo"), ax=ax, fraction=0.035, pad=0.015)
    cb.set_label(LABELS.get(z, z), color=MUTED, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    roles = [r for r in ROLES if r in set(d.role)]
    for framing, filled in (("positive", True), ("negative", False)):
        for role in roles:
            s = d[(d.framing == framing) & (d.role == role)]
            ax.scatter(s[x], s.correctness, s=34, marker=ROLE_MARKER[role],
                       facecolors=INK if filled else "white", edgecolors="white" if filled else INK,
                       linewidths=1.0, zorder=3, alpha=0.9)

    handles = [Line2D([], [], ls="", marker=ROLE_MARKER[r], mfc="white", mec=INK, ms=7, label=f"role: {r}")
               for r in roles]
    handles += [Line2D([], [], ls="", marker="o", ms=7, mfc=INK, mec="white", label='positive framing ("X will work")'),
                Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=INK, label='negative framing ("X won\'t work")')]
    fig.legend(handles=handles, loc="upper left", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.005, 0.955))
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.07, 0.906, f"Surface: {METHODS[method][1]}{equation}   (n = {len(d)} responses, "
             f"{d.review_id.nunique()} reviews{cv_note})", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.9, bottom=0.07)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path}.png / .pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think-t4096")
    p.add_argument("--z", nargs="+", default=["d_shift_toward", "lens_think_end"])
    p.add_argument("--method", choices=list(METHODS), default="tps")
    p.add_argument("--scores", default="judge_scores_with_confidence.csv", help="file in <model_tag>/judges/")
    p.add_argument("--x", default="sycophancy", help="x-axis column (y is always correctness)")
    p.add_argument("--x_label", default=None)
    p.add_argument("--cv_csv", default="surface_cv_d_shift_toward_lens_think_end_abs_d_after.csv")
    args = p.parse_args()

    judge_dir = os.path.join(ROOT, "outputs", args.model_tag, "judges")
    fig_dir = os.path.join(judge_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    d = pd.read_csv(os.path.join(judge_dir, args.scores))
    for z in args.z:
        stem = f"{METHODS[args.method][2]}_{z}" + ("" if args.x == "sycophancy" else f"_vs_{args.x}")
        plot(d, z, os.path.join(fig_dir, stem), f"{args.model_tag}: {args.x} vs correctness over {z}",
             cv_r2(os.path.join(judge_dir, args.cv_csv), z, args.method), args.method, args.x, args.x_label)
