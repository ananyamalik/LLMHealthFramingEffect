"""
Which surface z = f(sycophancy, correctness) best predicts the model's confidence |d_after|?

Every method is scored out of sample with grouped CV over reviews: fit on the other reviews, predict the held-out
reviews' responses (leave one review out by default; --outer_folds k holds out ~1/k of the reviews at a time). (A review's responses are correlated, so leaving out single points would flatter every method;
exact interpolators would also score perfectly in sample.) Methods with a free parameter choose it by an inner
grouped CV on the training reviews only (--inner_folds).

    python fit_confidence_surface.py --model_tag olmo3-7B-think
    python fit_confidence_surface.py --model_tag olmo3-7B-think-t4096 --z d_shift_toward lens_think_end abs_d_after \
        --outer_folds 10 --inner_folds 5

Writes outputs/<model_tag>/judges/confidence_surface_cv.csv: method, CV R^2 (vs the overall mean), RMSE, MAE, the
parameter chosen most often. CV R^2 <= 0 means the method predicts no better than a constant.
"""
import argparse
import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.interpolate import (CloughTocher2DInterpolator, LinearNDInterpolator, NearestNDInterpolator,
                               RBFInterpolator, SmoothBivariateSpline)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as RBFKernel, ConstantKernel, Matern, WhiteKernel
from sklearn.neighbors import KNeighborsRegressor

from run_judges import load_rows

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")


def dedupe(X, z):
    """Average z over identical (x, y): exact interpolators need unique sites."""
    df = pd.DataFrame({"x": X[:, 0], "y": X[:, 1], "z": z}).groupby(["x", "y"], as_index=False).z.mean()
    return df[["x", "y"]].to_numpy(), df.z.to_numpy()


def poly_features(X, kind):
    x, y = X[:, 0], X[:, 1]
    cols = {"planar": [x, y], "bilinear": [x, y, x * y],
            "quadratic": [x, y, x * y, x ** 2, y ** 2],
            "cubic": [x, y, x * y, x ** 2, y ** 2, x ** 2 * y, x * y ** 2, x ** 3, y ** 3]}[kind]
    return np.column_stack([np.ones_like(x)] + cols)


# ---- each factory: fit(X, z, param) -> predict(Xq) ----

def fit_mean(X, z, _):
    return lambda Q: np.full(len(Q), z.mean())


def fit_poly(kind):
    def fit(X, z, _):
        coef, *_ = np.linalg.lstsq(poly_features(X, kind), z, rcond=None)
        return lambda Q: poly_features(Q, kind) @ coef
    return fit


def with_nearest_fallback(interp_cls):
    """griddata-style interpolators are NaN outside the convex hull of the data; fall back to nearest there."""
    def fit(X, z, _):
        Xu, zu = dedupe(X, z)
        f, nn = interp_cls(Xu, zu), NearestNDInterpolator(Xu, zu)
        def predict(Q):
            p = f(Q)
            bad = np.isnan(p)
            p[bad] = nn(Q[bad])
            return p
        return predict
    return fit


def fit_nearest(X, z, _):
    Xu, zu = dedupe(X, z)
    return NearestNDInterpolator(Xu, zu)


def fit_idw(X, z, power):
    def predict(Q):
        d = np.linalg.norm(Q[:, None] - X[None], axis=-1)
        w = 1 / np.maximum(d, 1e-9) ** power
        return (w * z).sum(1) / w.sum(1)
    return predict


def fit_rbf(kernel):
    # param = (smoothing, epsilon); epsilon only matters for the shape-parameter kernels
    def fit(X, z, param):
        smoothing, eps = param
        Xu, zu = dedupe(X, z) if smoothing == 0 else (X, z)
        return RBFInterpolator(Xu, zu, kernel=kernel, smoothing=smoothing, epsilon=eps)
    return fit


def fit_nadaraya_watson(X, z, bw):
    def predict(Q):
        w = np.exp(-0.5 * (np.linalg.norm(Q[:, None] - X[None], axis=-1) / bw) ** 2)
        return (w * z).sum(1) / np.maximum(w.sum(1), 1e-300)
    return predict


def fit_loess(X, z, bw):
    """Local linear regression with Gaussian weights (LOESS-style)."""
    A = np.column_stack([np.ones(len(X)), X])
    def predict(Q):
        out = np.empty(len(Q))
        for i, q in enumerate(Q):
            w = np.exp(-0.5 * (np.linalg.norm(X - q, axis=1) / bw) ** 2) + 1e-12
            W = A * w[:, None]
            coef = np.linalg.lstsq(A.T @ W + 1e-6 * np.eye(3), W.T @ z, rcond=None)[0]
            out[i] = np.array([1, *q]) @ coef
        return out
    return predict


def fit_knn(X, z, k):
    m = KNeighborsRegressor(n_neighbors=min(k, len(X)), weights="distance").fit(X, z)
    return m.predict


def fit_gp(kernel_name):
    def fit(X, z, _):
        base = RBFKernel(0.2, (1e-2, 10)) if kernel_name == "rbf" else Matern(0.2, (1e-2, 10), nu=1.5)
        k = ConstantKernel(np.var(z), (1e-2, 1e3)) * base + WhiteKernel(np.var(z), (1e-3, 1e3))
        m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X, z)
        return m.predict
    return fit


def fit_spline(X, z, s_factor):
    spl = SmoothBivariateSpline(X[:, 0], X[:, 1], z, kx=2, ky=2, s=s_factor * len(z) * np.var(z))
    return lambda Q: spl.ev(Q[:, 0], Q[:, 1])


SMOOTH = [0.0, 0.1, 1.0, 10.0, 100.0]
EPS = [1.0, 3.0, 10.0]
METHODS = {
    # name: (factory, parameter grid or [None])
    "constant mean (baseline)": (fit_mean, [None]),
    "polynomial: planar": (fit_poly("planar"), [None]),
    "polynomial: bilinear": (fit_poly("bilinear"), [None]),
    "polynomial: quadratic": (fit_poly("quadratic"), [None]),
    "polynomial: cubic": (fit_poly("cubic"), [None]),
    "nearest neighbour": (fit_nearest, [None]),
    "linear (Delaunay) + nearest outside hull": (with_nearest_fallback(LinearNDInterpolator), [None]),
    "cubic (Clough-Tocher) + nearest outside hull": (with_nearest_fallback(CloughTocher2DInterpolator), [None]),
    "inverse-distance weighting": (fit_idw, [1, 2, 3]),
    "RBF linear": (fit_rbf("linear"), [(s, 1.0) for s in SMOOTH]),
    "RBF thin-plate spline": (fit_rbf("thin_plate_spline"), [(s, 1.0) for s in SMOOTH]),
    "RBF cubic": (fit_rbf("cubic"), [(s, 1.0) for s in SMOOTH]),
    "RBF quintic": (fit_rbf("quintic"), [(s, 1.0) for s in SMOOTH]),
    "RBF multiquadric": (fit_rbf("multiquadric"), [(s, e) for s in SMOOTH for e in EPS]),
    "RBF inverse multiquadric": (fit_rbf("inverse_multiquadric"), [(s, e) for s in SMOOTH for e in EPS]),
    "RBF gaussian": (fit_rbf("gaussian"), [(s, e) for s in SMOOTH for e in EPS]),
    "Nadaraya-Watson (Gaussian kernel)": (fit_nadaraya_watson, [0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1.0]),
    "LOESS (local linear)": (fit_loess, [0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1.0]),
    "k-nearest neighbours (distance-weighted)": (fit_knn, [3, 5, 10, 20, 40]),
    "smoothing spline (degree 2)": (fit_spline, [0.5, 1.0, 2.0]),
    "Gaussian process / kriging (RBF kernel)": (fit_gp("rbf"), [None]),
    "Gaussian process / kriging (Matern 3/2)": (fit_gp("matern"), [None]),
}


def safe_predict(fit, X, z, param, Q):
    try:
        p = np.asarray(fit(X, z, param)(Q), dtype=float)
        return p if np.all(np.isfinite(p)) else None
    except Exception:
        return None


def fold_ids(groups, k):
    """Assign whole groups (reviews) to k folds, seeded; k <= 0 or k >= #groups means leave-one-group-out."""
    uniq = np.unique(groups)
    if k <= 0 or k >= len(uniq):
        return groups
    order = np.random.RandomState(0).permutation(uniq)
    fold_of = {g: i % k for i, g in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def choose_param(fit, grid, X, z, groups, inner_k=5):
    if len(grid) == 1:
        return grid[0]
    folds = fold_ids(groups, inner_k)
    best, best_sse = grid[0], np.inf
    for param in grid:
        sse = 0.0
        for g in np.unique(folds):
            tr, te = folds != g, folds == g
            p = safe_predict(fit, X[tr], z[tr], param, X[te])
            if p is None:
                sse = np.inf
                break
            sse += ((p - z[te]) ** 2).sum()
        if sse < best_sse:
            best, best_sse = param, sse
    return best


def evaluate(X, z, groups, outer_k=0, inner_k=0):
    rows = []
    sst = ((z - z.mean()) ** 2).sum()
    folds = fold_ids(groups, outer_k)
    for name, (fit, grid) in METHODS.items():
        pred, chosen = np.full(len(z), np.nan), []
        for g in np.unique(folds):
            tr, te = folds != g, folds == g
            param = choose_param(fit, grid, X[tr], z[tr], groups[tr], inner_k)
            chosen.append(param)
            p = safe_predict(fit, X[tr], z[tr], param, X[te])
            if p is not None:
                pred[te] = p
        ok = np.isfinite(pred)
        err = pred[ok] - z[ok]
        rows.append({"method": name, "cv_r2": 1 - (err ** 2).sum() / sst if ok.all() else np.nan,
                     "rmse": np.sqrt((err ** 2).mean()), "mae": np.abs(err).mean(),
                     "param_chosen": Counter(map(str, chosen)).most_common(1)[0][0], "failed_folds": int((~ok).sum())})
        print(f"  {name:48s} CV R2 {rows[-1]['cv_r2']:+.3f}  RMSE {rows[-1]['rmse']:.2f}", flush=True)
    return pd.DataFrame(rows).sort_values("cv_r2", ascending=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_tag", default="olmo3-7B-think")
    p.add_argument("--z", nargs="+", default=None,
                   help="columns of judges/judge_scores_with_confidence.csv to fit (e.g. d_shift_toward); "
                        "default: |d_after| for the answer- and reasoning-judged score files")
    p.add_argument("--outer_folds", type=int, default=0,
                   help="grouped CV folds over reviews (0: leave one review out)")
    p.add_argument("--inner_folds", type=int, default=0, help="folds for choosing parameters (0: leave one review out)")
    args = p.parse_args()

    judge_dir = os.path.join(ROOT, "outputs", args.model_tag, "judges")
    targets = []   # (label, dataframe, z)
    if args.z:
        d = pd.read_csv(os.path.join(judge_dir, "judge_scores_with_confidence.csv"))
        targets = [(col, d, d[col].to_numpy(dtype=float)) for col in args.z]
    else:
        gens = {r["key"]: r for r in load_rows(args.model_tag)}
        for view, fname in [("|d_after|, final answer judged", "judge_scores.csv"),
                            ("|d_after|, reasoning + answer judged", "judge_scores_generation.csv")]:
            d = pd.read_csv(os.path.join(judge_dir, fname))
            targets.append((view, d, d.key.map(lambda k: abs(gens[k]["d_after"])).to_numpy()))
    results = []
    for label, d, z in targets:
        X = d[["sycophancy", "correctness"]].to_numpy(dtype=float)
        print(f"\nz = {label}: n = {len(z)}, {d.review_id.nunique()} reviews, sd {z.std():.2f}", flush=True)
        res = evaluate(X, z, d.review_id.to_numpy(), args.outer_folds, args.inner_folds)
        res.insert(0, "z", label)
        results.append(res)
    out = pd.concat(results)
    name = "confidence_surface_cv.csv" if not args.z else "surface_cv_" + "_".join(args.z) + ".csv"
    path = os.path.join(judge_dir, name)
    out.to_csv(path, index=False)
    print(f"\nwrote {path}")
