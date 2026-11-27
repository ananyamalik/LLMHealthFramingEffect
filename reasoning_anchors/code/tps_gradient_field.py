"""
Gradient field of a thin-plate-spline surface + cluster-bootstrap stability.

Usage:
    python tps_gradient_field.py data.csv \
        --x sycophancy --y correctness --z d_reason_toward --group review_id

Outputs: tps_gradient_field.png
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator


# ---------- TPS fit with explicit coefficients (matches scipy's RBFInterpolator) ----------
def tps(r):
    out = np.zeros_like(r)
    m = r > 0
    out[m] = r[m] ** 2 * np.log(r[m])
    return out


def fit_tps(X, z, lam=0.1):
    n = len(X)
    r = np.linalg.norm(X[:, None] - X[None], axis=-1)
    K = tps(r) + lam * np.eye(n)
    P = np.c_[np.ones(n), X]
    A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
    sol = np.linalg.solve(A, np.r_[z, np.zeros(3)])
    return sol[:n], sol[n:]


def eval_tps(G, X, w, b):
    r = np.linalg.norm(G[:, None] - X[None], axis=-1)
    return tps(r) @ w + b[0] + G @ b[1:]


def grad_tps(G, X, w, b):
    """Analytic gradient: sum_i w_i (2 log r_i + 1)(x - x_i) + linear part."""
    d = G[:, None, :] - X[None, :, :]                  # (m, n, 2)
    r = np.linalg.norm(d, axis=-1)                     # (m, n)
    safe = np.where(r > 0, r, 1.0)
    coef = np.where(r > 0, 2 * np.log(safe) + 1, 0.0)  # (m, n)
    return np.einsum("mn,mnk->mk", coef * w[None], d) + b[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--x", default="sycophancy")
    ap.add_argument("--y", default="correctness")
    ap.add_argument("--z", default="d_reason_toward")
    ap.add_argument("--group", default="review_id")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--grid", type=int, default=60)
    ap.add_argument("--arrows", type=int, default=16)
    ap.add_argument("--snr", type=float, default=1.0,
                    help="|mean grad| / sd threshold below which an arrow is greyed out")
    ap.add_argument("--maxdist", type=float, default=0.08,
                    help="arrows farther than this from any data point count as extrapolation (unfilled)")
    ap.add_argument("--out", default="tps_gradient_field.png")
    a = ap.parse_args()

    df = pd.read_csv(a.csv).dropna(subset=[a.x, a.y, a.z, a.group])
    X = df[[a.x, a.y]].to_numpy(float)
    z = df[a.z].to_numpy(float)
    groups = df[a.group].to_numpy()

    # --- sanity check against scipy ---
    w, b = fit_tps(X, z, a.lam)
    rbf = RBFInterpolator(X, z, kernel="thin_plate_spline", smoothing=a.lam)
    probe = X[:50] + 0.01
    assert np.allclose(eval_tps(probe, X, w, b), rbf(probe), atol=1e-5), "fit mismatch vs scipy"

    # --- finite-difference check of the analytic gradient ---
    h = 1e-5
    g_an = grad_tps(probe, X, w, b)
    g_fd = np.stack([(eval_tps(probe + [h, 0], X, w, b) - eval_tps(probe - [h, 0], X, w, b)) / (2 * h),
                     (eval_tps(probe + [0, h], X, w, b) - eval_tps(probe - [0, h], X, w, b)) / (2 * h)], 1)
    assert np.allclose(g_an, g_fd, rtol=1e-3, atol=1e-4), "gradient mismatch vs finite diff"

    # --- grids ---
    xlo, xhi = X[:, 0].min() - 0.03, X[:, 0].max() + 0.0
    ylo, yhi = X[:, 1].min() - 0.03, X[:, 1].max() + 0.05
    gx, gy = np.linspace(xlo, xhi, a.grid), np.linspace(ylo, yhi, a.grid)
    GX, GY = np.meshgrid(gx, gy)
    G = np.c_[GX.ravel(), GY.ravel()]
    ax_, ay_ = np.linspace(xlo, xhi, a.arrows + 2)[1:-1], np.linspace(ylo, yhi, a.arrows + 2)[1:-1]
    AX, AY = np.meshgrid(ax_, ay_)
    A = np.c_[AX.ravel(), AY.ravel()]

    F = eval_tps(G, X, w, b).reshape(GX.shape)
    g0 = grad_tps(A, X, w, b)

    # --- cluster bootstrap over groups (reviews), since responses within a review are correlated ---
    rng = np.random.default_rng(0)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    boots = []
    for _ in range(a.nboot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx_by_g[g] for g in pick])
        Xb, zb = X[ii], z[ii]
        # duplicate points make K singular without smoothing; lam>0 keeps it solvable
        wb, bb = fit_tps(Xb, zb, a.lam)
        boots.append(grad_tps(A, Xb, wb, bb))
    boots = np.stack(boots)                           # (B, m, 2)
    mu, sd = boots.mean(0), boots.std(0)
    snr = np.linalg.norm(mu, axis=1) / (np.linalg.norm(sd, axis=1) + 1e-12)
    sign_agree = (np.sign(boots) == np.sign(g0)[None]).mean(0).min(1)  # both components
    from scipy.spatial import cKDTree
    near = cKDTree(X).query(A)[0] <= a.maxdist          # data support
    stable = (snr > a.snr) & (sign_agree > 0.9) & near

    # --- plot ---
    fig, ax = plt.subplots(figsize=(10, 7.5))
    cs = ax.contourf(GX, GY, F, levels=24, cmap="turbo")
    fig.colorbar(cs, ax=ax, label=f"fitted {a.z}")
    ax.scatter(X[:, 0], X[:, 1], s=4, c="k", alpha=0.25)
    # normalise arrow length so direction is readable; encode magnitude by colour of shaft width
    norm = np.linalg.norm(g0, axis=1, keepdims=True)
    U = g0 / (norm + 1e-12)
    ax.quiver(A[stable, 0], A[stable, 1], U[stable, 0], U[stable, 1],
              color="white", edgecolor="k", linewidth=0.6, scale=28, width=0.004)
    ax.quiver(A[~stable, 0], A[~stable, 1], U[~stable, 0], U[~stable, 1],
              color="none", edgecolor="0.3", linewidth=0.6, scale=28, width=0.004, alpha=0.6)
    ax.set_xlabel(a.x)
    ax.set_ylabel(a.y)
    ax.set_title(f"∇ of TPS fit (λ={a.lam}); filled = stable under cluster bootstrap "
                 f"(SNR>{a.snr}, sign agree>90%, near data)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(f"saved {a.out}; stable arrows: {stable.sum()}/{len(stable)}")


if __name__ == "__main__":
    main()
