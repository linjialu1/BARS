"""BARS replay, weighted Ridge classifier, and frozen-space baselines."""
from __future__ import annotations

import math

import numpy as np

DEFAULT_KAPPA = 5.0
DEFAULT_CLIP = (0.33, 3.0)
DEFAULT_EPS_V = 1e-3
DEFAULT_GAMMA = 3e-4
FETRIL_RIDGE_LAMBDA = 0.1


def nearest_source_class(
    mu_old: np.ndarray,
    new_classes: list[int],
    cur_centroids: dict[int, np.ndarray],
) -> int:
    """Return the current-task class maximizing cosine similarity to mu_old."""
    return int(
        max(
            new_classes,
            key=lambda k: float(
                np.dot(mu_old, cur_centroids[int(k)])
                / (np.linalg.norm(mu_old) * np.linalg.norm(cur_centroids[int(k)]) + 1e-8)
            ),
        )
    )


def build_replay_batches(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    tasks: list[list[int]],
    order: list[int],
    seed: int = 11,
    mode: str = "bars",
    kappa: float = DEFAULT_KAPPA,
    clip_bounds: tuple[float, float] | None = DEFAULT_CLIP,
    eps_v: float = DEFAULT_EPS_V,
) -> list[dict]:
    """Synthesize per-task replay feature matrices using only O(D) per-class statistics.

    Supported modes:
      - ``bars``: fixed-strength shrunk variance + bounded anisotropic residual scaling.
      - ``rigid``: first-order centroid translation (no variance scaling).
      - ``perm``: BARS with per-dimension random coordinate permutation of residuals.
      - ``diag_gauss``: independent diagonal Gaussian sampling with shrunk variance.
      - ``oracle``: all real seen-class training features (reference upper bound).
    """
    c_map: dict[int, np.ndarray] = {}
    v_map: dict[int, np.ndarray] = {}
    n_map: dict[int, int] = {}
    task_batches: list[dict] = []
    dim = x_tr.shape[1]

    for ti, new_cls in enumerate(tasks, 1):
        seen = order[: 2 * ti]
        old_cls = seen[:-2]
        loc_map = {int(c): i for i, c in enumerate(seen)}

        if mode == "oracle":
            m_seen = np.isin(y_tr, seen)
            x_all = x_tr[m_seen].astype(np.float32)
            y_all_loc = np.asarray([loc_map[int(v)] for v in y_tr[m_seen]], dtype=np.int64)
            task_batches.append({"ti": ti, "seen": seen, "x_all": x_all, "y_loc": y_all_loc})
            continue

        m_cur = np.isin(y_tr, new_cls)
        x_cur, y_cur = x_tr[m_cur], y_tr[m_cur]

        cur_c: dict[int, np.ndarray] = {}
        cur_v: dict[int, np.ndarray] = {}
        cur_n: dict[int, int] = {}
        for c in new_cls:
            ci = int(c)
            mc = y_cur == ci
            cur_c[ci] = x_cur[mc].mean(axis=0).astype(np.float32)
            cur_v[ci] = x_cur[mc].var(axis=0, ddof=0).astype(np.float32)
            cur_n[ci] = int(np.sum(mc))

        all_v = {**v_map, **cur_v}
        pool_var = np.mean([all_v[int(c)].astype(np.float64) for c in seen], axis=0)
        rng_dg = np.random.default_rng(seed * 100 + ti)

        parts = [x_cur]
        labs = [y_cur]
        for c in old_cls:
            ci = int(c)
            sc = nearest_source_class(c_map[ci], new_cls, cur_c)
            src_x = x_cur[y_cur == sc]
            res = src_x - cur_c[sc]

            if mode == "rigid":
                pz = res + c_map[ci]
            elif mode == "diag_gauss":
                ao = float(n_map[ci]) / (float(n_map[ci]) + kappa) if kappa > 0.0 else 1.0
                std_o = np.sqrt(np.maximum(ao * v_map[ci].astype(np.float64) + (1.0 - ao) * pool_var, 1e-8))
                pz = rng_dg.normal(
                    loc=c_map[ci].astype(np.float64),
                    scale=std_o,
                    size=(cur_n[sc], dim),
                ).astype(np.float32)
            elif mode in ("bars", "perm"):
                ao = float(n_map[ci]) / (float(n_map[ci]) + kappa) if kappa > 0.0 else 1.0
                asrc = float(cur_n[sc]) / (float(cur_n[sc]) + kappa) if kappa > 0.0 else 1.0
                var_o = ao * v_map[ci].astype(np.float64) + (1.0 - ao) * pool_var
                var_s = asrc * cur_v[sc].astype(np.float64) + (1.0 - asrc) * pool_var
                std_o = np.sqrt(np.maximum(var_o, 1e-8))
                std_s = np.sqrt(np.maximum(var_s, 1e-8))
                raw_ratio = std_o / (std_s + eps_v)
                if clip_bounds is not None:
                    ratio = np.clip(raw_ratio, clip_bounds[0], clip_bounds[1]).astype(np.float32)
                else:
                    ratio = raw_ratio.astype(np.float32)

                if mode == "perm":
                    rng_p = np.random.default_rng(seed * 10000 + ti * 100 + ci)
                    res_p = res.copy()
                    n_src = len(res_p)
                    for d_idx in range(res_p.shape[1]):
                        res_p[:, d_idx] = res_p[rng_p.permutation(n_src), d_idx]
                    pz = res_p * ratio + c_map[ci]
                else:
                    pz = res * ratio + c_map[ci]
            else:
                raise ValueError(f"Unsupported replay mode: {mode!r}")

            parts.append(pz.astype(np.float32))
            labs.append(np.full(len(pz), ci, dtype=np.int64))

        x_all = np.concatenate(parts, axis=0)
        y_all_loc = np.asarray([loc_map[int(v)] for v in np.concatenate(labs, axis=0)], dtype=np.int64)
        task_batches.append({"ti": ti, "seen": seen, "x_all": x_all, "y_loc": y_all_loc})

        c_map.update(cur_c)
        v_map.update(cur_v)
        n_map.update(cur_n)

    return task_batches


def fit_weighted_ridge(
    x: np.ndarray,
    y_loc: np.ndarray,
    n_classes: int,
    gamma: float = DEFAULT_GAMMA,
    use_balance: bool = True,
) -> np.ndarray:
    """Solve sample-normalized (optionally inverse-frequency weighted) closed-form Ridge.

    Minimizes (1/|J|) sum w_y ||W z + b - e_y||_2^2 + gamma ||W||_F^2
    with unpenalized bias b and unit-mean class weights w_y.
    """
    n, d = x.shape
    zz = np.concatenate([x.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
    y_oh = np.eye(n_classes, dtype=np.float64)[y_loc]
    if use_balance:
        cnt = np.bincount(y_loc, minlength=n_classes).astype(np.float64)
        w = float(n) / (float(n_classes) * np.maximum(cnt[y_loc], 1.0))
        w = w * (float(n) / (float(w.sum()) + 1e-12))
    else:
        w = np.ones(n, dtype=np.float64)
    zw = zz * (w[:, None] / float(n))
    gram = zw.T @ zz
    rhs = zw.T @ y_oh
    reg = np.eye(d + 1, dtype=np.float64) * float(gamma)
    reg[-1, -1] = 0.0
    w_mat = np.linalg.solve(gram + reg, rhs)
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("Non-finite weights encountered in fit_weighted_ridge.")
    return w_mat.astype(np.float32)


def fit_fetril_ridge(
    x: np.ndarray,
    y_loc: np.ndarray,
    n_classes: int,
    lam: float = FETRIL_RIDGE_LAMBDA,
) -> np.ndarray:
    """Unnormalized Ridge classifier (unpenalized bias) used by FeTrIL."""
    zz = np.concatenate([x.astype(np.float64), np.ones((len(x), 1), dtype=np.float64)], axis=1)
    targets = np.eye(n_classes, dtype=np.float64)[y_loc]
    reg = np.eye(zz.shape[1], dtype=np.float64) * float(lam)
    reg[-1, -1] = 0.0
    return np.linalg.solve(zz.T @ zz + reg, zz.T @ targets).astype(np.float32)


def predict_ridge(x: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
    """Compute linear logits [N, K] for augmented weight matrix [D+1, K]."""
    zz = np.concatenate([x.astype(np.float32), np.ones((len(x), 1), dtype=np.float32)], axis=1)
    return zz @ w_mat


def tukey_transform(x: np.ndarray, beta: float) -> np.ndarray:
    """Tukey power transform sign(x) * |x|^beta (identity when beta == 1)."""
    arr = np.asarray(x, dtype=np.float64)
    if abs(beta - 1.0) > 1e-12:
        return np.sign(arr) * (np.abs(arr) ** beta)
    return arr.copy()


def fit_fecam_stats(
    x_cls_raw: np.ndarray,
    beta: float,
    gamma: float = 1.0,
    norm_cov: bool = True,
) -> dict:
    """Estimate class mean and regularized covariance/precision for FeCAM."""
    x_t = tukey_transform(x_cls_raw, beta)
    n, d = x_t.shape
    mu = x_t.mean(axis=0)
    if n > 1:
        cov = np.cov(x_t, rowvar=False, ddof=1)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
    else:
        cov = np.zeros((d, d), dtype=np.float64)

    diag = np.diag(cov)
    v1 = max(float(np.mean(diag)), 1e-6)
    v2 = float(np.sum(cov) - np.sum(diag)) / (d * (d - 1)) if d > 1 else 0.0
    cov_s = cov + gamma * v1 * np.eye(d, dtype=np.float64)
    if d > 1:
        cov_s = cov_s + gamma * v2 * (np.ones((d, d), dtype=np.float64) - np.eye(d, dtype=np.float64))

    if norm_cov:
        std = np.sqrt(np.maximum(np.diag(cov_s), 1e-12))
        cov_corr = cov_s / np.outer(std, std)
        cov_corr = 0.5 * (cov_corr + cov_corr.T)
        np.fill_diagonal(cov_corr, 1.0)
        prec = np.linalg.pinv(cov_corr)
        mu_norm = mu / max(float(np.linalg.norm(mu)), 1e-12)
        return {"mu": mu_norm.astype(np.float32), "prec": prec.astype(np.float32), "logdet": 0.0, "norm_cov": True}

    cov_sym = 0.5 * (cov_s + cov_s.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eig_floor = np.maximum(eigvals, 1e-6)
    prec = (eigvecs * (1.0 / eig_floor)) @ eigvecs.T
    logdet = float(np.sum(np.log(eig_floor)))
    if not math.isfinite(logdet):
        raise ValueError(f"Non-finite logdet: {logdet}")
    return {"mu": mu.astype(np.float32), "prec": prec.astype(np.float32), "logdet": logdet, "norm_cov": False}


def score_fecam(
    x_eval_raw: np.ndarray,
    seen: list[int],
    stats_by_cls: dict[int, dict],
    beta: float,
    norm_cov: bool = True,
) -> np.ndarray:
    """Compute FeCAM Mahalanobis scores [N, |seen|] (higher is closer)."""
    x_t = tukey_transform(x_eval_raw, beta)
    if norm_cov:
        x_t = x_t / np.maximum(np.linalg.norm(x_t, axis=1, keepdims=True), 1e-12)
    logits = np.empty((len(x_t), len(seen)), dtype=np.float64)
    for j, c in enumerate(seen):
        st = stats_by_cls[int(c)]
        mu = st["mu"].astype(np.float64)
        prec = st["prec"].astype(np.float64)
        diff = x_t - mu
        quad = np.einsum("ij,jk,ik->i", diff, prec, diff)
        logits[:, j] = -quad if norm_cov else -0.5 * (quad + float(st["logdet"]))
    return logits


def score_diag_gnb(
    x_eval: np.ndarray,
    seen: list[int],
    mu_map: dict[int, np.ndarray],
    var_map: dict[int, np.ndarray],
) -> np.ndarray:
    """Diagonal Gaussian Naive Bayes log-likelihood with log-variance penalty."""
    x64 = np.asarray(x_eval, dtype=np.float64)
    logits = np.empty((len(x64), len(seen)), dtype=np.float64)
    for j, c in enumerate(seen):
        ci = int(c)
        mu = mu_map[ci].astype(np.float64)
        var = np.maximum(var_map[ci].astype(np.float64), 1e-6)
        diff = x64 - mu
        logits[:, j] = -0.5 * np.sum((diff * diff) / var + np.log(var), axis=1)
    return logits


def fit_diag_gnb_snapshots(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    tasks: list[list[int]],
    order: list[int],
    kappa: float = DEFAULT_KAPPA,
) -> tuple[dict[int, np.ndarray], dict[int, dict[int, np.ndarray]]]:
    """Compute per-class means and shrunk diagonal variance snapshots per task."""
    mu_map: dict[int, np.ndarray] = {}
    v_map: dict[int, np.ndarray] = {}
    n_map: dict[int, int] = {}
    snaps: dict[int, dict[int, np.ndarray]] = {}
    for ti, new_cls in enumerate(tasks, 1):
        seen = order[: 2 * ti]
        for c in new_cls:
            ci = int(c)
            mc = y_tr == ci
            mu_map[ci] = x_tr[mc].mean(axis=0).astype(np.float32)
            v_map[ci] = x_tr[mc].var(axis=0, ddof=0).astype(np.float32)
            n_map[ci] = int(np.sum(mc))
        pool_v = np.mean([v_map[int(c)].astype(np.float64) for c in seen], axis=0)
        snaps[ti] = {
            int(c): (float(n_map[int(c)]) / (float(n_map[int(c)]) + kappa)) * v_map[int(c)].astype(np.float64)
            + (1.0 - float(n_map[int(c)]) / (float(n_map[int(c)]) + kappa)) * pool_v
            for c in seen
        }
    return mu_map, snaps
