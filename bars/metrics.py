"""Evaluation metrics, paired statistical tests, and feature dispersion metrics."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import stats as sp_stats


def evaluate_cil_sequence(
    tasks: list[list[int]],
    order: list[int],
    y_eval: np.ndarray,
    logits_fn_by_task: Callable[[int, np.ndarray, list[int]], np.ndarray],
) -> dict:
    """Evaluate macro A_T, old/new recall, task-average a_T, and forgetting F_T."""
    n_tasks = len(tasks)
    task_acc_matrix: dict[str, dict[str, float]] = {}
    class_recalls_by_task: list[dict[int, float]] = []
    macro_by_task: list[float] = []
    task_avg_by_task: list[float] = []
    forgetting_by_task: list[float | None] = []

    for ti in range(1, n_tasks + 1):
        seen = order[: 2 * ti]
        mask_seen = np.isin(y_eval, seen)
        y_seen = y_eval[mask_seen]
        logits = logits_fn_by_task(ti, mask_seen, seen)
        pred = np.asarray(seen, dtype=np.int64)[logits.argmax(axis=1)]

        row_t: dict[str, float] = {}
        for j in range(1, ti + 1):
            mj = np.isin(y_seen, tasks[j - 1])
            row_t[str(j)] = float(np.mean(pred[mj] == y_seen[mj]))
        task_acc_matrix[str(ti)] = row_t

        task_avg_by_task.append(float(np.mean(list(row_t.values()))))
        if ti == 1:
            forgetting_by_task.append(None)
        else:
            forgs = [
                max(task_acc_matrix[str(k)][str(j)] for k in range(j, ti)) - task_acc_matrix[str(ti)][str(j)]
                for j in range(1, ti)
            ]
            forgetting_by_task.append(float(np.mean(forgs)))

        rec = {int(c): float(np.mean(pred[y_seen == c] == c)) for c in seen}
        class_recalls_by_task.append(rec)
        macro_by_task.append(float(np.mean(list(rec.values()))))

    final_rec = class_recalls_by_task[-1]
    old_cls = order[:-2]
    new_cls = order[-2:]

    return {
        "macro": macro_by_task[-1],
        "old": float(np.mean([final_rec[c] for c in old_cls])) if old_cls else float("nan"),
        "new": float(np.mean([final_rec[c] for c in new_cls])),
        "a_T": task_avg_by_task[-1],
        "F_T": forgetting_by_task[-1] if forgetting_by_task[-1] is not None else float("nan"),
        "task_accuracy_matrix": task_acc_matrix,
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni multiple-testing correction."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def paired_contrast(va: np.ndarray | list[float], vb: np.ndarray | list[float]) -> dict:
    """Compute paired (va - vb) mean, 95% t-CI, Cohen's d_z, wins, and exact Wilcoxon p."""
    a = np.asarray(va, dtype=np.float64)
    b = np.asarray(vb, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd_d > 0.0:
        t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
        hw = t_crit * sd_d / math.sqrt(n)
        d_z = mean_d / sd_d
    else:
        hw = 0.0
        d_z = 0.0
    wins = int(np.sum(diff > 1e-12))
    if np.all(np.abs(diff) <= 1e-12):
        wilcox_p = 1.0
    else:
        wilcox_p = float(sp_stats.wilcoxon(diff, alternative="two-sided", method="exact").pvalue)
    return {
        "n": n,
        "mean_diff": mean_d,
        "ci_low": mean_d - hw,
        "ci_high": mean_d + hw,
        "d_z": d_z,
        "wins": wins,
        "wilcoxon_p": wilcox_p,
    }


def log_sigma_error(x_synth: np.ndarray, x_real: np.ndarray, eps: float = 1e-4) -> float:
    """Mean absolute error in log per-dimension standard deviation."""
    s_syn = np.asarray(x_synth, dtype=np.float64).std(axis=0, ddof=0)
    s_rel = np.asarray(x_real, dtype=np.float64).std(axis=0, ddof=0)
    return float(np.mean(np.abs(np.log(s_syn + eps) - np.log(s_rel + eps))))


def per_dim_wasserstein1(x_synth: np.ndarray, x_real: np.ndarray) -> float:
    """Mean per-dimension 1-Wasserstein distance across feature coordinates."""
    a = np.asarray(x_synth, dtype=np.float64)
    b = np.asarray(x_real, dtype=np.float64)
    return float(np.mean([sp_stats.wasserstein_distance(a[:, j], b[:, j]) for j in range(a.shape[1])]))


def cross_boundary_intrusion(
    x_samples: np.ndarray,
    target_class: int,
    centroids: dict[int, np.ndarray],
) -> float:
    """Fraction of samples strictly closer (Euclidean) to a non-target centroid than target."""
    arr = np.asarray(x_samples, dtype=np.float64)
    mu_t = np.asarray(centroids[int(target_class)], dtype=np.float64)
    d_t = np.linalg.norm(arr - mu_t, axis=1)
    others = [np.asarray(v, dtype=np.float64) for k, v in centroids.items() if int(k) != int(target_class)]
    if not others:
        return 0.0
    d_other = np.min(np.stack([np.linalg.norm(arr - m, axis=1) for m in others], axis=1), axis=1)
    return float(np.mean(d_other < d_t))
