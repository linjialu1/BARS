"""Unit tests on synthetic time-series data."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bars.backbones import CfC64Backbone, CNN1D64Backbone, extract_latent
from bars.bars import (
    build_replay_batches,
    fit_diag_gnb_snapshots,
    fit_fecam_stats,
    fit_fetril_ridge,
    fit_weighted_ridge,
    predict_ridge,
    score_diag_gnb,
    score_fecam,
    tukey_transform,
)
from bars.baselines import train_cl_baseline, train_joint_cnn
from bars.descriptors import (
    cwru_descriptors,
    extract_descriptors,
    fit_descriptor_norm,
    normalize_descriptors,
    uci_har_descriptors,
    uwave_descriptors,
    wisdm_descriptors,
)
from bars.metrics import (
    cross_boundary_intrusion,
    evaluate_cil_sequence,
    holm_adjust,
    log_sigma_error,
    paired_contrast,
    per_dim_wasserstein1,
)


def _make_synthetic_stream(n_per_class: int = 16, seq_len: int = 64, channels: int = 3, n_classes: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(n_classes):
        phase = rng.uniform(0, np.pi)
        t = np.linspace(0, 2 * np.pi, seq_len, dtype=np.float32)
        base = np.sin((c + 1) * t[:, None] + phase) * (0.5 + 0.3 * c)
        noise = rng.normal(0.0, 0.25 + 0.05 * c, size=(n_per_class, seq_len, channels)).astype(np.float32)
        xs.append(base[None, :, :] + noise)
        ys.append(np.full(n_per_class, c, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def test_descriptors_shapes_and_finiteness():
    rng = np.random.default_rng(0)
    d_uci = uci_har_descriptors(rng.normal(size=(8, 128, 9)).astype(np.float32))
    d_wis = wisdm_descriptors(rng.normal(size=(8, 128, 3)).astype(np.float32))
    d_uw = uwave_descriptors(rng.normal(size=(8, 315, 3)).astype(np.float32))
    d_cw = cwru_descriptors(rng.normal(size=(8, 1024, 1)).astype(np.float32), fs_hz=48000.0)
    for d in (d_uci, d_wis, d_uw, d_cw):
        assert d.shape == (8, 8)
        assert d.dtype == np.float32
        assert np.all(np.isfinite(d))
    assert np.allclose(extract_descriptors("wisdm", rng.normal(size=(4, 128, 3)).astype(np.float32)).shape, (4, 8))
    mu, sd = fit_descriptor_norm(d_uci)
    dn = normalize_descriptors(d_uci, mu, sd)
    assert np.all(dn >= -6.0) and np.all(dn <= 6.0)


def test_cwru_descriptor_sampling_rate_sensitivity():
    t = np.arange(1024, dtype=np.float32) / 48000.0
    x = np.sin(2 * np.pi * 3000.0 * t)[None, :, None]
    d48 = cwru_descriptors(x, fs_hz=48000.0)
    d12 = cwru_descriptors(x, fs_hz=12000.0)
    assert abs(float(d48[0, 5]) - 3.0) < 0.2
    assert abs(float(d48[0, 5]) - float(d12[0, 5])) > 1.5


def test_cnn_backbone():
    x = torch.randn(4, 128, 9)
    cnn = CNN1D64Backbone(9, hidden_dim=64, n_classes=6)
    f_cnn, l_cnn = cnn.representation_and_logits(x)
    assert f_cnn.shape == (4, 64) and l_cnn.shape == (4, 6)

    lat = extract_latent(cnn, x.numpy())
    assert lat.shape == (4, 64) and lat.dtype == np.float32


def test_cfc_backbone():
    pytest.importorskip("ncps")
    x = torch.randn(4, 128, 9)
    cfc = CfC64Backbone(9, hidden_dim=64, n_classes=6)
    f_cfc, l_cfc = cfc.representation_and_logits(x)
    assert f_cfc.shape == (4, 64) and l_cfc.shape == (4, 6)


def test_weighted_ridge_matches_optimality_condition():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(120, 16)).astype(np.float32)
    y = rng.integers(0, 4, size=120, dtype=np.int64)
    gamma = 3e-4
    w_mat = fit_weighted_ridge(x, y, n_classes=4, gamma=gamma, use_balance=True)
    assert w_mat.shape == (17, 4)

    n = len(x)
    cnt = np.bincount(y, minlength=4).astype(np.float64)
    w = n / (4.0 * cnt[y])
    w *= n / w.sum()
    zz = np.concatenate([x.astype(np.float64), np.ones((n, 1))], axis=1)
    y_oh = np.eye(4)[y]
    res = zz @ w_mat.astype(np.float64) - y_oh
    grad = (zz.T @ (w[:, None] * res)) / n
    reg = np.vstack([gamma * w_mat[:-1].astype(np.float64), np.zeros((1, 4))])
    assert np.max(np.abs(grad + reg)) < 1e-4

    logits = predict_ridge(x[:5], w_mat)
    assert logits.shape == (5, 4)


def test_replay_modes_and_frozen_comparators():
    rng = np.random.default_rng(12)
    x = np.abs(rng.normal(size=(90, 16))).astype(np.float32)
    y = np.repeat(np.arange(6, dtype=np.int64), 15)
    order = [0, 1, 2, 3, 4, 5]
    tasks = [[0, 1], [2, 3], [4, 5]]

    for mode in ("bars", "rigid", "perm", "diag_gauss", "oracle"):
        batches = build_replay_batches(x, y, tasks, order, seed=11, mode=mode)
        assert len(batches) == 3
        assert batches[-1]["x_all"].shape[1] == 16
        w = fit_weighted_ridge(batches[-1]["x_all"], batches[-1]["y_loc"], 6, gamma=3e-4, use_balance=(mode != "rigid"))
        assert np.all(np.isfinite(w))

    w_fe = fit_fetril_ridge(x, y, 6, lam=0.1)
    assert w_fe.shape == (17, 6)

    for beta in (0.5, 1.0):
        stats = {c: fit_fecam_stats(x[y == c], beta=beta, gamma=1.0, norm_cov=True) for c in order}
        scores = score_fecam(x[:10], order, stats, beta=beta, norm_cov=True)
        assert scores.shape == (10, 6) and np.all(np.isfinite(scores))
    assert np.allclose(tukey_transform(np.array([-2.0, 4.0]), 0.5), np.array([-np.sqrt(2.0), 2.0]))

    mu_g, snaps_g = fit_diag_gnb_snapshots(x, y, tasks, order, kappa=5.0)
    g_scores = score_diag_gnb(x[:10], order, mu_g, snaps_g[3])
    assert g_scores.shape == (10, 6) and np.all(np.isfinite(g_scores))


@pytest.mark.parametrize("method", ["EWC", "ER", "PASS", "DT2W", "CMD-PCL"])
def test_nonfrozen_baselines_smoke(method: str):
    x_tr, y_tr = _make_synthetic_stream(n_per_class=8, seq_len=32, channels=3, n_classes=6, seed=1)
    x_va, y_va = _make_synthetic_stream(n_per_class=4, seq_len=32, channels=3, n_classes=6, seed=2)
    order = [0, 1, 2, 3, 4, 5]
    tasks = [[0, 1], [2, 3], [4, 5]]
    ck = train_cl_baseline(
        method, x_tr, y_tr, x_va, y_va, tasks, order, n_classes=6,
        seed=11, epochs=1, batch_size=8, use_val_select=True, sdtw_max_steps=8, device="cpu",
    )
    assert len(ck["task_states"]) == 3
    assert ck["train_persistent_kib"] >= ck["infer_persistent_kib"] > 0.0
    if method != "ER":
        assert ck["raw_replay_kib"] == 0.0
    else:
        assert ck["raw_replay_kib"] > 0.0


def test_joint_cnn_smoke():
    x_tr, y_tr = _make_synthetic_stream(n_per_class=8, seq_len=32, channels=3, n_classes=4, seed=3)
    x_va, y_va = _make_synthetic_stream(n_per_class=4, seq_len=32, channels=3, n_classes=4, seed=4)
    ck = train_joint_cnn(x_tr, y_tr, x_va, y_va, n_classes=4, seed=11, epochs=2, batch_size=8, device="cpu")
    assert "state_dict" in ck and ck["runtime_sec"] >= 0.0


def test_metrics_and_dispersion():
    tasks = [[0, 1], [2, 3]]
    order = [0, 1, 2, 3]
    y_ev = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)

    def logits_fn(ti, mask, seen):
        ys = y_ev[mask]
        lg = np.zeros((len(ys), len(seen)), dtype=np.float32)
        for i, yv in enumerate(ys):
            lg[i, seen.index(int(yv))] = 5.0
        return lg

    res = evaluate_cil_sequence(tasks, order, y_ev, logits_fn)
    assert abs(res["macro"] - 1.0) < 1e-12
    assert abs(res["F_T"]) < 1e-12

    pc = paired_contrast([85, 86, 87, 84, 88, 86, 85, 89], [80, 81, 82, 80, 83, 81, 80, 84])
    assert pc["wins"] == 8 and pc["mean_diff"] > 0 and pc["wilcoxon_p"] < 0.01
    adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.2})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == pytest.approx(0.2)

    rng = np.random.default_rng(5)
    real = rng.normal(0.0, 1.0, size=(200, 8))
    syn_good = rng.normal(0.0, 1.0, size=(200, 8))
    syn_bad = rng.normal(0.0, 3.0, size=(200, 8))
    assert log_sigma_error(syn_good, real) < log_sigma_error(syn_bad, real)
    assert per_dim_wasserstein1(syn_good, real) < per_dim_wasserstein1(syn_bad, real)
    centroids = {0: np.zeros(8), 1: np.full(8, 5.0)}
    assert cross_boundary_intrusion(real, 0, centroids) < 0.01
