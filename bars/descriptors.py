"""Analytical 8-D physical statistical descriptors for all four benchmarks.

All descriptors are computed directly from unstandardized raw windows [N, L, C],
then standardized using Task-1 training statistics and clipped to [-6, 6].
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8
CWRU_FS_HZ = 48000.0


def _assert_finite(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Non-finite values in {name}: {n_bad} / {arr.size}")
    return arr


def uci_har_descriptors(raw_x: np.ndarray) -> np.ndarray:
    """8-D inertial descriptors for 9-channel 50 Hz UCI-HAR windows [N, 128, 9]."""
    x = _assert_finite(np.asarray(raw_x, dtype=np.float32), "uci_har raw_x")
    acc = x[:, :, :3]
    gyro = x[:, :, 3:6]
    total_acc = x[:, :, 6:9]

    dyn_norm = np.sqrt(np.sum(acc ** 2, axis=2) + EPS)
    acc_rms = np.sqrt(np.mean(dyn_norm ** 2, axis=1) + EPS)
    gyro_rms = np.sqrt(np.mean(np.sum(gyro ** 2, axis=2), axis=1) + EPS)
    axis_energy = np.mean(acc ** 2, axis=1)
    axis_share = axis_energy / (axis_energy.sum(axis=1, keepdims=True) + EPS)

    centered = dyn_norm - dyn_norm.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    freq = np.fft.rfftfreq(x.shape[1], d=1.0 / 50.0)
    spectral_centroid = (spectrum * freq[None, :]).sum(axis=1) / (spectrum.sum(axis=1) + EPS)

    ac = np.fft.irfft(spectrum, n=x.shape[1], axis=1)
    ac = ac / (ac[:, :1] + EPS)
    periodicity = np.max(ac[:, 2:51], axis=1)

    gravity = total_acc - acc
    gravity_change = np.mean(np.abs(np.diff(gravity, axis=1)), axis=(1, 2))
    impulsiveness = np.max(dyn_norm, axis=1) / (acc_rms + EPS)

    out = np.stack(
        [
            np.log(acc_rms + EPS),
            np.log(gyro_rms + EPS),
            axis_share[:, 0],
            axis_share[:, 1],
            axis_share[:, 2],
            spectral_centroid,
            periodicity,
            np.log(gravity_change + EPS) + np.log(impulsiveness + EPS),
        ],
        axis=1,
    ).astype(np.float32)
    return _assert_finite(out, "uci_har descriptors")


def wisdm_descriptors(raw_x: np.ndarray) -> np.ndarray:
    """8-D accelerometer descriptors for 3-channel 20 Hz WISDM-6 windows [N, 128, 3]."""
    x = _assert_finite(np.asarray(raw_x, dtype=np.float32), "wisdm raw_x")
    magnitude = np.sqrt(np.sum(x * x, axis=2) + EPS)
    rms = np.sqrt(np.mean(magnitude * magnitude, axis=1) + EPS)
    axis_energy = np.mean(x * x, axis=1)
    axis_share = axis_energy / (axis_energy.sum(axis=1, keepdims=True) + EPS)

    centered = magnitude - magnitude.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    freq = np.fft.rfftfreq(x.shape[1], d=1.0 / 20.0)
    spectral_centroid = (spectrum * freq[None, :]).sum(axis=1) / (spectrum.sum(axis=1) + EPS)

    ac = np.fft.irfft(spectrum, n=x.shape[1], axis=1)
    ac = ac / (ac[:, :1] + EPS)
    periodicity = np.max(ac[:, 2:51], axis=1)

    jerk = np.mean(np.abs(np.diff(magnitude, axis=1)), axis=1)
    impulsiveness = np.max(magnitude, axis=1) / (rms + EPS)

    out = np.stack(
        [
            np.log(rms + EPS),
            axis_share[:, 0],
            axis_share[:, 1],
            axis_share[:, 2],
            spectral_centroid,
            periodicity,
            np.log(jerk + EPS),
            impulsiveness,
        ],
        axis=1,
    ).astype(np.float32)
    return _assert_finite(out, "wisdm descriptors")


def _generic_1ch(s: np.ndarray) -> np.ndarray:
    x = _assert_finite(np.asarray(s, dtype=np.float64), "generic_1ch input")
    n, t_len = x.shape
    m = x.mean(axis=1)
    c = x - m[:, None]
    var = (c ** 2).mean(axis=1)
    rms = np.sqrt((x ** 2).mean(axis=1))
    abmax = np.abs(x).max(axis=1)
    m4 = (c ** 4).mean(axis=1)
    diff_rms = np.sqrt((np.diff(x, axis=1) ** 2).mean(axis=1)) if t_len > 1 else np.zeros(n)
    psd = np.abs(np.fft.rfft(c, axis=1)) ** 2
    f = np.fft.rfftfreq(t_len, d=1.0)
    centroid = (f[None, :] * psd).sum(axis=1) / (psd.sum(axis=1) + EPS)
    out = np.stack(
        [m, np.sqrt(var), rms, abmax, abmax / (rms + EPS), m4 / (var ** 2 + EPS), diff_rms, centroid],
        axis=1,
    )
    return _assert_finite(out, "generic_1ch output")


def uwave_descriptors(raw_x: np.ndarray) -> np.ndarray:
    """8-D generic channel-averaged descriptors for UWave trajectories [N, 315, 3]."""
    x = _assert_finite(np.asarray(raw_x, dtype=np.float64), "uwave raw_x")
    if x.ndim != 3:
        raise ValueError(f"Expected 3-D array [N, L, C], got shape {x.shape}")
    per_ch = np.stack([_generic_1ch(x[:, :, c]) for c in range(x.shape[2])], axis=1)
    out = per_ch.mean(axis=1).astype(np.float32)
    return _assert_finite(out, "uwave descriptors")


def cwru_descriptors(raw_x: np.ndarray, fs_hz: float = CWRU_FS_HZ) -> np.ndarray:
    """8-D single-channel mechanical vibration descriptors at 48 kHz [N, 1024, 1]."""
    x = _assert_finite(np.asarray(raw_x[:, :, 0], dtype=np.float64), "cwru raw_x")
    _, length = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=1) + EPS)
    std = np.sqrt(np.mean(xc * xc, axis=1) + EPS)
    abs_x = np.abs(x)
    peak = np.max(abs_x, axis=1)
    mean_abs = np.mean(abs_x, axis=1)

    d1_log_rms = np.log(rms + EPS)
    kurt = np.mean(xc ** 4, axis=1) / (std ** 4 + EPS)
    d2_log_kurt = np.log(kurt + EPS)
    d3_skew = np.mean(xc ** 3, axis=1) / (std ** 3 + EPS)
    d4_crest = peak / (rms + EPS)
    d5_log_impulse = np.log(peak / (mean_abs + EPS) + EPS)

    fft_vals = np.fft.rfft(xc, axis=1)
    psd = fft_vals.real ** 2 + fft_vals.imag ** 2
    freqs_khz = np.fft.rfftfreq(length, d=1.0 / fs_hz) / 1000.0
    d6_spec_centroid = (psd @ freqs_khz) / (np.sum(psd, axis=1) + EPS)

    acf = np.fft.irfft(psd, n=length, axis=1)
    acf_norm = acf / (acf[:, 0:1] + EPS)
    d7_periodicity = np.max(acf_norm[:, 2:129], axis=1)

    d8_log_jerk = np.log(np.mean(np.abs(np.diff(x, axis=1)), axis=1) + EPS)

    out = np.stack(
        [
            d1_log_rms,
            d2_log_kurt,
            d3_skew,
            d4_crest,
            d5_log_impulse,
            d6_spec_centroid,
            d7_periodicity,
            d8_log_jerk,
        ],
        axis=1,
    ).astype(np.float32)
    return _assert_finite(out, "cwru descriptors")


def extract_descriptors(dataset: str, raw_x: np.ndarray) -> np.ndarray:
    """Dispatch analytical 8-D descriptor extraction by dataset key."""
    key = dataset.lower()
    if key == "uci_har":
        return uci_har_descriptors(raw_x)
    if key in ("wisdm", "wisdm_local_6class", "wisdm-6"):
        return wisdm_descriptors(raw_x)
    if key == "uwave":
        return uwave_descriptors(raw_x)
    if key == "cwru":
        return cwru_descriptors(raw_x, fs_hz=CWRU_FS_HZ)
    raise ValueError(f"Unsupported dataset: {dataset!r}")


def fit_descriptor_norm(d_t1: np.ndarray, eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Fit Task-1 descriptor mean and std (+ eps stabilizer)."""
    arr = _assert_finite(np.asarray(d_t1, dtype=np.float64), "fit_descriptor_norm input")
    return arr.mean(axis=0), arr.std(axis=0, ddof=0) + eps


def normalize_descriptors(
    d: np.ndarray,
    mu_d: np.ndarray,
    std_d: np.ndarray,
    extra_eps: float = 1e-6,
    clip_val: float = 6.0,
) -> np.ndarray:
    """Standardize and clip physical descriptors to [-clip_val, clip_val]."""
    arr = _assert_finite(np.asarray(d, dtype=np.float64), "normalize_descriptors input")
    out = np.clip((arr - np.asarray(mu_d, dtype=np.float64)) / (np.asarray(std_d, dtype=np.float64) + extra_eps), -clip_val, clip_val)
    return _assert_finite(out.astype(np.float32), "normalize_descriptors output")
