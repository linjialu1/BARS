"""Dataset loaders and Task-1 z-score normalization for all four benchmarks."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy import io as sio

DEFAULT_SPLITS_DIR = Path(__file__).resolve().parents[1] / "configs" / "splits"
DEFAULT_CWRU_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "cwru_48k_manifest.json"

UCI_CHANNELS = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def fit_input_norm(raw_x_t1: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel Task-1 input mean and std (+ eps)."""
    arr = np.asarray(raw_x_t1, dtype=np.float64)
    mu = arr.mean(axis=(0, 1), keepdims=True)
    sd = arr.std(axis=(0, 1), keepdims=True) + eps
    return mu, sd


def apply_input_norm(raw_x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Apply Task-1 per-channel z-score normalization."""
    return ((np.asarray(raw_x, dtype=np.float64) - mu) / sd).astype(np.float32)


def _load_split_json(name: str, splits_dir: Path | None) -> dict:
    sdir = DEFAULT_SPLITS_DIR if splits_dir is None else Path(splits_dir)
    path = sdir / f"{name}_split.json"
    if not path.exists():
        raise FileNotFoundError(f"Split JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_uci_split(extracted: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    folder = extracted / split / "Inertial Signals"
    x = np.stack(
        [np.loadtxt(folder / f"{name}_{split}.txt", dtype=np.float32) for name in UCI_CHANNELS],
        axis=-1,
    )
    y = np.loadtxt(extracted / split / f"y_{split}.txt", dtype=np.int64) - 1
    return x, y


def load_uci_har(
    data_dir: Path | str,
    splits_dir: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load subject-disjoint UCI-HAR (5564 train / 1788 val / 2947 test)."""
    extracted = Path(data_dir) / "UCI HAR Dataset"
    x_tr_full, y_tr_full = _parse_uci_split(extracted, "train")
    x_te, y_te = _parse_uci_split(extracted, "test")
    sp = _load_split_json("uci_har", Path(splits_dir) if splits_dir else None)
    tr_idx = np.asarray(sp["train"], dtype=np.int64)
    va_idx = np.asarray(sp["validation"], dtype=np.int64)
    return x_tr_full[tr_idx], y_tr_full[tr_idx], x_tr_full[va_idx], y_tr_full[va_idx], x_te, y_te


def _parse_wisdm_zip(archive_path: Path, is_test: bool) -> tuple[np.ndarray, np.ndarray]:
    class_index = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}
    xs, ys = [], []
    with zipfile.ZipFile(archive_path) as outer:
        nested_name = next(n for n in outer.namelist() if n.lower().endswith("wisdm-dataset.zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_name))) as nested:
            members = sorted(
                n
                for n in nested.namelist()
                if "/raw/phone/accel/data_" in n and n.endswith("_accel_phone.txt")
            )
            subjects = sorted(int(Path(n).name.split("_")[1]) for n in members)
            test_subjects = set(subjects[::5])
            for member in members:
                subject = int(Path(member).name.split("_")[1])
                if (subject in test_subjects) != is_test:
                    continue
                segments, current_code, current = [], None, []
                with nested.open(member) as raw_file:
                    for raw_line in raw_file:
                        fields = raw_line.decode("utf-8", errors="ignore").strip().rstrip(";").split(",")
                        if len(fields) < 6:
                            continue
                        code = fields[1].strip()
                        if code != current_code:
                            if current_code in class_index and current:
                                segments.append((class_index[current_code], current))
                            current_code, current = code, []
                        if code in class_index:
                            try:
                                current.append([float(fields[3]), float(fields[4]), float(fields[5])])
                            except ValueError:
                                pass
                if current_code in class_index and current:
                    segments.append((class_index[current_code], current))
                for cls, segment in segments:
                    arr = np.asarray(segment, dtype=np.float32)
                    for start in range(0, len(arr) - 128 + 1, 64):
                        xs.append(arr[start : start + 128])
                        ys.append(cls)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def load_wisdm6(
    data_dir: Path | str,
    splits_dir: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load subject-disjoint WISDM-6 (15014 train / 3547 val / 5696 test)."""
    archive_path = Path(data_dir) / "wisdm.zip"
    if not archive_path.exists():
        raise FileNotFoundError(f"Expected WISDM archive at {archive_path}")
    x_tr_full, y_tr_full = _parse_wisdm_zip(archive_path, is_test=False)
    order = np.random.default_rng(2026).permutation(len(y_tr_full))
    x_tr_full, y_tr_full = x_tr_full[order], y_tr_full[order]
    x_te, y_te = _parse_wisdm_zip(archive_path, is_test=True)

    sp = _load_split_json("wisdm", Path(splits_dir) if splits_dir else None)
    tr_idx = np.asarray(sp["train"], dtype=np.int64)
    va_idx = np.asarray(sp["validation"], dtype=np.int64)
    return x_tr_full[tr_idx], y_tr_full[tr_idx], x_tr_full[va_idx], y_tr_full[va_idx], x_te, y_te


def _parse_uwave_ts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("@", "#")):
            continue
        fields = line.split(":")
        if len(fields) != 4:
            raise ValueError(f"Unexpected UWave .ts row with {len(fields)} fields in {path}")
        channels = [[float(v) for v in part.strip().rstrip(",").split(",") if v] for part in fields[:3]]
        lengths = {len(ch) for ch in channels}
        if lengths != {315}:
            raise ValueError(f"Unexpected UWave sequence lengths: {lengths}")
        xs.append(np.asarray(channels, dtype=np.float32).T)
        ys.append(int(float(fields[3])) - 1)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def load_uwave(
    data_dir: Path | str,
    splits_dir: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load UWaveGestureLibrary UEA/TSML archive (96 train / 24 val / 320 test)."""
    base = Path(data_dir)
    x_tr_full, y_tr_full = _parse_uwave_ts(base / "UWaveGestureLibrary_TRAIN.ts")
    x_te, y_te = _parse_uwave_ts(base / "UWaveGestureLibrary_TEST.ts")
    sp = _load_split_json("uwave", Path(splits_dir) if splits_dir else None)
    tr_idx = np.asarray(sp["train"], dtype=np.int64)
    va_idx = np.asarray(sp["validation"], dtype=np.int64)
    return x_tr_full[tr_idx], y_tr_full[tr_idx], x_tr_full[va_idx], y_tr_full[va_idx], x_te, y_te


def load_cwru(
    data_dir: Path | str,
    manifest_path: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 10-class 48 kHz CWRU bearing fault data (1400 train / 300 val / 600 test)."""
    mpath = DEFAULT_CWRU_MANIFEST if manifest_path is None else Path(manifest_path)
    man = json.loads(mpath.read_text(encoding="utf-8"))
    win = int(man["window"])
    n_tr = int(man["n_train_per_class"])
    n_va = int(man["n_val_per_class"])
    n_te = int(man["n_test_per_class"])
    total = n_tr + n_va + n_te

    base = Path(data_dir)
    if (base / "cwru_raw").exists():
        raw_dir = base / "cwru_raw"
    elif (base / "cwru").exists():
        raw_dir = base / "cwru"
    else:
        raw_dir = base

    x_tr, y_tr, x_va, y_va, x_te, y_te = [], [], [], [], [], []
    for rec in sorted(man["records"], key=lambda r: int(r["label"])):
        lbl = int(rec["label"])
        fn = rec["filename"]
        mat_path = raw_dir / fn
        if not mat_path.exists():
            raise FileNotFoundError(
                f"Missing CWRU recording {mat_path}. Download from {rec['url']}."
            )
        mat = sio.loadmat(mat_path)
        de_keys = [k for k in mat if k.endswith("_DE_time")]
        if len(de_keys) != 1:
            raise ValueError(f"Expected 1 *_DE_time key in {fn}, got {de_keys}")
        sig = np.asarray(mat[de_keys[0]], dtype=np.float32).ravel()
        wins = sig[: total * win].reshape(total, win, 1)
        x_tr.append(wins[:n_tr])
        y_tr.append(np.full(n_tr, lbl, dtype=np.int64))
        x_va.append(wins[n_tr : n_tr + n_va])
        y_va.append(np.full(n_va, lbl, dtype=np.int64))
        x_te.append(wins[n_tr + n_va : total])
        y_te.append(np.full(n_te, lbl, dtype=np.int64))

    return (
        np.concatenate(x_tr, axis=0),
        np.concatenate(y_tr, axis=0),
        np.concatenate(x_va, axis=0),
        np.concatenate(y_va, axis=0),
        np.concatenate(x_te, axis=0),
        np.concatenate(y_te, axis=0),
    )


def load_dataset(
    dataset: str,
    data_dir: Path | str,
    splits_dir: Path | str | None = None,
    cwru_manifest: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (x_tr, y_tr, x_va, y_va, x_te, y_te) for any of the four benchmarks."""
    key = dataset.lower()
    if key == "uci_har":
        return load_uci_har(data_dir, splits_dir=splits_dir)
    if key in ("wisdm", "wisdm_local_6class", "wisdm-6"):
        return load_wisdm6(data_dir, splits_dir=splits_dir)
    if key == "uwave":
        return load_uwave(data_dir, splits_dir=splits_dir)
    if key == "cwru":
        return load_cwru(data_dir, manifest_path=cwru_manifest)
    raise ValueError(f"Unsupported dataset: {dataset!r}")
