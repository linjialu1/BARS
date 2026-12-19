"""Compute pseudo-feature dispersion metrics (log-sigma, 1-Wasserstein, centroid crossing)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bars.backbones import extract_latent, train_task1_encoder
from bars.bars import DEFAULT_CLIP, DEFAULT_EPS_V, DEFAULT_KAPPA, nearest_source_class
from bars.datasets import apply_input_norm, fit_input_norm, load_dataset
from bars.descriptors import extract_descriptors, fit_descriptor_norm, normalize_descriptors
from bars.metrics import cross_boundary_intrusion, log_sigma_error, per_dim_wasserstein1


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/dispersion")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/protocol.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    proto = json.loads(args.config.read_text(encoding="utf-8"))
    rows: list[dict] = []

    for ds in ["uci_har", "wisdm", "uwave"]:
        ds_cfg = proto["datasets"][ds]
        x_tr_raw, y_tr, x_va_raw, y_va, _, _ = load_dataset(ds, args.data_dir)
        d_tr_raw = extract_descriptors(ds, x_tr_raw)
        d_va_raw = extract_descriptors(ds, x_va_raw)
        use_val = ds in proto["training_budget"]["val_select_datasets"]

        for run in range(1, len(proto["model_seeds"]) + 1):
            seed = int(proto["model_seeds"][run - 1])
            order = [int(c) for c in proto["class_orders"][ds][run - 1]]
            tasks = [order[i : i + 2] for i in range(0, len(order), 2)]
            m_t1 = np.isin(y_tr, tasks[0])

            mu_in, sd_in = fit_input_norm(x_tr_raw[m_t1])
            mu_d, sd_d = fit_descriptor_norm(d_tr_raw[m_t1])
            x_tr = apply_input_norm(x_tr_raw, mu_in, sd_in)
            x_va = apply_input_norm(x_va_raw, mu_in, sd_in)
            d_tr = normalize_descriptors(d_tr_raw, mu_d, sd_d)
            d_va = normalize_descriptors(d_va_raw, mu_d, sd_d)

            enc, _ = train_task1_encoder(
                "1D-CNN", x_tr[m_t1], y_tr[m_t1],
                x_va[np.isin(y_va, tasks[0])], y_va[np.isin(y_va, tasks[0])],
                tasks[0], int(ds_cfg["n_classes"]), seed,
                batch_size=int(ds_cfg["batch_size"]),
                epochs=int(proto["training_budget"]["epochs"]),
                use_val_select=use_val, device=args.device,
            )
            z_tr = np.concatenate([extract_latent(enc, x_tr, device=args.device), d_tr], axis=1)
            z_va = np.concatenate([extract_latent(enc, x_va, device=args.device), d_va], axis=1)

            c_map, v_map, n_map = {}, {}, {}
            for ti, new_cls in enumerate(tasks, 1):
                seen = order[: 2 * ti]
                old_cls = seen[:-2]
                cur_c = {int(c): z_tr[y_tr == c].mean(axis=0) for c in new_cls}
                cur_v = {int(c): z_tr[y_tr == c].var(axis=0, ddof=0) for c in new_cls}
                cur_n = {int(c): int(np.sum(y_tr == c)) for c in new_cls}
                all_c = {**c_map, **cur_c}
                all_v = {**v_map, **cur_v}
                pool_v = np.mean([all_v[int(c)].astype(np.float64) for c in seen], axis=0)

                for c in old_cls:
                    ci = int(c)
                    sc = nearest_source_class(c_map[ci], new_cls, cur_c)
                    res = z_tr[y_tr == sc] - cur_c[sc]
                    pz_rig = res + c_map[ci]
                    ao = n_map[ci] / (n_map[ci] + DEFAULT_KAPPA)
                    asrc = cur_n[sc] / (cur_n[sc] + DEFAULT_KAPPA)
                    std_o = np.sqrt(np.maximum(ao * v_map[ci] + (1.0 - ao) * pool_v, 1e-8))
                    std_s = np.sqrt(np.maximum(asrc * cur_v[sc] + (1.0 - asrc) * pool_v, 1e-8))
                    ratio = np.clip(std_o / (std_s + DEFAULT_EPS_V), DEFAULT_CLIP[0], DEFAULT_CLIP[1])
                    pz_bars = res * ratio + c_map[ci]
                    real_tr = z_tr[y_tr == ci]
                    real_va = z_va[y_va == ci]
                    rows.append({
                        "dataset": ds, "run": run, "task": ti, "old_class": ci, "src_class": sc,
                        "tr_log_sigma_rigid": log_sigma_error(pz_rig, real_tr),
                        "tr_log_sigma_bars": log_sigma_error(pz_bars, real_tr),
                        "tr_w1_rigid": per_dim_wasserstein1(pz_rig, real_tr),
                        "tr_w1_bars": per_dim_wasserstein1(pz_bars, real_tr),
                        "va_w1_rigid": per_dim_wasserstein1(pz_rig, real_va) if len(real_va) else float("nan"),
                        "va_w1_bars": per_dim_wasserstein1(pz_bars, real_va) if len(real_va) else float("nan"),
                        "intrusion_real": cross_boundary_intrusion(real_tr, ci, all_c),
                        "intrusion_rigid": cross_boundary_intrusion(pz_rig, ci, all_c),
                        "intrusion_bars": cross_boundary_intrusion(pz_bars, ci, all_c),
                    })
                c_map.update(cur_c)
                v_map.update(cur_v)
                n_map.update(cur_n)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out_csv = args.out_dir / "dispersion_192_pairs.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} pairs)")
    print(df.groupby("dataset")[["tr_w1_rigid", "tr_w1_bars", "va_w1_rigid", "va_w1_bars", "intrusion_rigid", "intrusion_bars"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
