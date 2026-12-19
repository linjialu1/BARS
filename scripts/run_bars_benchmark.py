"""Run frozen-space continual learning experiments (BARS and baselines)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bars.backbones import extract_latent, train_task1_encoder
from bars.bars import (
    build_replay_batches,
    fit_diag_gnb_snapshots,
    fit_fecam_stats,
    fit_fetril_ridge,
    fit_weighted_ridge,
    predict_ridge,
    score_diag_gnb,
    score_fecam,
)
from bars.datasets import apply_input_norm, fit_input_norm, load_dataset
from bars.descriptors import extract_descriptors, fit_descriptor_norm, normalize_descriptors
from bars.metrics import evaluate_cil_sequence


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["uci_har", "wisdm", "uwave", "cwru"], required=True)
    ap.add_argument("--backbone", choices=["1D-CNN", "CfC"], default="1D-CNN")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/bars_benchmark")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/protocol.json")
    ap.add_argument("--runs", type=int, nargs="*", default=None, help="1-indexed run IDs (default: all 1..8)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    proto = json.loads(args.config.read_text(encoding="utf-8"))
    ds_cfg = proto["datasets"][args.dataset]
    b_cfg = proto["bars"]
    tr_cfg = proto["training_budget"]
    run_ids = args.runs if args.runs else list(range(1, len(proto["model_seeds"]) + 1))

    x_tr_raw, y_tr, x_va_raw, y_va, x_te_raw, y_te = load_dataset(args.dataset, args.data_dir)
    d_tr_raw = extract_descriptors(args.dataset, x_tr_raw)
    d_va_raw = extract_descriptors(args.dataset, x_va_raw)
    d_te_raw = extract_descriptors(args.dataset, x_te_raw)

    gamma = float(b_cfg["gamma"])
    kappa = float(b_cfg["kappa"])
    clip = (float(b_cfg["clip"][0]), float(b_cfg["clip"][1]))
    eps_v = float(b_cfg["eps_v"])
    use_val = args.dataset in tr_cfg["val_select_datasets"]
    fecam_beta = float(proto["baselines"]["FeCAM"]["beta_cnn" if args.backbone == "1D-CNN" else "beta_cfc"])

    rows: list[dict] = []
    for run in run_ids:
        seed = int(proto["model_seeds"][run - 1])
        order = [int(c) for c in proto["class_orders"][args.dataset][run - 1]]
        tasks = [order[i : i + 2] for i in range(0, len(order), 2)]

        m_t1 = np.isin(y_tr, tasks[0])
        mu_in, sd_in = fit_input_norm(x_tr_raw[m_t1])
        x_tr = apply_input_norm(x_tr_raw, mu_in, sd_in)
        x_va = apply_input_norm(x_va_raw, mu_in, sd_in)
        x_te = apply_input_norm(x_te_raw, mu_in, sd_in)

        mu_d, sd_d = fit_descriptor_norm(d_tr_raw[m_t1], eps=float(b_cfg["desc_std_eps"]))
        d_tr = normalize_descriptors(d_tr_raw, mu_d, sd_d, extra_eps=float(b_cfg["desc_extra_eps"]), clip_val=float(b_cfg["desc_clip"]))
        d_va = normalize_descriptors(d_va_raw, mu_d, sd_d, extra_eps=float(b_cfg["desc_extra_eps"]), clip_val=float(b_cfg["desc_clip"]))
        d_te = normalize_descriptors(d_te_raw, mu_d, sd_d, extra_eps=float(b_cfg["desc_extra_eps"]), clip_val=float(b_cfg["desc_clip"]))

        enc, enc_sec = train_task1_encoder(
            kind=args.backbone,
            x_tr=x_tr[m_t1],
            y_tr=y_tr[m_t1],
            x_va=x_va[np.isin(y_va, tasks[0])],
            y_va=y_va[np.isin(y_va, tasks[0])],
            task1_classes=tasks[0],
            n_classes=int(ds_cfg["n_classes"]),
            seed=seed,
            batch_size=int(ds_cfg["batch_size"]),
            epochs=int(tr_cfg["epochs"]),
            lr=float(tr_cfg["lr"]),
            hidden_dim=int(proto["hidden_dim"]),
            use_val_select=use_val,
            device=args.device,
        )
        lat_tr = extract_latent(enc, x_tr, device=args.device)
        lat_te = extract_latent(enc, x_te, device=args.device)
        jnt_tr = np.concatenate([lat_tr, d_tr], axis=1).astype(np.float32)
        jnt_te = np.concatenate([lat_te, d_te], axis=1).astype(np.float32)

        t0 = time.perf_counter()
        bt_bars = build_replay_batches(jnt_tr, y_tr, tasks, order, seed, "bars", kappa, clip, eps_v)
        ws_bars = {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, True) for b in bt_bars}
        bars_inc_sec = time.perf_counter() - t0

        bt_rig = build_replay_batches(jnt_tr, y_tr, tasks, order, seed, "rigid", kappa, clip, eps_v)
        bt_nr = build_replay_batches(lat_tr, y_tr, tasks, order, seed, "rigid", kappa, clip, eps_v)
        bt_pm = build_replay_batches(jnt_tr, y_tr, tasks, order, seed, "perm", kappa, clip, eps_v)
        bt_dg = build_replay_batches(jnt_tr, y_tr, tasks, order, seed, "diag_gauss", kappa, clip, eps_v)
        bt_ora = build_replay_batches(jnt_tr, y_tr, tasks, order, seed, "oracle", kappa, clip, eps_v)

        ridge_models = {
            "BARS": (jnt_te, ws_bars, bars_inc_sec),
            "BARS (w/o bal.)": (jnt_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, False) for b in bt_bars}, 0.0),
            "Rigid": (jnt_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, False) for b in bt_rig}, 0.0),
            "Neural-Rigid": (lat_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, False) for b in bt_nr}, 0.0),
            "BARS-Perm": (jnt_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, True) for b in bt_pm}, 0.0),
            "Diag-Gauss": (jnt_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, True) for b in bt_dg}, 0.0),
            "FeTrIL": (lat_te, {b["ti"]: fit_fetril_ridge(b["x_all"], b["y_loc"], len(b["seen"]), float(proto["baselines"]["FeTrIL"]["ridge_lambda"])) for b in bt_nr}, 0.0),
            "Oracle-72D": (jnt_te, {b["ti"]: fit_weighted_ridge(b["x_all"], b["y_loc"], len(b["seen"]), gamma, True) for b in bt_ora}, 0.0),
        }
        for name, (x_ev, ws_map, inc_s) in ridge_models.items():
            res = evaluate_cil_sequence(
                tasks, order, y_te, lambda ti, msk, sn, _ws=ws_map, _xe=x_ev: predict_ridge(_xe[msk], _ws[ti])
            )
            rows.append({
                "backbone": args.backbone, "dataset": args.dataset, "run": run, "method": name,
                "macro": res["macro"] * 100.0, "old": res["old"] * 100.0, "new": res["new"] * 100.0,
                "a_T": res["a_T"] * 100.0, "F_T": res["F_T"] * 100.0, "enc_sec": enc_sec, "inc_sec": inc_s,
            })

        fc_stats = {int(c): fit_fecam_stats(lat_tr[y_tr == int(c)], fecam_beta, 1.0, True) for c in order}
        res_fc = evaluate_cil_sequence(
            tasks, order, y_te, lambda ti, msk, sn, _st=fc_stats: score_fecam(lat_te[msk], sn, _st, fecam_beta, True)
        )
        rows.append({
            "backbone": args.backbone, "dataset": args.dataset, "run": run, "method": "FeCAM",
            "macro": res_fc["macro"] * 100.0, "old": res_fc["old"] * 100.0, "new": res_fc["new"] * 100.0,
            "a_T": res_fc["a_T"] * 100.0, "F_T": res_fc["F_T"] * 100.0, "enc_sec": enc_sec, "inc_sec": 0.0,
        })

        mu_g, snaps_g = fit_diag_gnb_snapshots(jnt_tr, y_tr, tasks, order, kappa)
        res_g = evaluate_cil_sequence(
            tasks, order, y_te, lambda ti, msk, sn, _sn=snaps_g, _mm=mu_g: score_diag_gnb(jnt_te[msk], sn, _mm, _sn[ti])
        )
        rows.append({
            "backbone": args.backbone, "dataset": args.dataset, "run": run, "method": "Diag-GNB",
            "macro": res_g["macro"] * 100.0, "old": res_g["old"] * 100.0, "new": res_g["new"] * 100.0,
            "a_T": res_g["a_T"] * 100.0, "F_T": res_g["F_T"] * 100.0, "enc_sec": enc_sec, "inc_sec": 0.0,
        })
        print(f"[{args.backbone} | {args.dataset} | run {run}] BARS={rows[-10]['macro']:.2f}%", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out_csv = args.out_dir / f"{args.backbone}_{args.dataset}_runs.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    print(df.groupby("method")[["macro", "F_T"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
