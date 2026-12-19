"""Run trainable continual learning baselines and offline Joint-CNN."""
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

from bars.backbones import CNN1D64Backbone, HIDDEN_DIM
from bars.baselines import evaluate_cl_checkpoint, train_cl_baseline, train_joint_cnn
from bars.datasets import apply_input_norm, load_dataset


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["uci_har", "wisdm", "uwave", "cwru"], required=True)
    ap.add_argument("--methods", nargs="+", default=["EWC", "ER", "PASS", "DT2W", "CMD-PCL"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/nonfrozen_baselines")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/protocol.json")
    ap.add_argument("--runs", type=int, nargs="*", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    proto = json.loads(args.config.read_text(encoding="utf-8"))
    ds_cfg = proto["datasets"][args.dataset]
    tr_cfg = proto["training_budget"]
    run_ids = args.runs if args.runs else list(range(1, len(proto["model_seeds"]) + 1))

    x_tr, y_tr, x_va, y_va, x_te, y_te = load_dataset(args.dataset, args.data_dir)
    use_val = args.dataset in tr_cfg["val_select_datasets"]
    rows: list[dict] = []

    for method in args.methods:
        for run in run_ids:
            seed = int(proto["model_seeds"][run - 1])
            order = [int(c) for c in proto["class_orders"][args.dataset][run - 1]]
            tasks = [order[i : i + 2] for i in range(0, len(order), 2)]

            if method == "Joint-CNN":
                jc_cfg = proto["baselines"]["Joint-CNN"]
                bs = int(jc_cfg["batch_size_uwave" if args.dataset == "uwave" else "batch_size_default"])
                ck = train_joint_cnn(
                    x_tr, y_tr, x_va, y_va, int(ds_cfg["n_classes"]), seed,
                    epochs=int(jc_cfg["epochs"]), batch_size=bs,
                    patience=int(jc_cfg["patience"]), use_val_es=use_val, device=args.device,
                )
                mod = CNN1D64Backbone(ck["in_channels"], HIDDEN_DIM, ck["n_classes"]).to(args.device)
                mod.load_state_dict(ck["state_dict"], strict=True)
                mod.eval()
                x_ev = apply_input_norm(x_te, ck["mu"], ck["sd"])
                with torch.no_grad():
                    preds = mod(torch.from_numpy(x_ev).to(args.device)).argmax(dim=1).cpu().numpy()
                macro = float(np.mean([np.mean(preds[y_te == c] == c) for c in range(int(ds_cfg["n_classes"]))]) * 100.0)
                rows.append({
                    "dataset": args.dataset, "run": run, "method": "Joint-CNN",
                    "macro": macro, "F_T": float("nan"), "runtime_sec": ck["runtime_sec"],
                })
                print(f"[Joint-CNN | {args.dataset} | run {run}] macro={macro:.2f}% ({ck['runtime_sec']:.2f}s)", flush=True)
            else:
                hp = proto["baselines"][method]
                ck = train_cl_baseline(
                    method, x_tr, y_tr, x_va, y_va, tasks, order, int(ds_cfg["n_classes"]), seed,
                    epochs=int(tr_cfg["epochs"]), batch_size=int(ds_cfg["batch_size"]),
                    lr=float(tr_cfg["lr"]), use_val_select=use_val, hparams=hp, device=args.device,
                )
                res = evaluate_cl_checkpoint(ck, x_te, y_te, device=args.device)
                rows.append({
                    "dataset": args.dataset, "run": run, "method": method,
                    "macro": res["macro"] * 100.0, "old": res["old"] * 100.0, "new": res["new"] * 100.0,
                    "a_T": res["a_T"] * 100.0, "F_T": res["F_T"] * 100.0,
                    "raw_replay_kib": ck["raw_replay_kib"],
                    "train_persistent_kib": ck["train_persistent_kib"],
                    "infer_persistent_kib": ck["infer_persistent_kib"],
                    "runtime_sec": ck["runtime_sec"],
                })
                print(f"[{method} | {args.dataset} | run {run}] macro={res['macro']*100:.2f}% F_T={res['F_T']*100:.2f}% ({ck['runtime_sec']:.2f}s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{args.dataset}_nonfrozen_runs.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    print(df.groupby("method")[["macro", "F_T", "runtime_sec"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
