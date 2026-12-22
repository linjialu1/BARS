"""Print paper result tables from files in results/."""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CTRL = RESULTS / "controlled"


def r2(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main() -> None:
    summary = json.loads((RESULTS / "paper_tables_summary.json").read_text(encoding="utf-8"))
    sens = json.loads((RESULTS / "val_sensitivity.json").read_text(encoding="utf-8"))
    perf = pd.read_csv(CTRL / "performance.csv")
    ctrl_sum = pd.read_csv(CTRL / "summary.csv")
    err = pd.read_csv(CTRL / "error_counts.csv")
    scope = pd.read_csv(CTRL / "paired_scope.csv")

    print("=== Table 2: Primary 1D-CNN Benchmarks (A_T / F_T, %) ===")
    print(f"{'Method':12s} {'UCI-HAR':>14s} {'WISDM-6':>14s} {'UWave':>14s} {'Mean A_T':>10s}")
    for m, row in summary["table2_cnn64_main"].items():
        def fmt(d: dict) -> str:
            return f"{d['A_T']:5.1f} /  N/A " if d["F_T"] is None else f"{d['A_T']:5.1f} / {d['F_T']:5.1f}"
        print(f"{m:12s} {fmt(row['uci_har']):>14s} {fmt(row['wisdm']):>14s} {fmt(row['uwave']):>14s} {row['mean_A_T']:10.1f}")

    print("\n=== Table 3: Primary Benchmarks with CfC Backbone (A_T / F_T, %) ===")
    print(f"{'Method':10s} {'UCI-HAR':>14s} {'WISDM-6':>14s} {'UWave':>14s}")
    for m, row in summary["table3_cfc_cwru"].items():
        cols = [f"{row[k]['A_T']:5.1f} / {row[k]['F_T']:4.1f}" for k in ["CfC_uci_har", "CfC_wisdm", "CfC_uwave"]]
        print(f"{m:10s} " + " ".join(f"{c:>14s}" for c in cols))

    print("\n=== Table 4: Eight-Unit Ablations (BARS minus Control, pp) ===")
    piv = perf.groupby(["cell", "method"])["macro"].mean().unstack()
    ctrls = ["Rigid-Bal", "BARS-NoShrink", "BARS-NoClip", "BARS-Neural", "BARS-Perm"]
    order = [
        "1D-CNN_uci_har", "1D-CNN_wisdm_local_6class", "1D-CNN_uwave", "1D-CNN_cwru",
        "CfC_uci_har", "CfC_wisdm_local_6class", "CfC_uwave", "CfC_cwru",
    ]
    print(f"{'Unit':26s} " + " ".join(f"{c:>13s}" for c in ctrls))
    for cell in order:
        vals = [f"{piv.loc[cell, 'BARS'] - piv.loc[cell, c]:+13.2f}" for c in ctrls]
        print(f"{cell:26s} " + " ".join(vals))
    means = [f"{(piv.loc[order, 'BARS'] - piv.loc[order, c]).mean():+13.2f}" for c in ctrls]
    print(f"{'Eight-unit mean':26s} " + " ".join(means))

    print("\n=== Table 5: Controlled FeTrIL++ Shift vs BARS (A_T %, pp, ms) ===")
    print(f"{'Unit':26s} {'Shift':>7s} {'BARS':>7s} {'Diff':>7s} {'Wins':>6s} {'Shift ms':>9s} {'BARS ms':>8s}")
    cs = ctrl_sum.set_index("cell").loc[order]
    for cell, r in cs.iterrows():
        print(f"{cell:26s} {r['Shift_macro']:7.2f} {r['BARS_macro']:7.2f} {r['delta']:+7.2f} {int(r['wins']):>2d}/8  {r['Shift_ms']:9.2f} {r['BARS_ms']:8.2f}")
    print(f"{'Equal-weight mean':26s} {cs['Shift_macro'].mean():7.2f} {cs['BARS_macro'].mean():7.2f} {cs['delta'].mean():+7.2f} {'--':>6s} {cs['Shift_ms'].mean():9.2f} {cs['BARS_ms'].mean():8.2f}")

    print("\n=== Table 6: Storage (KiB) and End-to-End Time (s) on 1D-CNN Primary Benchmarks ===")
    print(f"{'Method':10s} {'Mean A_T':>9s} {'Raw':>6s} {'Train':>7s} {'Infer':>7s} {'Time(s)':>8s}")
    for m in ["EWC", "ER", "PASS", "DT2W", "CMD-PCL", "FeCAM", "FeTrIL", "BARS"]:
        r = summary["table5_efficiency_3ds"][m]
        print(f"{m:10s} {r['mean_A_T']:9.1f} {r['raw_replay_kib']:6.1f} {r['train_persistent_kib']:7.1f} {r['infer_persistent_kib']:7.1f} {r2(r['time_s']):>8s}")

    print(f"\n=== Table 7: 48 kHz CWRU 10-Condition Diagnosis (Joint-CNN = {summary['cwru_joint_cnn_mean']:.1f}%) ===")
    print(f"{'Method':10s} {'1D-CNN A_T / F_T':>18s} {'CfC A_T / F_T':>18s}")
    for m, row in summary["table3_cfc_cwru"].items():
        c1 = f"{row['1D-CNN_cwru']['A_T']:5.1f} / {row['1D-CNN_cwru']['F_T']:4.1f}"
        c2 = f"{row['CfC_cwru']['A_T']:5.1f} / {row['CfC_cwru']['F_T']:4.1f}"
        print(f"{m:10s} {c1:>18s} {c2:>18s}")

    print("\n=== Table 8: CWRU Window-Level Error Breakdown (%) ===")
    print(f"{'Backbone':8s} {'Replay':10s} {'Macro':>7s} {'Alarm':>7s} {'Miss':>7s} {'Conf.':>7s}")
    for model in ["1D-CNN", "CfC"]:
        for method in ["Rigid-Bal", "BARS"]:
            g = err[(err["model"] == model) & (err["method"] == method)]
            macro = piv.loc[f"{model}_cwru", method]
            alarm = 100.0 * g["alarm"].sum() / (8 * 60)
            miss = 100.0 * g["miss"].sum() / (8 * 540)
            wrong = 100.0 * g["wrong"].sum() / (8 * 540)
            print(f"{model:8s} {method:10s} {macro:7.2f} {alarm:7.2f} {miss:7.2f} {wrong:7.2f}")

    print(f"\n=== Appendix C: Validation Sensitivity (gamma={sens['selected_gamma']:g}, 8-unit mean={sens['selected_gamma_val_mean']:.2f}%) ===")
    primary_scope = scope[scope["cell"].isin(["1D-CNN_uci_har", "1D-CNN_wisdm_local_6class", "1D-CNN_uwave"])]
    g3 = primary_scope.groupby("cell")[["BARS", "FeCAM", "BARS-cell", "FeCAM-Official-Val", "FeCAM-Joint-Official-Val"]].mean()
    print(f"  Per-unit tuned 1D-CNN 3-primary mean: BARS={g3['BARS-cell'].mean():.2f}%, F64={g3['FeCAM-Official-Val'].mean():.2f}%, F72={g3['FeCAM-Joint-Official-Val'].mean():.2f}%")


if __name__ == "__main__":
    main()
