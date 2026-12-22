"""Evaluate eight frozen-encoder configurations and export CWRU predictions."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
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
    fit_fecam_stats,
    fit_weighted_ridge,
    nearest_source_class,
    predict_ridge,
    score_fecam,
)
from bars.datasets import apply_input_norm, fit_input_norm, load_dataset
from bars.descriptors import (
    extract_descriptors,
    fit_descriptor_norm,
    normalize_descriptors,
)
from bars.metrics import evaluate_cil_sequence

cfg = json.loads((ROOT / "configs/controlled.json").read_text(encoding="utf8"))
sweep = cfg["sweep"]


def climb(initial, pool, target, seed, shift):
    # Lazy centering: all rows share offset; the candidate is stored before that offset.
    x = initial.astype("d")
    candidates = pool.astype("d")
    n = len(x)
    offset = np.zeros(x.shape[1])
    su = x.sum(0)
    sq = (x * x).sum(0)

    def obj(u, v):
        diff = v / n - (u / n) ** 2 - target
        return diff @ diff

    best = obj(su, sq)
    start = best
    rng = np.random.default_rng(seed)
    stale = accepted = 0
    pairs = rng.integers([n, len(pool)], size=(cfg["max_iter"], 2))
    for step, (i, j) in enumerate(pairs, 1):
        z = candidates[j] - offset
        change = z - x[i]
        u = su + change
        v = sq + change * (z + x[i])
        score = obj(u, v)
        if score < best:
            su, sq, best = u, v, score
            x[i] = z
            if shift:
                offset = -su / n
            stale = 0
            accepted += 1
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    return (x + offset).astype("f"), (step, accepted, start**0.5, best**0.5)


def batches(x, y, tasks, order, seed, m, diag=None):
    if m == "BARS":
        return build_replay_batches(
            x, y, tasks, order, seed, "bars", cfg["kappa"], tuple(cfg["clip"]), 0.001
        )
    centers = {}
    var = {}
    result = []
    for ti, new in enumerate(tasks, 1):
        seen = order[: 2 * ti]
        loc = {c: i for i, c in enumerate(seen)}
        mask = np.isin(y, new)
        cur = x[mask]
        yc = y[mask]
        parts = [cur]
        labs = [yc]
        for c in new:
            mat = cur[yc == c]
            centers[c] = mat.mean(0)
            var[c] = mat.var(0)
        for c in seen[:-2]:
            sc = nearest_source_class(centers[c], new, centers)
            other = next(v for v in new if v != sc)
            src = cur[yc == sc] - centers[sc]
            pool = cur[yc == other] - centers[other]
            r, info = climb(
                src, pool, var[c], seed * 10000 + ti * 100 + c, m == "Shift"
            )
            parts.append(r + centers[c])
            labs.append(np.full(len(r), c, dtype=np.int64))
            if diag is not None:
                assert (
                    abs(np.linalg.norm(r.astype("d").var(0) - var[c]) - info[-1]) < 1e-4
                )
                diag.append([ti, c, sc, len(src), len(pool), *info])
        result.append(
            dict(
                ti=ti,
                seen=seen,
                x_all=np.concatenate(parts),
                y_loc=np.asarray([loc[int(v)] for v in np.concatenate(labs)]),
            )
        )
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset", choices=["uci_har", "wisdm", "uwave", "cwru"], required=True
    )
    ap.add_argument("--backbone", choices=["1D-CNN", "CfC"], default="1D-CNN")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/bars_benchmark")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/protocol.json")
    ap.add_argument(
        "--runs",
        type=int,
        nargs="*",
        default=None,
        help="1-indexed run IDs (default: all 1..8)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--encoders",
        type=Path,
        help="Directory of frozen encoder .npz files. Otherwise train on task 1.",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="Score the full validation grid instead of evaluating test metrics.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    proto = json.loads(args.config.read_text(encoding="utf-8"))
    ds_cfg = proto["datasets"][args.dataset]
    b_cfg = proto["bars"]
    tr_cfg = proto["training_budget"]
    run_ids = args.runs if args.runs else list(range(1, len(proto["model_seeds"]) + 1))

    x_tr_raw, y_tr, x_va_raw, y_va, x_te_raw, y_te = load_dataset(
        args.dataset, args.data_dir
    )
    if args.validate:
        x_te_raw = x_va_raw
        assert run_ids == list(range(1, 9))
    d_tr_raw = extract_descriptors(args.dataset, x_tr_raw)
    d_te_raw = extract_descriptors(args.dataset, x_te_raw)

    gamma = float(b_cfg["gamma"])
    kappa = float(b_cfg["kappa"])
    clip = (float(b_cfg["clip"][0]), float(b_cfg["clip"][1]))
    eps_v = float(b_cfg["eps_v"])
    use_val = args.dataset in tr_cfg["val_select_datasets"]
    fecam_beta = float(
        proto["baselines"]["FeCAM"][
            "beta_cnn" if args.backbone == "1D-CNN" else "beta_cfc"
        ]
    )

    rows: list[dict] = []
    for run in run_ids:
        seed = int(proto["model_seeds"][run - 1])
        order = [int(c) for c in proto["class_orders"][args.dataset][run - 1]]
        tasks = [order[i : i + 2] for i in range(0, len(order), 2)]

        from bars.backbones import build_backbone

        cell = (
            args.backbone
            + "_"
            + ("wisdm_local_6class" if args.dataset == "wisdm" else args.dataset)
        )
        if args.encoders is None:
            m_t1 = np.isin(y_tr, tasks[0])
            mu_in, sd_in = fit_input_norm(x_tr_raw[m_t1])
            x_tr = apply_input_norm(x_tr_raw, mu_in, sd_in)
            x_va = apply_input_norm(x_va_raw, mu_in, sd_in)
            x_te = apply_input_norm(x_te_raw, mu_in, sd_in)

            mu_d, sd_d = fit_descriptor_norm(
                d_tr_raw[m_t1], eps=float(b_cfg["desc_std_eps"])
            )
            d_tr = normalize_descriptors(
                d_tr_raw,
                mu_d,
                sd_d,
                extra_eps=float(b_cfg["desc_extra_eps"]),
                clip_val=float(b_cfg["desc_clip"]),
            )
            d_te = normalize_descriptors(
                d_te_raw,
                mu_d,
                sd_d,
                extra_eps=float(b_cfg["desc_extra_eps"]),
                clip_val=float(b_cfg["desc_clip"]),
            )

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
        else:
            with np.load(args.encoders / f"{cell}_run_{run:02}.npz") as ck:
                enc = build_backbone(args.backbone, x_tr_raw.shape[-1], len(order)).to(
                    args.device
                )
                enc.load_state_dict(
                    {k: torch.from_numpy(ck[k]) for k in enc.state_dict()}
                )
                enc.eval()
                x_tr, x_te = [
                    (
                        (x - ck["mu"].reshape(1, 1, -1)) / ck["sd"].reshape(1, 1, -1)
                    ).astype(np.float32)
                    for x in (x_tr_raw, x_te_raw)
                ]
                d_tr, d_te = [
                    np.clip((x - ck["dm"]) / (ck["ds"] + 1.0e-6), -6, 6).astype(
                        np.float32
                    )
                    for x in (d_tr_raw, d_te_raw)
                ]
        lat_tr = extract_latent(enc, x_tr, device=args.device)
        lat_te = extract_latent(enc, x_te, device=args.device)
        jnt_tr = np.concatenate([lat_tr, d_tr], axis=1).astype(np.float32)
        jnt_te = np.concatenate([lat_te, d_te], axis=1).astype(np.float32)

        bt_bars = build_replay_batches(
            jnt_tr, y_tr, tasks, order, seed, "bars", kappa, clip, eps_v
        )

        if args.validate:

            def score(z):
                pred = np.asarray(order)[z.argmax(1)]
                return 100 * np.mean([(pred[y_va == c] == c).mean() for c in order])

            for g in sweep["gamma_grid"]:
                b = bt_bars[-1]
                w = fit_weighted_ridge(
                    b["x_all"], b["y_loc"], len(order), float(g), True
                )
                rows.append((cell, run, "BARS", g, score(predict_ridge(jnt_te, w))))
            for name, tr, va in [
                ("FeCAM-Official-Val", lat_tr, lat_te),
                ("FeCAM-Joint-Official-Val", jnt_tr, jnt_te),
            ]:
                for beta, reg, norm in product(
                    [0.5, 1.0], [0.01, 0.1, 0.5, 1.0, 2.0], [True, False]
                ):
                    st = {
                        c: fit_fecam_stats(tr[y_tr == c], beta, reg, norm)
                        for c in order
                    }
                    rows.append(
                        (
                            cell,
                            run,
                            name,
                            str((beta, reg, norm)),
                            score(score_fecam(va, order, st, beta, norm)),
                        )
                    )
            continue
        grid = sweep["gamma_grid"]
        g = float(max(grid, key=lambda k: grid[k]["per_cell"][cell]))
        models = {}
        for name, bs, reg in [
            ("BARS", bt_bars, gamma),
            ("BARS-cell", bt_bars, g),
            (
                "Rigid-Bal",
                build_replay_batches(
                    jnt_tr, y_tr, tasks, order, seed, "rigid", kappa, clip, eps_v
                ),
                gamma,
            ),
        ] + [
            (m, batches(jnt_tr, y_tr, tasks, order, seed, m), gamma)
            for m in ["Shift", "Multi"]
        ]:
            ws = {
                b["ti"]: fit_weighted_ridge(
                    b["x_all"], b["y_loc"], len(b["seen"]), reg, True
                )
                for b in bs
            }
            models[name] = lambda ti, mask, sn, w=ws: predict_ridge(jnt_te[mask], w[ti])
        for method, tr, te in [
            ("FeCAM-Official-Val", lat_tr, lat_te),
            ("FeCAM-Joint-Official-Val", jnt_tr, jnt_te),
            ("FeCAM", lat_tr, lat_te),
        ]:
            z = sweep["fecam_val_sel"][cell].get(
                method, dict(beta=fecam_beta, gamma=1.0, norm_cov=True)
            )
            st = {
                c: fit_fecam_stats(tr[y_tr == c], z["beta"], z["gamma"], z["norm_cov"])
                for c in order
            }
            models[method] = lambda ti, mask, sn, a=te, b=st, z=z: score_fecam(
                a[mask], sn, b, z["beta"], z["norm_cov"]
            )
        dest = args.out_dir / cell / f"run_{run:02}"
        dest.mkdir(parents=True, exist_ok=True)
        for name, predict in models.items():
            res = evaluate_cil_sequence(tasks, order, y_te, predict)
            rows.append(
                dict(
                    cell=cell,
                    run=run,
                    method=name,
                    macro=100 * res["macro"],
                    F_T=100 * res["F_T"],
                )
            )
            if args.dataset == "cwru" and name in ["Rigid-Bal", "BARS"]:
                pred = []
                for ti in range(1, len(tasks) + 1):
                    seen = order[: ti * 2]
                    mask = np.isin(y_te, seen)
                    yp = np.asarray(seen)[predict(ti, mask, seen).argmax(1)]
                    pred.extend(
                        (args.backbone, seed, name, ti, k, u, v)
                        for k, u, v in zip(np.where(mask)[0], y_te[mask], yp)
                    )
                pd.DataFrame(
                    pred, columns="model seed method stage index truth pred".split()
                ).to_csv(dest / (name + ".csv"), index=False)
        frame = pd.DataFrame(rows[-len(models) :])
        frame.to_csv(dest / "metrics.csv", index=False)
        print(frame.to_string(index=False))
    if args.validate:
        frame = pd.DataFrame(
            rows, columns=["cell", "run", "method", "config", "validation"]
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out_dir / (cell + ".csv"), index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
