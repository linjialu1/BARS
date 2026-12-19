"""Unified 12-epoch continual learning baselines and offline Joint-CNN reference."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .backbones import CNN1D64Backbone, HIDDEN_DIM
from .datasets import apply_input_norm, fit_input_norm
from .metrics import evaluate_cil_sequence

DEFAULT_HPARAMS: dict[str, dict] = {
    "EWC": {"lambda_impt": 10000.0},
    "ER": {"exemplars_per_class": 20},
    "PASS": {"lambda_fkd": 10.0, "lambda_proto": 10.0},
    "DT2W": {"lambda_fmap": 1e-3, "lambda_lwf": 10.0, "lambda_proto": 10.0},
    "CMD-PCL": {"lambda_fmap": 1e-3, "lambda_lwf": 10.0, "lambda_proto": 10.0, "lambda_pic": 0.1},
}

_SDTW_CACHE: dict[tuple[int, int, str], list] = {}


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _tensor_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def _local_targets(labels: np.ndarray, seen: list[int]) -> np.ndarray:
    lookup = {int(c): i for i, c in enumerate(seen)}
    return np.asarray([lookup[int(y)] for y in labels], dtype=np.int64)


def _get_sdtw_schedule(n: int, m: int, device: torch.device) -> list:
    key = (n, m, str(device))
    if key not in _SDTW_CACHE:
        sched = []
        for s in range(2, n + m + 1):
            i_min = max(0, s - m)
            i_max = min(n, s)
            ii_min = max(1, s - m)
            ii_max = min(n, s - 1)
            p1_start = max(0, s - 1 - m)
            p2_start = max(0, s - 2 - m)
            a1 = ii_min - 1 - p1_start
            b1 = ii_max - p1_start
            a2 = ii_min - 1 - p2_start
            b2 = ii_max - p2_start
            ii = torch.arange(ii_min, ii_max + 1, device=device, dtype=torch.long) - 1
            jj = (s - (ii + 1)) - 1
            sched.append((i_min, i_max, s, a1, b1, a2, b2, ii, jj))
        _SDTW_CACHE[key] = sched
    return _SDTW_CACHE[key]


def soft_dtw_cost(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Exact anti-diagonal vectorized Soft-DTW cost over batch [B, T, D]."""
    bsz, n, _ = x.shape
    m = y.shape[1]
    d = torch.cdist(x.float(), y.float(), p=2).square()
    inf_vec = torch.full((bsz, 1), float("inf"), device=x.device, dtype=d.dtype)
    diags = [
        torch.zeros((bsz, 1), device=x.device, dtype=d.dtype),
        torch.full((bsz, 2), float("inf"), device=x.device, dtype=d.dtype),
    ]
    for i_min, i_max, s, a1, b1, a2, b2, ii, jj in _get_sdtw_schedule(n, m, x.device):
        prev1 = diags[s - 1]
        prev2 = diags[s - 2]
        prev = torch.stack((prev1[:, a1:b1], prev1[:, a1 + 1 : b1 + 1], prev2[:, a2:b2]), dim=0)
        val = d[:, ii, jj] + (-gamma * torch.logsumexp(-prev / gamma, dim=0))
        if i_min == 0 and i_max == s:
            diags.append(torch.cat((inf_vec, val, inf_vec), dim=1))
        elif i_min == 0:
            diags.append(torch.cat((inf_vec, val), dim=1))
        elif i_max == s:
            diags.append(torch.cat((val, inf_vec), dim=1))
        else:
            diags.append(val)
    return diags[n + m][:, 0]


def _soft_dtw_fmap_loss(fmap_s: torch.Tensor, fmap_t: torch.Tensor, max_steps: int = 32) -> torch.Tensor:
    if fmap_s.shape[2] > max_steps:
        fmap_s = F.adaptive_avg_pool1d(fmap_s, max_steps)
        fmap_t = F.adaptive_avg_pool1d(fmap_t, max_steps)
    return soft_dtw_cost(fmap_s.transpose(1, 2), fmap_t.transpose(1, 2), gamma=1.0).mean()


def _lwf_kd_loss(s_logits_old: torch.Tensor, t_logits_old: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(s_logits_old / temp, dim=1),
        F.softmax(t_logits_old / temp, dim=1),
        reduction="batchmean",
    )


def _sensor_rotate_batch(x: torch.Tensor, rotations: torch.Tensor, mu_t: torch.Tensor, sd_t: torch.Tensor) -> torch.Tensor:
    physical = x * sd_t + mu_t
    out = physical.clone()
    for start in range(0, x.shape[-1] - 2, 3):
        a, b, c = physical[..., start], physical[..., start + 1], physical[..., start + 2]
        for r_val, fn in (
            (1, lambda u, v, w: torch.stack((-v, u, w), dim=-1)),
            (2, lambda u, v, w: torch.stack((-u, -v, w), dim=-1)),
            (3, lambda u, v, w: torch.stack((v, -u, w), dim=-1)),
        ):
            mask = rotations == r_val
            if mask.any():
                out[mask, :, start : start + 3] = fn(a[mask], b[mask], c[mask])
    return (out - mu_t) / sd_t


def _fast_pos_idx(y_loc: torch.Tensor) -> torch.Tensor:
    n = y_loc.shape[0]
    same = y_loc.unsqueeze(1) == y_loc.unsqueeze(0)
    other = same & (~torch.eye(n, dtype=torch.bool, device=y_loc.device))
    has_other = other.any(dim=1)
    scores = torch.rand((n, n), device=y_loc.device, dtype=torch.float32)
    scores = torch.where(other, scores, torch.full_like(scores, -1.0))
    idx = scores.argmax(dim=1)
    return torch.where(has_other, idx, torch.arange(n, device=y_loc.device))


def compute_pic_loss(
    g_x: torch.Tensor,
    g_pos: torch.Tensor,
    proto_features: torch.Tensor,
    y_local: torch.Tensor,
    tau: float = 0.5,
) -> torch.Tensor:
    """Prototype-guided Instance Contrastive (PIC) loss for CMD-PCL."""
    bsz = g_x.size(0)
    g_xn = F.normalize(g_x, p=2, dim=1)
    g_pn = F.normalize(g_pos, p=2, dim=1)
    pos_sim = torch.sum(g_xn * g_pn, dim=1, keepdim=True) / tau
    if proto_features.numel() > 0:
        neg_proto = torch.matmul(g_xn, F.normalize(proto_features, p=2, dim=1).T) / tau
    else:
        neg_proto = torch.empty((bsz, 0), device=g_x.device, dtype=g_x.dtype)
    neg_batch = torch.matmul(g_xn, g_xn.T) / tau
    mask = y_local.unsqueeze(1) != y_local.unsqueeze(0)
    neg_batch = torch.where(mask, neg_batch, torch.full_like(neg_batch, -1e9))
    logits = torch.cat([pos_sim, neg_proto, neg_batch], dim=1)
    return F.cross_entropy(logits, torch.zeros(bsz, dtype=torch.long, device=g_x.device))


def _proto_aug_loss(
    proto_tensor: torch.Tensor,
    proto_local_labels: torch.Tensor,
    radius: float,
    model: nn.Module,
    seen: list[int],
    n_samples: int,
    device: torch.device,
) -> torch.Tensor:
    if proto_tensor.numel() == 0 or n_samples <= 0:
        return torch.zeros((), device=device)
    idx = torch.randint(0, proto_tensor.shape[0], (n_samples,), device=device)
    z = proto_tensor[idx] + torch.randn((n_samples, proto_tensor.shape[1]), device=device, dtype=proto_tensor.dtype) * radius
    return F.cross_entropy(model.head(z)[:, seen], proto_local_labels[idx])


def _compute_fisher(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    current_ids: np.ndarray,
    seen: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    fisher = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters()}
    model.eval()
    for s in range(0, len(current_ids), batch_size):
        ids = current_ids[s : s + batch_size]
        xx = torch.from_numpy(x[ids]).to(device)
        y_loc = torch.as_tensor(_local_targets(y[ids], seen), dtype=torch.long, device=device)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(xx)[:, seen], y_loc).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach().square()
    min_f = min(float(v.min().item()) for v in fisher.values())
    max_f = max(float(v.max().item()) for v in fisher.values())
    denom = max_f - min_f + 1e-32
    fisher_norm = {n: (v - min_f) / denom for n, v in fisher.items()}
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
    return fisher_norm, anchor


def _extract_features(model: nn.Module, x: np.ndarray, ids: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(ids), 256):
            xb = torch.from_numpy(x[ids[s : s + 256]]).to(device)
            parts.append(model.encode(xb).cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0) if parts else np.empty((0, HIDDEN_DIM), dtype=np.float32)


def _eval_on_ids(model: nn.Module, x: np.ndarray, y: np.ndarray, ids: np.ndarray, seen: list[int], device: torch.device) -> tuple[float, float]:
    model.eval()
    logits_parts = []
    with torch.no_grad():
        for s in range(0, len(ids), 256):
            xb = torch.from_numpy(x[ids[s : s + 256]]).to(device)
            logits_parts.append(model(xb)[:, seen].cpu())
    z = torch.cat(logits_parts, dim=0)
    truth = torch.as_tensor(_local_targets(y[ids], seen), dtype=torch.long)
    pred = z.argmax(dim=1).numpy()
    acc = float(np.mean([np.mean(pred[truth.numpy() == c] == c) for c in np.unique(truth.numpy())]))
    loss = float(F.cross_entropy(z, truth).item())
    return acc, loss


def train_cl_baseline(
    method: str,
    raw_tr: np.ndarray,
    y_tr: np.ndarray,
    raw_va: np.ndarray,
    y_va: np.ndarray,
    tasks: list[list[int]],
    order: list[int],
    n_classes: int,
    seed: int,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    use_val_select: bool = True,
    hparams: dict | None = None,
    sdtw_max_steps: int = 32,
    device: torch.device | str = "cpu",
) -> dict:
    """Train one unified-protocol CL baseline (EWC, ER, PASS, DT2W, or CMD-PCL)."""
    dev = torch.device(device)
    hp = dict(DEFAULT_HPARAMS[method])
    if hparams:
        hp.update(hparams)

    _sync(dev)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    t1_mask = np.isin(y_tr, tasks[0])
    mu, sd = fit_input_norm(raw_tr[t1_mask])
    x_tr = apply_input_norm(raw_tr, mu, sd)
    x_va = apply_input_norm(raw_va, mu, sd) if len(raw_va) else np.empty((0,) + raw_tr.shape[1:], dtype=np.float32)
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.as_tensor(sd, dtype=torch.float32, device=dev)

    model = CNN1D64Backbone(raw_tr.shape[-1], HIDDEN_DIM, n_classes, with_rot=(method == "PASS")).to(dev)
    ewcs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    mem_x, mem_y = [], []
    buf_x: np.ndarray | None = None
    buf_y: np.ndarray | None = None
    proto_state: dict = {"prototypes": {}, "radius": None}
    task_states: dict[int, dict[str, torch.Tensor]] = {}
    er_rng = np.random.default_rng(seed + 7777)
    n_tasks = len(tasks)

    for task_i, new_cls in enumerate(tasks, 1):
        seen = order[: 2 * task_i]
        old_cls = seen[:-2]
        current = np.nonzero(np.isin(y_tr, new_cls))[0]
        valids = np.nonzero(np.isin(y_va, seen))[0] if len(y_va) else np.empty((0,), dtype=np.int64)

        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
        teacher = None
        if old_cls and method in ("PASS", "DT2W", "CMD-PCL"):
            teacher = copy.deepcopy(model).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

        old_protos = [c for c in old_cls if int(c) in proto_state["prototypes"]]
        if old_protos:
            proto_tensor = torch.as_tensor(
                np.stack([proto_state["prototypes"][int(c)] for c in old_protos]),
                dtype=torch.float32,
                device=dev,
            )
            proto_loc = torch.as_tensor(_local_targets(np.asarray(old_protos, dtype=np.int64), seen), dtype=torch.long, device=dev)
        else:
            proto_tensor = torch.empty((0, HIDDEN_DIM), dtype=torch.float32, device=dev)
            proto_loc = torch.empty((0,), dtype=torch.long, device=dev)

        buf_y_loc = _local_targets(buf_y, seen) if (method == "ER" and buf_y is not None) else None
        best_state = None
        best_key = (-1.0, -float("inf"))

        for epoch in range(1, epochs + 1):
            perm = np.random.default_rng(seed + task_i * 1000 + epoch).permutation(current)
            model.train()
            for s in range(0, len(perm), batch_size):
                ids = perm[s : s + batch_size]
                xx = torch.from_numpy(x_tr[ids]).to(dev)
                y_loc = torch.as_tensor(_local_targets(y_tr[ids], seen), dtype=torch.long, device=dev)
                opt.zero_grad(set_to_none=True)
                feat, logits_full = model.representation_and_logits(xx)
                loss_ce = F.cross_entropy(logits_full[:, seen], y_loc)

                if method == "EWC":
                    loss = loss_ce
                    if ewcs:
                        pen = torch.zeros((), device=dev)
                        for f_map, a_map in ewcs:
                            for n, p in model.named_parameters():
                                pen = pen + (f_map[n] * (p - a_map[n]).square()).sum()
                        loss = loss + float(hp["lambda_impt"]) * pen
                elif method == "ER":
                    loss = loss_ce
                    if buf_x is not None and buf_y_loc is not None:
                        k_mem = min(len(ids), len(buf_x))
                        ridx = er_rng.choice(len(buf_x), size=k_mem, replace=False)
                        bx = torch.from_numpy(buf_x[ridx]).to(dev)
                        by = torch.as_tensor(buf_y_loc[ridx], dtype=torch.long, device=dev)
                        loss = loss + F.cross_entropy(model(bx)[:, seen], by)
                elif method == "PASS":
                    rots = torch.randint(0, 4, (len(xx),), device=dev)
                    xrot = _sensor_rotate_batch(xx, rots, mu_t, sd_t)
                    loss = loss_ce + F.cross_entropy(model.rotation_head(model.encode(xrot)), rots)
                    if teacher is not None:
                        with torch.no_grad():
                            old_feat = teacher.encode(xx)
                        loss = loss + float(hp["lambda_fkd"]) * F.mse_loss(feat, old_feat)
                        loss = loss + float(hp["lambda_proto"]) * _proto_aug_loss(
                            proto_tensor, proto_loc, proto_state["radius"] or 1e-3, model, seen, len(xx), dev
                        )
                elif method == "DT2W":
                    if teacher is None:
                        loss = loss_ce
                    else:
                        with torch.no_grad():
                            t_logits_old = teacher(xx)[:, old_cls]
                            t_fmap = teacher.feature_map(xx)
                        loss_fmap = _soft_dtw_fmap_loss(model.feature_map(xx), t_fmap, max_steps=sdtw_max_steps)
                        loss_kd = _lwf_kd_loss(logits_full[:, old_cls], t_logits_old, temp=2.0)
                        loss_pa = _proto_aug_loss(proto_tensor, proto_loc, proto_state["radius"] or 1e-3, model, seen, len(xx), dev)
                        w_new = 1.0 / float(task_i)
                        loss_old = (
                            float(hp["lambda_fmap"]) * loss_fmap
                            + float(hp["lambda_lwf"]) * loss_kd
                            + float(hp["lambda_proto"]) * loss_pa
                        )
                        loss = w_new * loss_ce + (1.0 - w_new) * loss_old
                elif method == "CMD-PCL":
                    if teacher is None:
                        loss = loss_ce
                    else:
                        with torch.no_grad():
                            t_logits_old = teacher(xx)[:, old_cls]
                            t_probs = F.softmax(t_logits_old, dim=1)
                            conf = t_probs.max(dim=1).values * torch.exp(torch.sum(t_probs * torch.log(t_probs + 1e-10), dim=1))
                            t_fmap = teacher.feature_map(xx)
                        s_fmap = model.feature_map(xx)
                        if s_fmap.shape[2] > sdtw_max_steps:
                            s_fmap = F.adaptive_avg_pool1d(s_fmap, sdtw_max_steps)
                            t_fmap = F.adaptive_avg_pool1d(t_fmap, sdtw_max_steps)
                        s_t, t_t = s_fmap.transpose(1, 2), t_fmap.transpose(1, 2)
                        mask = torch.sigmoid(F.cosine_similarity(s_t, t_t, dim=2) * conf.unsqueeze(1)).unsqueeze(2)
                        loss_fmap = soft_dtw_cost(s_t * mask, t_t * mask, gamma=1.0).mean()
                        loss_kd = _lwf_kd_loss(logits_full[:, old_cls], t_logits_old, temp=2.0)
                        loss_pa = _proto_aug_loss(proto_tensor, proto_loc, proto_state["radius"] or 1e-3, model, seen, len(xx), dev)
                        g_pos = model.encode(xx[_fast_pos_idx(y_loc)])
                        loss_pic = compute_pic_loss(feat, g_pos, proto_tensor, y_loc, tau=0.5)
                        w_new = 1.0 / float(task_i)
                        loss_old = (
                            float(hp["lambda_fmap"]) * loss_fmap
                            + float(hp["lambda_lwf"]) * loss_kd
                            + float(hp["lambda_proto"]) * loss_pa
                            + float(hp["lambda_pic"]) * loss_pic
                        )
                        loss = w_new * loss_ce + (1.0 - w_new) * loss_old
                else:
                    raise ValueError(f"Unsupported CL method: {method!r}")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            if use_val_select and len(valids) > 0:
                va, vl = _eval_on_ids(model, x_va, y_va, valids, seen, dev)
                key = (va, -vl)
                if key > best_key:
                    best_key = key
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif epoch == epochs:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state, strict=True)

        if method == "EWC" and task_i < n_tasks:
            ewcs.append(_compute_fisher(model, x_tr, y_tr, current, seen, batch_size, dev))
        elif method == "ER":
            k_ex = int(hp.get("exemplars_per_class", 20))
            rng_m = np.random.default_rng(seed + 100 * task_i)
            for c in new_cls:
                opts = current[y_tr[current] == c]
                chosen = rng_m.choice(opts, min(k_ex, len(opts)), replace=False)
                mem_x.append(x_tr[chosen].copy())
                mem_y.append(y_tr[chosen].copy())
            buf_x = np.concatenate(mem_x, axis=0)
            buf_y = np.concatenate(mem_y, axis=0)
        elif method in ("PASS", "DT2W", "CMD-PCL"):
            feats = _extract_features(model, x_tr, current, dev)
            cls_feats = []
            for c in new_cls:
                z = feats[y_tr[current] == c]
                if len(z):
                    proto_state["prototypes"][int(c)] = z.mean(axis=0).astype(np.float32)
                    cls_feats.append(z)
            if proto_state["radius"] is None and cls_feats:
                variances = [float(np.mean(np.var(z, axis=0, ddof=1 if len(z) > 1 else 0))) for z in cls_feats]
                proto_state["radius"] = float(np.sqrt(max(float(np.mean(variances)), 1e-12)))

        task_states[task_i] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _sync(dev)
    elapsed_sec = time.perf_counter() - t0
    final_state = task_states[n_tasks]
    model_train_b = _tensor_bytes(final_state)
    model_infer_b = sum(_tensor_bytes(v) for k, v in final_state.items() if not k.startswith("rotation_head."))
    norm_b = _tensor_bytes(mu.astype(np.float32)) + _tensor_bytes(sd.astype(np.float32))
    raw_b = _tensor_bytes(buf_x) if buf_x is not None else 0
    extra_b = 0
    if method == "EWC":
        extra_b = sum(_tensor_bytes(f) + _tensor_bytes(a) for f, a in ewcs)
    elif method in ("PASS", "DT2W", "CMD-PCL"):
        extra_b = model_infer_b + _tensor_bytes(proto_state["prototypes"]) + (4 if proto_state["radius"] is not None else 0)

    return {
        "method": method,
        "in_channels": int(raw_tr.shape[-1]),
        "n_classes": int(n_classes),
        "order": list(order),
        "tasks": [list(t) for t in tasks],
        "mu": mu,
        "sd": sd,
        "task_states": task_states,
        "raw_replay_kib": raw_b / 1024.0,
        "train_persistent_kib": (model_train_b + norm_b + raw_b + extra_b) / 1024.0,
        "infer_persistent_kib": (model_infer_b + norm_b) / 1024.0,
        "runtime_sec": float(elapsed_sec),
    }


def evaluate_cl_checkpoint(ck: dict, raw_eval: np.ndarray, y_eval: np.ndarray, device: torch.device | str = "cpu") -> dict:
    """Evaluate a trained CL checkpoint across all seen-task steps."""
    dev = torch.device(device)
    x_ev = apply_input_norm(raw_eval, ck["mu"], ck["sd"])
    with_rot = ck["method"] == "PASS"

    def logits_fn(ti: int, mask_seen: np.ndarray, seen: list[int]) -> np.ndarray:
        mod = CNN1D64Backbone(ck["in_channels"], HIDDEN_DIM, ck["n_classes"], with_rot=with_rot).to(dev)
        mod.load_state_dict(ck["task_states"][ti], strict=True)
        mod.eval()
        xm = x_ev[mask_seen]
        parts = []
        with torch.no_grad():
            for s in range(0, len(xm), 256):
                parts.append(mod(torch.from_numpy(xm[s : s + 256]).to(dev))[:, seen].cpu().numpy())
        return np.concatenate(parts, axis=0)

    return evaluate_cil_sequence(ck["tasks"], ck["order"], y_eval, logits_fn)


def train_joint_cnn(
    raw_tr: np.ndarray,
    y_tr: np.ndarray,
    raw_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    seed: int,
    epochs: int = 60,
    batch_size: int = 128,
    patience: int = 10,
    use_val_es: bool = True,
    device: torch.device | str = "cpu",
) -> dict:
    """Train the offline end-to-end 64-D 1D-CNN joint reference."""
    dev = torch.device(device)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mu, sd = fit_input_norm(raw_tr)
    x_tr = apply_input_norm(raw_tr, mu, sd)
    x_va = apply_input_norm(raw_va, mu, sd) if len(raw_va) else np.empty((0,) + raw_tr.shape[1:], dtype=np.float32)

    model = CNN1D64Backbone(raw_tr.shape[-1], HIDDEN_DIM, n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=min(batch_size, max(1, len(x_tr))),
        shuffle=True,
        generator=g,
    )

    best_state = None
    best_vacc, best_vloss = -1.0, float("inf")
    stagnant = 0

    for _ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        sched.step()
        if use_val_es and len(x_va) > 0:
            model.eval()
            with torch.no_grad():
                vlogits = model(torch.from_numpy(x_va).to(dev))
                vloss = float(F.cross_entropy(vlogits, torch.from_numpy(y_va.astype(np.int64)).to(dev)).item())
                vpred = vlogits.argmax(dim=1).cpu().numpy()
                vacc = float(np.mean([np.mean(vpred[y_va == k] == k) for k in range(n_classes)]))
            if (vacc > best_vacc + 1e-12) or (abs(vacc - best_vacc) <= 1e-12 and vloss < best_vloss):
                best_vacc, best_vloss = vacc, vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= patience:
                    break

    state = best_state if (use_val_es and best_state is not None) else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {
        "method": "Joint-CNN",
        "in_channels": int(raw_tr.shape[-1]),
        "n_classes": int(n_classes),
        "state_dict": state,
        "mu": mu,
        "sd": sd,
        "runtime_sec": time.perf_counter() - t0,
    }
