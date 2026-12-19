"""1D-CNN and CfC temporal encoders with mean pooling."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HIDDEN_DIM = 64


class CNN1D64Backbone(nn.Module):
    """Three-layer 1D-CNN with global arithmetic mean pooling (C -> 48 -> 64 -> 64)."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = HIDDEN_DIM,
        n_classes: int = 6,
        with_rot: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(48, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(hidden_dim, n_classes)
        if with_rot:
            self.rotation_head = nn.Linear(hidden_dim, 4)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-pooling temporal feature map [B, D, T']."""
        return self.conv(x.transpose(1, 2))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return mean-pooled latent embedding [B, D]."""
        return self.feature_map(x).mean(dim=-1)

    def representation_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(x)
        return feat, self.head(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


class CfC64Backbone(nn.Module):
    """Mean-pooled Closed-form Continuous-time (CfC) encoder."""

    pooling = "mean"

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = HIDDEN_DIM,
        n_classes: int = 6,
    ) -> None:
        super().__init__()
        try:
            from ncps.torch import CfC
        except ImportError as exc:
            raise ImportError(
                "CfC backbone requires ncps==1.0.1. Install it with `pip install ncps==1.0.1`."
            ) from exc
        self.encoder = CfC(in_channels, hidden_dim, batch_first=True, return_sequences=True)
        self.head = nn.Linear(hidden_dim, n_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.encoder(x)
        return sequence.mean(dim=1)

    def representation_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.encode(x)
        return pooled, self.head(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def build_backbone(
    kind: str,
    in_channels: int,
    n_classes: int,
    hidden_dim: int = HIDDEN_DIM,
    with_rot: bool = False,
) -> nn.Module:
    """Instantiate either the 1D-CNN or CfC mean-pooled backbone."""
    if kind == "1D-CNN":
        return CNN1D64Backbone(in_channels, hidden_dim=hidden_dim, n_classes=n_classes, with_rot=with_rot)
    if kind == "CfC":
        if with_rot:
            raise ValueError("rotation_head is only supported for 1D-CNN.")
        return CfC64Backbone(in_channels, hidden_dim=hidden_dim, n_classes=n_classes)
    raise ValueError(f"Unsupported backbone kind: {kind!r}")


def train_task1_encoder(
    kind: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    task1_classes: list[int],
    n_classes: int,
    seed: int,
    batch_size: int = 128,
    epochs: int = 12,
    lr: float = 1e-3,
    hidden_dim: int = HIDDEN_DIM,
    use_val_select: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, float]:
    """Train the Task-1 encoder under the unified protocol and return (model, elapsed_sec)."""
    dev = torch.device(device)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_backbone(kind, x_tr.shape[-1], n_classes, hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=min(batch_size, max(1, len(x_tr))), shuffle=True, generator=g)

    t1_idx = torch.tensor(task1_classes, dtype=torch.long, device=dev)
    loc_map = {int(c): i for i, c in enumerate(task1_classes)}
    y_va_loc = np.asarray([loc_map[int(v)] for v in y_va], dtype=np.int64)

    best_state = None
    best_val_acc = -1.0
    best_val_loss = float("inf")

    for _ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(dev)
            yb_loc = torch.tensor([loc_map[int(v)] for v in yb.tolist()], dtype=torch.long, device=dev)
            opt.zero_grad(set_to_none=True)
            _, logits_full = model.representation_and_logits(xb)
            loss = nn.functional.cross_entropy(logits_full[:, t1_idx], yb_loc)
            loss.backward()
            opt.step()

        if use_val_select and len(x_va) > 0:
            model.eval()
            with torch.no_grad():
                xv = torch.from_numpy(x_va).to(dev)
                _, vlogits_full = model.representation_and_logits(xv)
                vlogits = vlogits_full[:, t1_idx]
                vloss = float(nn.functional.cross_entropy(vlogits, torch.from_numpy(y_va_loc).to(dev)).item())
                vpred = vlogits.argmax(dim=1).cpu().numpy()
                vacc = float(np.mean([np.mean(vpred[y_va_loc == k] == k) for k in range(len(task1_classes))]))
            if (vacc > best_val_acc + 1e-12) or (abs(vacc - best_val_acc) <= 1e-12 and vloss < best_val_loss):
                best_val_acc = vacc
                best_val_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if use_val_select and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, time.perf_counter() - t0


@torch.no_grad()
def extract_latent(
    model: nn.Module,
    x_arr: np.ndarray,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Extract mean-pooled latent embeddings [N, D] as float32 NumPy array."""
    dev = torch.device(device)
    model.eval()
    parts = []
    for i in range(0, len(x_arr), batch_size):
        xb = torch.from_numpy(x_arr[i : i + batch_size]).to(dev)
        h = model.encode(xb)
        parts.append(h.cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)
