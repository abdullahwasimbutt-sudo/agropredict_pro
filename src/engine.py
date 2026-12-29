"""Training loop, prediction, scores and confidence calibration."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.data import hide_values
from src.model import CropNet, bin_edges

EPOCHS = 80
torch.set_num_threads(1)     # the network is tiny; extra threads only add overhead


def fit(X: np.ndarray, y: np.ndarray, params: dict, X_val=None, y_val=None, epochs: int = EPOCHS,
        seed: int = 42, log_every: int = 4):
    """Train one CropNet. Returns the model and its loss history [(epoch, train, val), ...]."""
    torch.manual_seed(seed)
    model = CropNet(bin_edges(X, params["n_bins"]), n_layers=params["n_layers"],
                    width=params["width"], dropout=params["dropout"])
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    n, bs = len(X), params["batch_size"]
    batches = n // bs
    # The learning rate warms up, then falls to almost zero, so training settles without early stopping.
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=params["lr"], total_steps=epochs * batches)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = torch.randperm(n)
        for b in range(batches):
            idx = order[b * bs:(b + 1) * bs]
            xb = X[idx].clone()
            # Hide random values, different ones every epoch. This is how the network
            # learns to answer when part of the soil test is missing.
            xb[torch.rand_like(xb) < params["hide_rate"]] = float("nan")
            opt.zero_grad()
            loss = loss_fn(model(xb), y[idx])
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.item()
        if epoch == 1 or epoch % log_every == 0:
            val = float("nan")
            if X_val is not None:
                val = float(loss_fn(logits(model, X_val), torch.as_tensor(y_val)))
            history.append((epoch, total / batches, val))
    model.eval()
    return model, history


@torch.no_grad()
def logits(model: CropNet, X: np.ndarray) -> torch.Tensor:
    model.eval()                       # turns dropout off and freezes BatchNorm
    return model(torch.as_tensor(np.asarray(X), dtype=torch.float32))


def predict_proba(model: CropNet, X: np.ndarray) -> np.ndarray:
    return torch.softmax(logits(model, X), dim=1).numpy()


def scores(y, proba) -> dict:
    pred = proba.argmax(1)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0))}


def score_with_missing(predict, X, y, ks, repeats: int = 1, seed: int = 0) -> dict:
    """{k: scores} when k values are hidden per row, averaged over `repeats` random patterns."""
    out = {}
    for k in ks:
        runs = [scores(y, predict(hide_values(X, k, seed + 100 * k + r))) for r in range(repeats if k else 1)]
        out[k] = {m: float(np.mean([r[m] for r in runs])) for m in runs[0]}
    return out


def fit_temperature(all_logits: torch.Tensor, y: np.ndarray) -> float:
    """One number that divides the logits so that "80% sure" is right about 80% of the time.
    Fitted on out-of-fold predictions, never on the test set."""
    y = torch.as_tensor(y)
    grid = torch.linspace(0.3, 3.0, 271)
    losses = [nn.functional.cross_entropy(all_logits / t, y).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


def calibration_error(y, proba, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy."""
    conf, ok = proba.max(1), proba.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(ok[which == b].mean() - conf[which == b].mean())
                     for b in range(bins) if (which == b).any()))
