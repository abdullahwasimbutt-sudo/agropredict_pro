"""CropNet: a small PyTorch network that accepts unknown (NaN) measurements.

Input   7 raw values, with NaN where the farmer doesn't know the value.
Step 1  Each value is encoded by how far it reaches along its own number line. The line is
        cut into bins at the training quantiles: bins below the value are 1, bins above are 0,
        and the bin it falls in is a fraction. (Piecewise linear encoding, Gorishniy et al. 2022.)
        With one plain scaled number per input the network scored lower, because each crop
        occupies a narrow band with sharp edges, which is hard to cut out of a smooth line.
Step 2  A "known" flag is added per input. If a value is unknown, its bins AND its flag are 0,
        so the network can tell "rainfall is 0 mm" from "rainfall was never measured".
Step 3  Hidden layers: Linear -> BatchNorm -> ReLU -> Dropout.
Output  22 scores (logits), one per crop. Softmax turns them into probabilities.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def bin_edges(X: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile edges per feature, shape (features, n_bins + 1). Learned from training rows only."""
    edges = np.quantile(X, np.linspace(0, 1, n_bins + 1), axis=0).T
    tiny = (X.max(0) - X.min(0))[:, None] * 1e-6 * np.arange(n_bins + 1)
    return edges + tiny                        # whole-number inputs can repeat an edge; keep widths > 0


class CropNet(nn.Module):
    def __init__(self, edges, n_classes: int = 22, n_layers: int = 2, width: int = 128, dropout: float = 0.1):
        super().__init__()
        # Buffers are saved with the weights but not trained. Keeping the encoding inside the
        # model means it always takes raw values, so nobody can feed it badly scaled data.
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.float32))
        self.register_buffer("temperature", torch.tensor(1.0))   # set after training, see engine.py
        n_features, n_edges = self.edges.shape
        layers, size = [], n_features * n_edges                  # (n_edges - 1) bins + 1 "known" flag
        for _ in range(n_layers):
            layers += [nn.Linear(size, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        self.net = nn.Sequential(*layers, nn.Linear(size, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        known = ~torch.isnan(x)
        x = torch.where(known, x, torch.zeros_like(x)).unsqueeze(-1)
        left, right = self.edges[:, :-1], self.edges[:, 1:]
        bins = ((x - left) / (right - left)).clamp(0, 1)         # (batch, features, bins)
        flag = known.unsqueeze(-1).to(bins.dtype)
        encoded = torch.cat([bins * flag, flag], dim=-1).flatten(1)
        return self.net(encoded) / self.temperature
