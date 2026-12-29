"""Everything the web app asks of the model. Needs only PyTorch, NumPy and pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import FEATURES, MODEL_PATH, RESULTS_DIR
from src.model import CropNet


def load_model(path=MODEL_PATH):
    """Rebuild the network from the saved settings and weights. Returns (model, crop names)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)      # weights_only: no pickled code runs
    p, weights = saved["params"], saved["state_dict"]
    model = CropNet(weights["edges"], len(saved["classes"]), p["n_layers"], p["width"], p["dropout"])
    model.load_state_dict(weights)
    return model.eval(), saved["classes"]


def load_ranges() -> pd.DataFrame:
    """Nine evenly spaced quantiles per crop and input, from the training rows (0 = min, 1 = max)."""
    return pd.read_csv(RESULTS_DIR / "crop_ranges.csv").set_index(["crop", "quantile"])


@torch.no_grad()
def probabilities(model, rows) -> np.ndarray:
    return torch.softmax(model(torch.as_tensor(np.asarray(rows, dtype=np.float32))), dim=1).numpy()


def as_row(field: dict) -> list[float]:
    """{"ph": 6.5, "rainfall": None} -> seven numbers in training order, NaN for unknown."""
    return [np.nan if field.get(f) is None else float(field[f]) for f in FEATURES]


def rank(model, classes, field: dict) -> list[tuple[str, float]]:
    p = probabilities(model, [as_row(field)])[0]
    return [(classes[i], float(p[i])) for i in np.argsort(-p)]


def measure_next(model, classes, ranges: pd.DataFrame, field: dict) -> list[tuple[str, float]]:
    """For each unknown input: how sure would we be, on average, after measuring it?

    We don't know the value yet, so we try the values it could have. Every crop that is still possible
    suggests its own nine typical values, weighted by how likely that crop is right now.
    """
    row = np.array(as_row(field))
    now = probabilities(model, [row])[0]
    out = []
    for j, f in enumerate(FEATURES):
        if not np.isnan(row[j]):
            continue
        values = ranges[f].unstack("quantile").loc[classes].to_numpy()       # (crops, 9)
        rows = np.tile(row, (values.size, 1))
        rows[:, j] = values.ravel()
        sure = probabilities(model, rows).max(1).reshape(values.shape).mean(1)
        out.append((f, float((now * sure).sum())))
    return sorted(out, key=lambda t: -t[1])


def leaders(model, classes, field: dict, grid: dict) -> dict[str, list[str]]:
    """{input: the leading crop at each value in grid[input], with the other readings unchanged}."""
    row, rows = np.array(as_row(field)), []
    for j, f in enumerate(FEATURES):
        block = np.tile(row, (len(grid[f]), 1))
        block[:, j] = grid[f]
        rows.append(block)
    best = iter(probabilities(model, np.concatenate(rows)).argmax(1))
    return {f: [classes[next(best)] for _ in grid[f]] for f in FEATURES}


def inside_range(ranges: pd.DataFrame, crop: str, field: dict) -> dict[str, bool]:
    r = ranges.loc[crop]
    return {f: bool(r.at[0.0, f] <= field[f] <= r.at[1.0, f]) for f in FEATURES if field.get(f) is not None}
