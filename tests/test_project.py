"""Run from the project folder:  python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import engine, predict  # noqa: E402
from src.config import FEATURES, TARGET  # noqa: E402
from src.data import hide_values, load_clean, split  # noqa: E402

TRAIN, TEST = split(load_clean())


def test_split_is_balanced_and_has_no_overlap():
    assert set(TRAIN.index).isdisjoint(TEST.index)
    assert (TRAIN[TARGET].value_counts() == 80).all() and (TEST[TARGET].value_counts() == 20).all()


def test_hide_values_hides_exactly_k_per_row():
    X = np.ones((50, 7))
    assert (np.isnan(hide_values(X, 3, seed=0)).sum(1) == 3).all()
    assert not np.isnan(X).any()                       # the original is untouched


def test_pytorch_model_trains():
    ids = TRAIN[TARGET].astype("category").cat.codes.to_numpy().astype(np.int64)
    params = dict(n_layers=1, width=64, n_bins=16, dropout=0.0, hide_rate=0.2, lr=5e-3, weight_decay=1e-5, batch_size=64)
    _, history = engine.fit(TRAIN[FEATURES].to_numpy(float), ids, params, epochs=8)
    assert history[-1][1] < history[0][1] / 2          # the training loss at least halves


def test_unknown_is_not_the_same_as_the_lowest_value():
    model, _ = predict.load_model()
    unknown = [np.nan] * 7                             # nothing known at all...
    low = unknown[:6] + [0.0]                          # ...versus "it never rains"
    assert not np.allclose(predict.probabilities(model, [low]), predict.probabilities(model, [unknown]), atol=1e-3)


def test_saved_model_is_accurate_and_gives_probabilities():
    model, classes = predict.load_model()
    p = predict.probabilities(model, TEST[FEATURES].to_numpy(float))
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    assert (np.array(classes)[p.argmax(1)] == TEST[TARGET].to_numpy()).mean() > 0.97


def test_measuring_more_helps():
    model, classes = predict.load_model()
    field = {"temperature": 24.0, "humidity": 91, "rainfall": 108}      # apple, orange or pomegranate
    now = predict.rank(model, classes, field)[0][1]
    options = predict.measure_next(model, classes, predict.load_ranges(), field)
    assert [f for f, _ in options] and options[0][1] > now and len(options) == 4


def test_answer_for_any_mix_of_readings():
    from app.views import find
    from src.config import FEATURES
    for example in find.EXAMPLES.values():
        a = find.answer(example)
        assert sum(s["count"] for s in a["shares"]) == 100 and set(a["tracks"]) == set(FEATURES)
        assert all(runs[-1][2] == 100 for runs in a["tracks"].values())      # each slider track is fully painted
    assert find.answer({})["shares"] == []                                    # nothing known: no crop is named


def test_every_page_of_the_app_runs():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    for page in ("crops", "experiments", "results", "how"):
        script = f"import sys; sys.path.insert(0, {str(root)!r})\nimport streamlit as st\nst.session_state['home'] = None\nfrom app.views import {page}\n{page}.render()"
        assert not AppTest.from_string(script, default_timeout=60).run().exception, page
