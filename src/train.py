"""Tune, train and track the whole project.

    python -m src.train                 # 40 Optuna trials, about 5 to 10 minutes on a laptop CPU
    python -m src.train --trials 5      # quick check
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000

What happens, in order:
  1. Split 2,200 rows into 1,760 training and 440 test rows.
  2. Score two baselines with 5-fold cross-validation (one MLflow run each).
  3. Optuna searches the network's settings with the same 5 folds (one nested run per trial).
  4. Retrain the best settings on all training rows, calibrate, and score ONCE on the test rows.
  5. Log the final model to MLflow, register it, load it back and check that it gives the same answers.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")     # no error if git isn't on the PATH
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.models import infer_signature
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from src import engine
from src.baselines import BASELINES
from src.config import (CV_FOLDS, EXPERIMENT, FEATURES, MLFLOW_ARTIFACTS, MLFLOW_URI, MODEL_PATH, MODELS_DIR,
                        REGISTERED_MODEL, RESULTS_DIR, SCORE_MISSING, SEED, TARGET, TEST_MISSING)
from src.data import hide_values, load_clean, split

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("alembic").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def as_metrics(result: dict, prefix: str) -> dict:
    """{2: {"f1_macro": .96}} -> {"cv_f1_missing_2": .96}"""
    return {f"{prefix}_{name.replace('_macro', '')}_missing_{k}": v
            for k, r in result.items() for name, v in r.items()}


def mean_f1(result: dict) -> float:
    """The one number being tuned: macro F1 averaged over 0, 1, 2 and 3 hidden values."""
    return float(np.mean([result[k]["f1_macro"] for k in SCORE_MISSING]))


def average(results: list[dict]) -> dict:
    return {k: {m: float(np.mean([r[k][m] for r in results])) for m in results[0][k]} for k in results[0]}


def log_curve(run_id: str, history):
    """Send a whole loss curve to MLflow in one request."""
    now = int(time.time() * 1000)
    points = [Metric(name, value, now, epoch) for epoch, tr, va in history
              for name, value in (("train_loss", tr), ("val_loss", va)) if value == value]
    MlflowClient().log_batch(run_id, metrics=points)


# ---------------------------------------------------------------- step 2: baselines
def run_baselines(X, y, folds) -> list[dict]:
    rows = []
    for name, (build, label) in BASELINES.items():
        with mlflow.start_run(run_name=f"baseline-{name}"):
            result = average([engine.score_with_missing(build(X[a], y[a]), X[b], y[b], SCORE_MISSING)
                              for a, b in folds])
            mlflow.set_tags({"stage": "baseline", "description": label})
            mlflow.log_params({"model": name, "cv_folds": CV_FOLDS})
            mlflow.log_metrics({"cv_score": mean_f1(result), **as_metrics(result, "cv")})
        rows.append({"key": name, "model": label, "cv_score": mean_f1(result)})
        print(f"  baseline  {name:26s} CV score {mean_f1(result):.4f}")
    return rows


# ---------------------------------------------------------------- step 3: Optuna
def suggest(trial: optuna.Trial) -> dict:
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "width": trial.suggest_categorical("width", [64, 128, 256]),
        "n_bins": trial.suggest_categorical("n_bins", [8, 16, 32]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "hide_rate": trial.suggest_float("hide_rate", 0.0, 0.6),
        "lr": trial.suggest_float("lr", 5e-4, 2e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128]),
    }


def make_objective(X, y, folds, rows: list, curves: list, n_trials: int):
    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        t0, results = time.time(), []
        with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True) as run:
            mlflow.log_params({**params, "epochs": engine.EPOCHS})
            mlflow.set_tag("stage", "tuning")
            state = "complete"
            for i, (a, b) in enumerate(folds):
                model, history = engine.fit(X[a], y[a], params, X[b], y[b], seed=SEED + i)
                if i == 0:                      # one curve per trial is enough to spot overfitting
                    log_curve(run.info.run_id, history)
                    curves.extend({"trial": trial.number, "epoch": e, "train_loss": tr, "val_loss": va}
                               for e, tr, va in history)
                results.append(engine.score_with_missing(
                    lambda Z: engine.predict_proba(model, Z), X[b], y[b], SCORE_MISSING))
                # Tell Optuna this fold's score. Its Wilcoxon pruner compares fold by fold with the
                # best trial and stops this one once it is losing consistently.
                fold_score = mean_f1(results[-1])
                trial.report(fold_score, step=i)
                mlflow.log_metric("fold_score", fold_score, step=i + 1)
                if trial.should_prune():
                    state = "stopped early"
                    break
            result = average(results)
            score = mean_f1(result)
            seconds = time.time() - t0
            # A pruned trial saw fewer folds, so its score isn't logged under the comparable name.
            if state == "complete":
                mlflow.log_metrics({"cv_score": score, **as_metrics(result, "cv")})
            mlflow.log_metric("seconds", seconds)
            mlflow.set_tag("trial_state", state)
            rows.append({"trial": trial.number, "state": state, "score": score, "folds": len(results),
                         "seconds": round(seconds, 1), "run_id": run.info.run_id, **params,
                         **{f"f1_missing_{k}": result[k]["f1_macro"] for k in SCORE_MISSING}})
        print(f"  trial {trial.number + 1:2d}/{n_trials}  {score:.4f}  {state:13s} {seconds:4.0f}s")
        if state != "complete":
            raise optuna.TrialPruned()
        return score
    return objective


# ---------------------------------------------------------------- step 4: figures for MLflow
def save_figures(folder, cm, classes, table, history):
    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(np.where(cm > 0, cm, np.nan), cmap="Greens", vmin=0, vmax=20)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 10 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=90); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title("Test set, all values known")
    fig.tight_layout(); fig.savefig(folder / "confusion_matrix.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in table.groupby("model", sort=False):
        ax.plot(d.missing, d.f1_macro, marker="o", label=name)
    ax.set_xlabel("values missing (of 7)"); ax.set_ylabel("test macro F1"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(folder / "missing_values.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h[0] for h in history], [h[1] for h in history])
    ax.set_xlabel("epoch"); ax.set_ylabel("training loss"); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(folder / "training_loss.png", dpi=110); plt.close(fig)


def main(n_trials: int):
    started = time.time()
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)

    # ---- step 1
    train, test = split(load_clean())
    classes = sorted(train[TARGET].unique())
    to_id = {c: i for i, c in enumerate(classes)}
    X, y = train[FEATURES].to_numpy(float), train[TARGET].map(to_id).to_numpy()
    X_test, y_test = test[FEATURES].to_numpy(float), test[TARGET].map(to_id).to_numpy()
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(X, y))
    print(f"{len(train)} training rows, {len(test)} test rows, {len(classes)} crops\n")

    # ---- step 2
    baseline_rows = run_baselines(X, y, folds)

    # ---- step 3
    trials, curves = [], []
    with mlflow.start_run(run_name="optuna-search") as parent:
        mlflow.set_tag("stage", "tuning")
        mlflow.log_params({"n_trials": n_trials, "sampler": "TPE", "pruner": "Wilcoxon", "cv_folds": CV_FOLDS,
                           "score": "mean macro F1 with 0, 1, 2, 3 values hidden"})
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                    pruner=optuna.pruners.WilcoxonPruner(p_threshold=0.2, n_startup_steps=2))
        study.optimize(make_objective(X, y, folds, trials, curves, n_trials), n_trials=n_trials)
        best = study.best_params
        mlflow.log_metric("best_cv_score", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
    print(f"\n  best: trial {study.best_trial.number}, CV score {study.best_value:.4f}\n  {best}\n")

    # ---- step 4
    with mlflow.start_run(run_name="final-model") as run:
        mlflow.set_tag("stage", "final")
        mlflow.log_input(mlflow.data.from_pandas(train, source="data/Crop_recommendation.csv", targets=TARGET,
                                                 name="crop-recommendation-train"), context="training")
        # Calibration needs predictions on rows the model didn't train on. Out-of-fold ones do that.
        oof, oof_y = [], []
        for i, (a, b) in enumerate(folds):
            m, _ = engine.fit(X[a], y[a], best, seed=SEED + i)
            for k in SCORE_MISSING:
                oof.append(engine.logits(m, hide_values(X[b], k, seed=k))); oof_y.append(y[b])
        temperature = engine.fit_temperature(torch.cat(oof), np.concatenate(oof_y))

        model, history = engine.fit(X, y, best, seed=SEED)
        model.temperature.fill_(temperature)
        log_curve(run.info.run_id, history)

        # The test set is used here for the first and only time.
        def net(Z):
            return engine.predict_proba(model, Z)
        contenders = {"CropNet (PyTorch)": net} | {label: build(X, y) for build, label in BASELINES.values()}
        rows = []
        for name, predict in contenders.items():
            for k, s in engine.score_with_missing(predict, X_test, y_test, TEST_MISSING, repeats=10, seed=7).items():
                rows.append({"model": name, "missing": k, **s})
        table = pd.DataFrame(rows)
        table.to_csv(RESULTS_DIR / "missing_values.csv", index=False)
        ours = table[table.model == "CropNet (PyTorch)"].set_index("missing")

        proba = net(X_test)
        pred = proba.argmax(1)
        # Calibration is checked with 0 to 3 values hidden, the situation the app is used in.
        mixed = np.concatenate([net(hide_values(X_test, k, 900 + k)) for k in SCORE_MISSING])
        mixed_y = np.tile(y_test, len(SCORE_MISSING))
        ece = engine.calibration_error(mixed_y, mixed)

        mlflow.log_params({**best, "epochs": engine.EPOCHS,
                           "n_weights": sum(p.numel() for p in model.parameters())})
        mlflow.log_metrics({"cv_score": study.best_value, "temperature": temperature, "test_calibration_error": ece,
                            "test_accuracy": ours.accuracy[0], "test_f1": ours.f1_macro[0],
                            "test_wrong": int((pred != y_test).sum()),
                            **{f"test_f1_missing_{k}": ours.f1_macro[k] for k in TEST_MISSING[1:]}})

        # ---- files for the web app
        cm = confusion_matrix(y_test, pred, labels=range(len(classes)))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(RESULTS_DIR / "confusion_matrix.csv")
        pd.DataFrame(classification_report(y_test, pred, target_names=classes, output_dict=True)).T.iloc[:22] \
            .rename_axis("crop").reset_index().to_csv(RESULTS_DIR / "per_crop.csv", index=False)
        wrong = test.assign(predicted=[classes[i] for i in pred], confidence=proba.max(1))
        wrong[wrong.crop != wrong.predicted].to_csv(RESULTS_DIR / "mistakes.csv", index=False)
        conf, ok = mixed.max(1), mixed.argmax(1) == mixed_y
        b = np.minimum((conf * 10).astype(int), 9)
        pd.DataFrame({"confidence": conf, "correct": ok, "bin": b}).groupby("bin") \
            .agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"), n=("correct", "size")) \
            .reset_index().to_csv(RESULTS_DIR / "calibration.csv", index=False)
        q = train.groupby(TARGET)[FEATURES].quantile(np.linspace(0, 1, 9))     # min, ..., median, ..., max
        q.rename_axis(["crop", "quantile"]).round(3).reset_index().to_csv(RESULTS_DIR / "crop_ranges.csv", index=False)
        pd.DataFrame(trials).to_csv(RESULTS_DIR / "trials.csv", index=False)
        pd.DataFrame(curves).round(5).to_csv(RESULTS_DIR / "loss_curves.csv", index=False)
        importance = optuna.importance.get_param_importances(study) if len(study.get_trials(
            states=[optuna.trial.TrialState.COMPLETE])) > 3 else {}
        summary = {
            "classes": classes, "params": best, "temperature": temperature, "calibration_error": ece,
            "best_trial": study.best_trial.number, "cv_score": study.best_value, "n_trials": n_trials,
            "baselines_cv": baseline_rows, "test_accuracy": ours.accuracy[0], "test_f1": ours.f1_macro[0],
            "test_wrong": int((pred != y_test).sum()), "n_train": len(train), "n_test": len(test),
            "n_weights": sum(p.numel() for p in model.parameters()), "epochs": engine.EPOCHS,
            "param_importance": importance, "run_id": run.info.run_id,
            "versions": {"torch": torch.__version__, "mlflow": mlflow.__version__, "optuna": optuna.__version__}}
        (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        torch.save({"state_dict": model.state_dict(), "params": best, "classes": classes}, MODEL_PATH)

        figures = MLFLOW_ARTIFACTS / "_figures"
        save_figures(figures, cm, classes, table, history)
        mlflow.log_artifacts(str(figures), "figures")
        for name in ("summary.json", "trials.csv", "missing_values.csv", "confusion_matrix.csv"):
            mlflow.log_artifact(str(RESULTS_DIR / name), "results")
        mlflow.log_dict(dict(enumerate(classes)), "crop_names.json")     # output column -> crop

        # ---- step 5
        example = X_test[:3].astype(np.float32)
        info = mlflow.pytorch.log_model(model, name="model", registered_model_name=REGISTERED_MODEL,
                                        signature=infer_signature(example, engine.logits(model, example).numpy()),
                                        input_example=example)
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL, "champion", info.registered_model_version)
    loaded = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@champion")
    from_mlflow = np.asarray(loaded.predict(X_test.astype(np.float32)))
    assert np.allclose(from_mlflow, engine.logits(model, X_test).numpy(), atol=1e-3), "MLflow copy differs"

    print(table.pivot(index="missing", columns="model", values="f1_macro")[list(contenders)].round(3).to_string())
    print(f"\nTest accuracy {ours.accuracy[0]:.4f} ({(pred != y_test).sum()} wrong of {len(test)}), "
          f"calibration error {ece:.3f}, temperature {temperature:.2f}")
    print(f"Final model registered in MLflow as {REGISTERED_MODEL} v{info.registered_model_version} (@champion) "
          f"and loaded back with identical predictions.")
    print(f"Done in {(time.time() - started) / 60:.1f} min. See the runs with:\n"
          "  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=40)
    main(parser.parse_args().trials)
