"""Small validation-selected regressor over frozen semantic matching features."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.evaluation.ranking import ndcg_at_k
from src.features.semantic_embeddings import build_semantic_features


class SemanticMLPBaseline:
    """Scale on training rows only and regress approved relevance onto [0, 3]."""

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (16,),
        alpha: float = 0.01,
        max_iter: int = 500,
        random_state: int = 42,
        solver: str = "adam",
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.solver = solver
        self.scaler_: StandardScaler | None = None
        self.regressor_: MLPRegressor | None = None
        self.encoder_metadata_: dict | None = None
        self.experiment_metadata_: dict | None = None

    def fit(self, features: np.ndarray, relevance: Sequence[int]) -> "SemanticMLPBaseline":
        X = np.asarray(features, dtype=float)
        y = np.asarray(relevance, dtype=float)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("training features and relevance must be nonempty and aligned")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("training inputs must be finite")
        if np.any((y < 0) | (y > 3)):
            raise ValueError("relevance labels must be between 0 and 3")
        scaler = StandardScaler()
        scaled = scaler.fit_transform(X)
        regressor = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver=self.solver,
            alpha=self.alpha,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=False,
        )
        regressor.fit(scaled, y)
        self.scaler_ = scaler
        self.regressor_ = regressor
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.scaler_ is None or self.regressor_ is None:
            raise ValueError("model must be fit or loaded before prediction")
        X = np.asarray(features, dtype=float)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("prediction features must be a finite two-dimensional array")
        return np.clip(self.regressor_.predict(self.scaler_.transform(X)), 0.0, 3.0)

    def save(self, path: str | Path) -> None:
        if self.scaler_ is None or self.regressor_ is None:
            raise ValueError("cannot save an unfitted model")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, path: str | Path) -> "SemanticMLPBaseline":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("saved artifact is not a SemanticMLPBaseline")
        return model


def select_semantic_mlp(
    train_vectors: np.ndarray,
    train_relevance: Sequence[int],
    validation_vectors: np.ndarray,
    validation_relevance: Sequence[int],
    candidate_vector: np.ndarray,
    validation_job_ids: Sequence[str],
    *,
    configurations: Sequence[tuple[tuple[int, ...], float]] = (
        ((8,), 0.1),
        ((16,), 0.1),
        ((16,), 1.0),
    ),
    k: int = 10,
) -> tuple[SemanticMLPBaseline, dict]:
    """Select a tiny MLP by validation NDCG@k, breaking ties by validation MSE."""
    if not configurations:
        raise ValueError("at least one MLP configuration is required")
    if len(validation_vectors) != len(validation_relevance) or len(validation_job_ids) != len(validation_relevance):
        raise ValueError("validation vectors, labels, and IDs must align")
    train_features = build_semantic_features(train_vectors, candidate_vector)
    validation_features = build_semantic_features(validation_vectors, candidate_vector)
    fitted = []
    reports = []
    for hidden, alpha in configurations:
        model = SemanticMLPBaseline(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            max_iter=500,
            random_state=42,
        ).fit(train_features, train_relevance)
        train_predictions = model.predict(train_features)
        validation_predictions = model.predict(validation_features)
        train_loss = float(mean_squared_error(train_relevance, train_predictions))
        validation_loss = float(mean_squared_error(validation_relevance, validation_predictions))
        ndcg = ndcg_at_k(
            validation_relevance,
            validation_predictions,
            k,
            tie_breakers=validation_job_ids,
        )
        report = {
            "hidden_layer_sizes": list(hidden),
            "alpha": alpha,
            "train_mse": train_loss,
            "validation_mse": validation_loss,
            f"validation_ndcg@{k}": ndcg,
            "iterations": int(model.regressor_.n_iter_),
        }
        fitted.append((ndcg, validation_loss, model))
        reports.append(report)
    ndcg, validation_loss, selected = max(
        fitted,
        key=lambda item: (item[0], -item[1], tuple(-x for x in item[2].hidden_layer_sizes), -item[2].alpha),
    )
    return selected, {
        "selection_partition": "validation",
        "fit_partition": "train",
        "reserved_test_used": False,
        "selected_validation_ndcg": ndcg,
        "selected_validation_mse": validation_loss,
        "configurations": reports,
    }


def select_feature_mlp(
    train_features: np.ndarray,
    train_relevance: Sequence[int],
    validation_features: np.ndarray,
    validation_relevance: Sequence[int],
    validation_job_ids: Sequence[str],
    *,
    solver: str = "lbfgs",
    configurations: Sequence[tuple[tuple[int, ...], float]] = (
        ((4,), 0.1),
        ((4,), 1.0),
        ((8,), 1.0),
        ((4,), 10.0),
    ),
) -> tuple[SemanticMLPBaseline, dict]:
    """Select a compact-feature MLP using only train fit and validation metrics."""
    if not configurations:
        raise ValueError("at least one MLP configuration is required")
    train_X = np.asarray(train_features, dtype=float)
    validation_X = np.asarray(validation_features, dtype=float)
    if train_X.ndim != 2 or validation_X.ndim != 2:
        raise ValueError("train and validation features must be two-dimensional")
    if train_X.shape[1] != validation_X.shape[1]:
        raise ValueError("train and validation feature dimensions must match")
    if len(train_X) != len(train_relevance):
        raise ValueError("training features and relevance must align")
    if not (
        len(validation_X) == len(validation_relevance) == len(validation_job_ids)
    ):
        raise ValueError("validation features, labels, and IDs must align")
    from src.evaluation.ranking import evaluate_ranking

    fitted = []
    reports = []
    for hidden, alpha in configurations:
        model = SemanticMLPBaseline(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            max_iter=2000,
            random_state=42,
            solver=solver,
        ).fit(train_X, train_relevance)
        train_predictions = model.predict(train_X)
        validation_predictions = model.predict(validation_X)
        ranking_at_10 = evaluate_ranking(
            validation_relevance,
            validation_predictions,
            10,
            tie_breakers=validation_job_ids,
        )
        ranking_at_5 = evaluate_ranking(
            validation_relevance,
            validation_predictions,
            5,
            tie_breakers=validation_job_ids,
        )
        ndcg_at_5 = ranking_at_5["ndcg@5"]
        parameters = sum(
            coefficient.size for coefficient in model.regressor_.coefs_
        ) + sum(intercept.size for intercept in model.regressor_.intercepts_)
        report = {
            "hidden_layer_sizes": list(hidden),
            "alpha": alpha,
            "solver": solver,
            "max_iter": model.max_iter,
            "input_dimensions": int(train_X.shape[1]),
            "parameter_count": int(parameters),
            "train_mse": float(mean_squared_error(train_relevance, train_predictions)),
            "validation_mse": float(mean_squared_error(validation_relevance, validation_predictions)),
            "validation_ndcg@5": float(ndcg_at_5),
            "validation_ndcg@10": float(ranking_at_10["ndcg@10"]),
            "validation_precision@5": float(ranking_at_5["precision@5"]),
            "validation_precision@10": float(ranking_at_10["precision@10"]),
            "iterations": int(model.regressor_.n_iter_),
            "converged_before_max_iter": bool(model.regressor_.n_iter_ < model.max_iter),
        }
        fitted.append((report["validation_ndcg@10"], report["validation_mse"], model))
        reports.append(report)
    selected_ndcg, selected_mse, selected = max(
        fitted,
        key=lambda item: (
            item[0],
            -item[1],
            tuple(-size for size in item[2].hidden_layer_sizes),
            -item[2].alpha,
        ),
    )
    return selected, {
        "selection_partition": "validation",
        "fit_partition": "train",
        "reserved_test_used": False,
        "selection_metric": "validation NDCG@10, ties broken by lower validation MSE",
        "selected_validation_ndcg@10": selected_ndcg,
        "selected_validation_mse": selected_mse,
        "selected_configuration": {
            "hidden_layer_sizes": list(selected.hidden_layer_sizes),
            "alpha": selected.alpha,
            "solver": selected.solver,
            "input_dimensions": int(train_X.shape[1]),
        },
        "configurations": reports,
    }
