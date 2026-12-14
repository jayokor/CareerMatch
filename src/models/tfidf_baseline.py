"""TF-IDF and multinomial logistic-regression relevance baseline."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Iterable, Mapping

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.processing.annotations import VALID_RELEVANCE


def _record_text(item: object, *, fitting: bool = False) -> str:
    if isinstance(item, str):
        return item
    if not isinstance(item, Mapping):
        raise TypeError("model inputs must be strings or posting mappings")
    roles = set(item.get("dataset_roles", []))
    if fitting and ("reserved_test" in roles or item.get("reserved_test_held_out")):
        raise ValueError("reserved-test postings cannot be used by the development baseline")
    if fitting and item.get("relevance_approved") is False:
        raise ValueError("model input contains an unapproved relevance annotation")
    title = str(item.get("title") or "")
    description = str(item.get("description_text") or "")
    return f"{title}\n\n{description}".strip()


def _labels_from_records(records: Iterable[object]) -> list[int]:
    labels = []
    for record in records:
        if not isinstance(record, Mapping) or "relevance_0_3" not in record:
            raise ValueError("y is required unless every training record has relevance_0_3")
        raw_label = record["relevance_0_3"]
        try:
            label = int(raw_label)
        except (TypeError, ValueError) as exc:
            raise ValueError("relevance labels must be integers from 0 to 3") from exc
        if (
            isinstance(raw_label, bool)
            or str(label) != str(raw_label)
            or label not in VALID_RELEVANCE
        ):
            raise ValueError("relevance labels must be integers from 0 to 3")
        labels.append(label)
    return labels


class TfidfLogisticRegressionBaseline:
    """Train a vectorizer and logistic regression model on development training rows only."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int | None = 50000,
        random_state: int = 42,
        max_iter: int = 1000,
    ) -> None:
        if not math.isfinite(C) or C <= 0:
            raise ValueError("C must be a positive finite value")
        self.C = float(C)
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.random_state = random_state
        self.max_iter = max_iter
        self.vectorizer_: TfidfVectorizer | None = None
        self.classifier_: LogisticRegression | None = None

    def fit(self, X: Iterable[object], y: Iterable[int] | None = None) -> "TfidfLogisticRegressionBaseline":
        rows = list(X)
        if not rows:
            raise ValueError("training data must not be empty")
        texts = [_record_text(item, fitting=True) for item in rows]
        labels = list(y) if y is not None else _labels_from_records(rows)
        if len(labels) != len(rows):
            raise ValueError("X and y must contain the same number of records")
        checked_labels: list[int] = []
        for value in labels:
            try:
                label = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("relevance labels must be integers from 0 to 3") from exc
            if label not in VALID_RELEVANCE or str(label) != str(value):
                raise ValueError("relevance labels must be integers from 0 to 3")
            checked_labels.append(label)
        if len(set(checked_labels)) < 2:
            raise ValueError("training requires at least two distinct relevance classes")
        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            dtype=np.float64,
        )
        matrix = vectorizer.fit_transform(texts)
        classifier = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        classifier.fit(matrix, checked_labels)
        self.vectorizer_ = vectorizer
        self.classifier_ = classifier
        self.classes_ = np.array([0, 1, 2, 3], dtype=int)
        return self

    def _transform(self, X: Iterable[object]):
        if self.vectorizer_ is None or self.classifier_ is None:
            raise ValueError("model must be fit or loaded before prediction")
        rows = list(X)
        return self.vectorizer_.transform([_record_text(row) for row in rows])

    def predict(self, X: Iterable[object]) -> np.ndarray:
        classifier = self.classifier_
        if classifier is None:
            raise ValueError("model must be fit or loaded before prediction")
        matrix = self._transform(X)
        return classifier.predict(matrix)

    def predict_proba(self, X: Iterable[object]) -> np.ndarray:
        classifier = self.classifier_
        if classifier is None:
            raise ValueError("model must be fit or loaded before prediction")
        matrix = self._transform(X)
        probabilities = classifier.predict_proba(matrix)
        expanded = np.zeros((probabilities.shape[0], 4), dtype=float)
        for source_column, label in enumerate(classifier.classes_):
            expanded[:, int(label)] = probabilities[:, source_column]
        return expanded

    def expected_relevance(self, X: Iterable[object]) -> np.ndarray:
        return self.predict_proba(X) @ np.arange(4, dtype=float)

    def save(self, path: str | Path) -> None:
        if self.vectorizer_ is None or self.classifier_ is None:
            raise ValueError("cannot save an unfitted model")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfLogisticRegressionBaseline":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("saved artifact is not a TfidfLogisticRegressionBaseline")
        return model
