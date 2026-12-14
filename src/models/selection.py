"""Validation-only regularization selection for the TF-IDF baseline."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.evaluation.ranking import ndcg_at_k
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline


def select_c_with_validation(
    train_records: Sequence[dict],
    validation_records: Sequence[dict],
    *,
    c_values: Sequence[float] = (0.1, 1.0, 10.0),
    k: int = 10,
) -> tuple[TfidfLogisticRegressionBaseline, dict]:
    """Fit candidates on training only and select C by validation NDCG@k."""
    if not train_records or not validation_records:
        raise ValueError("both training and validation records are required")
    if not c_values:
        raise ValueError("at least one C candidate is required")
    for collection_name, records in (("train", train_records), ("validation", validation_records)):
        if any(not record.get("relevance_approved") for record in records):
            raise ValueError(f"{collection_name} contains unapproved relevance labels")
        if any(
            "reserved_test" in set(record.get("dataset_roles", []))
            or record.get("reserved_test_held_out")
            for record in records
        ):
            raise ValueError(f"reserved-test records cannot be used for {collection_name} selection")
    relevance = [int(row["relevance_0_3"]) for row in validation_records]
    job_ids = [str(row.get("job_id") or f"row-{i}") for i, row in enumerate(validation_records)]
    results = []
    fitted: list[tuple[float, TfidfLogisticRegressionBaseline, float]] = []
    for candidate in c_values:
        value = float(candidate)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("all C candidates must be positive finite values")
        model = TfidfLogisticRegressionBaseline(C=value).fit(train_records)
        scores = model.expected_relevance(validation_records)
        metric = ndcg_at_k(relevance, scores, k, tie_breakers=job_ids)
        fitted.append((value, model, metric))
        results.append({"C": value, f"validation_ndcg@{k}": metric})
    selected_C, selected_model, best_score = max(
        fitted,
        key=lambda item: (item[2], -item[0]),
    )
    return selected_model, {
        "selection_metric": f"validation_ndcg@{k}",
        "selected_C": selected_C,
        f"selected_validation_ndcg@{k}": best_score,
        "candidates": results,
        "fit_partition": "train",
        "selection_partition": "validation",
        "reserved_test_used": False,
    }
