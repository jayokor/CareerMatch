"""Deterministic graded-relevance ranking metrics for shared candidate pools."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _validate_lengths(relevance: Sequence[int], scores: Sequence[float], k: int) -> None:
    if len(relevance) != len(scores):
        raise ValueError("relevance and scores must have the same length")
    if k <= 0:
        raise ValueError("k must be positive")
    for value in relevance:
        try:
            label = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("relevance values must be integers from 0 to 3") from exc
        if isinstance(value, bool) or str(label) != str(value) or label not in {0, 1, 2, 3}:
            raise ValueError("relevance values must be integers from 0 to 3")
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("ranking scores must be finite")


def rank_indices(
    scores: Sequence[float],
    *,
    tie_breakers: Sequence[str] | None = None,
) -> list[int]:
    """Sort descending by score, then ascending by stable caller-provided identifier."""
    if tie_breakers is not None and len(tie_breakers) != len(scores):
        raise ValueError("tie_breakers and scores must have the same length")
    identifiers = (
        tie_breakers
        if tie_breakers is not None
        else [f"{index:012d}" for index in range(len(scores))]
    )
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), str(identifiers[index])))


def precision_at_k(
    relevance: Sequence[int],
    scores: Sequence[float],
    k: int,
    *,
    tie_breakers: Sequence[str] | None = None,
    relevant_threshold: int = 2,
) -> float:
    """Precision among the top k, treating relevance >= threshold as relevant."""
    _validate_lengths(relevance, scores, k)
    if len(relevance) == 0:
        return 0.0
    order = rank_indices(scores, tie_breakers=tie_breakers)[:k]
    return sum(int(relevance[index]) >= relevant_threshold for index in order) / min(k, len(relevance))


def ndcg_at_k(
    relevance: Sequence[int],
    scores: Sequence[float],
    k: int,
    *,
    tie_breakers: Sequence[str] | None = None,
) -> float:
    """NDCG@k with graded exponential gain and deterministic score ties."""
    _validate_lengths(relevance, scores, k)
    if len(relevance) == 0:
        return 0.0
    order = rank_indices(scores, tie_breakers=tie_breakers)[:k]
    ideal_order = sorted(
        range(len(relevance)),
        key=lambda index: (
            -int(relevance[index]),
            str(tie_breakers[index]) if tie_breakers is not None else f"{index:012d}",
        ),
    )[:k]

    def dcg(indices: Sequence[int]) -> float:
        return sum(
            (2 ** int(relevance[index]) - 1) / math.log2(rank + 2)
            for rank, index in enumerate(indices)
        )

    ideal = dcg(ideal_order)
    return dcg(order) / ideal if ideal else 0.0


def evaluate_ranking(
    relevance: Sequence[int],
    scores: Sequence[float],
    k: int,
    *,
    tie_breakers: Sequence[str] | None = None,
) -> dict[str, float]:
    return {
        f"precision@{k}": precision_at_k(
            relevance, scores, k, tie_breakers=tie_breakers
        ),
        f"ndcg@{k}": ndcg_at_k(relevance, scores, k, tie_breakers=tie_breakers),
    }


def compare_rankers(
    job_ids: Sequence[str],
    relevance: Sequence[int],
    scores_by_ranker: Mapping[str, Sequence[float]],
    k_values: Sequence[int] = (5, 10),
) -> dict[str, dict[str, float]]:
    """Evaluate every scorer on the same ordered candidate pool."""
    if len(job_ids) != len(relevance):
        raise ValueError("job_ids and relevance must describe the same candidate pool")
    results: dict[str, dict[str, float]] = {}
    for name, scores in scores_by_ranker.items():
        if len(scores) != len(job_ids):
            raise ValueError(f"{name} does not score the common candidate pool")
        for k in k_values:
            results.setdefault(name, {}).update(
                evaluate_ranking(relevance, scores, int(k), tie_breakers=job_ids)
            )
    return results


def blend_relevance_scores(
    tfidf_scores: Sequence[float],
    semantic_scores: Sequence[float],
    *,
    semantic_weight: float = 0.5,
) -> list[float]:
    """Blend expected relevance scores on the shared 0..3 scale."""
    if len(tfidf_scores) != len(semantic_scores):
        raise ValueError("hybrid inputs must score the same candidate pool")
    if not math.isfinite(semantic_weight) or not 0.0 <= semantic_weight <= 1.0:
        raise ValueError("semantic_weight must be between 0 and 1")
    result = []
    for tfidf, semantic in zip(tfidf_scores, semantic_scores):
        tfidf_value = float(tfidf)
        semantic_value = float(semantic)
        if not math.isfinite(tfidf_value) or not math.isfinite(semantic_value):
            raise ValueError("hybrid scores must be finite")
        if not 0.0 <= tfidf_value <= 3.0 or not 0.0 <= semantic_value <= 3.0:
            raise ValueError("hybrid inputs must use the 0..3 expected relevance scale")
        result.append(
            (1.0 - semantic_weight) * tfidf_value
            + semantic_weight * semantic_value
        )
    return result


def eligibility_aware_ranking_metrics(
    job_ids: Sequence[str],
    relevance: Sequence[int],
    gold_eligibility: Sequence[str],
    predicted_eligibility: Sequence[str],
    scores_by_ranker: Mapping[str, Sequence[float]],
    k_values: Sequence[int] = (5, 10),
) -> dict:
    """Compare rankers on a shared predicted-policy pool; gold eligibility is metric-only."""
    size = len(job_ids)
    if not (
        len(relevance)
        == len(gold_eligibility)
        == len(predicted_eligibility)
        == size
    ):
        raise ValueError("IDs, labels, eligibility statuses, and scores must align")
    valid_statuses = {"eligible", "uncertain", "ineligible"}
    if any(status not in valid_statuses for status in gold_eligibility):
        raise ValueError("gold eligibility must contain known statuses")
    if any(status not in valid_statuses for status in predicted_eligibility):
        raise ValueError("predicted eligibility must contain known statuses")
    if not scores_by_ranker:
        raise ValueError("at least one ranker is required")
    if any(not str(job_id) for job_id in job_ids) or len(set(job_ids)) != size:
        raise ValueError("job IDs must be unique and nonempty")
    for name, scores in scores_by_ranker.items():
        if len(scores) != size:
            raise ValueError(f"{name} does not score the common candidate pool")
        _validate_lengths(relevance, scores, max((int(k) for k in k_values), default=1))

    retained = [
        index for index, status in enumerate(predicted_eligibility)
        if status != "ineligible"
    ]
    retained_ids = [str(job_ids[index]) for index in retained]
    retained_relevance = [int(relevance[index]) for index in retained]
    retained_gold = [gold_eligibility[index] for index in retained]
    report: dict = {
        "candidate_pool": {
            "full_validation_count": size,
            "retained_after_predicted_eligibility": len(retained),
            "coverage": len(retained) / size if size else 0.0,
            "predicted_eligibility_policy": "exclude ineligible; retain eligible and uncertain",
            "gold_eligibility_used_for_filtering": False,
        },
        "rankers": {},
        "gold_eligibility_used_for_filtering_or_features": False,
        "utility_precision_denominator": "fixed K; missing recommendation slots count as not useful",
    }
    for name, scores in scores_by_ranker.items():
        filtered_scores = [float(scores[index]) for index in retained]
        rank_metrics = {}
        order = rank_indices(filtered_scores, tie_breakers=retained_ids)
        for raw_k in k_values:
            k = int(raw_k)
            if k <= 0:
                raise ValueError("k values must be positive")
            rank_metrics.update(
                evaluate_ranking(
                    retained_relevance,
                    filtered_scores,
                    k,
                    tie_breakers=retained_ids,
                )
            )
            top = order[:k]
            strict_useful = sum(
                retained_relevance[index] >= 2
                and retained_gold[index] == "eligible"
                for index in top
            )
            uncertain_inclusive = sum(
                retained_relevance[index] >= 2
                and retained_gold[index] in {"eligible", "uncertain"}
                for index in top
            )
            rank_metrics[f"strict_useful_precision@{k}"] = strict_useful / k
            rank_metrics[f"uncertain_inclusive_useful_precision@{k}"] = (
                uncertain_inclusive / k
            )
            rank_metrics[f"recommendation_shortfall@{k}"] = max(0, k - len(retained))
        report["rankers"][name] = rank_metrics
    return report


def classification_regression_metrics(
    relevance: Sequence[int],
    predicted_labels: Sequence[int],
    expected_relevance: Sequence[float],
) -> dict[str, float]:
    """Optional label and expected-score metrics; does not perform any model selection."""
    if not (len(relevance) == len(predicted_labels) == len(expected_relevance)):
        raise ValueError("all metric inputs must have the same length")
    if len(relevance) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "mae": 0.0, "rmse": 0.0}
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

    return {
        "accuracy": float(accuracy_score(relevance, predicted_labels)),
        "macro_f1": float(
            f1_score(
                relevance,
                predicted_labels,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),
        "mae": float(mean_absolute_error(relevance, expected_relevance)),
        "rmse": float(math.sqrt(mean_squared_error(relevance, expected_relevance))),
    }
