"""Leakage-checked evaluation helpers for a separately authorized reserved test."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

from src.evaluation.ranking import (
    compare_rankers,
    rank_indices,
)
from src.processing.annotations import assert_partitions_disjoint


def evaluate_frozen_test_predictions(
    train: list[dict],
    validation: list[dict],
    test: list[dict],
    scores_by_ranker: Mapping[str, Sequence[float]],
    predicted_eligibility: Sequence[str],
    *,
    supplemental_validation: list[dict] | None = None,
    k_values: Sequence[int] = (5, 10),
) -> dict:
    """Validate partition separation and summarize already-computed test predictions."""
    if not test:
        raise ValueError("final evaluation requires approved reserved-test annotations")
    development = {"train": train, "validation": validation}
    if supplemental_validation is not None:
        development["supplemental_validation"] = supplemental_validation
    development["test"] = test
    assert_partitions_disjoint(development)
    if any("reserved_test" not in set(row.get("dataset_roles", [])) for row in test):
        raise ValueError("final evaluation accepts reserved-test rows only")
    development_rows = train + validation + (supplemental_validation or [])
    if any("reserved_test" in set(row.get("dataset_roles", [])) for row in development_rows):
        raise ValueError("development partitions must not contain reserved-test rows")
    if len(predicted_eligibility) != len(test):
        raise ValueError("eligibility predictions must align with reserved-test rows")
    job_ids = [str(row["job_id"]) for row in test]
    relevance = [int(row["relevance_0_3"]) for row in test]
    full_pool_metrics = compare_rankers(
        job_ids,
        relevance,
        scores_by_ranker,
        k_values=k_values,
    )
    valid_statuses = {"eligible", "uncertain", "ineligible"}
    if any(str(status) not in valid_statuses for status in predicted_eligibility):
        raise ValueError("predicted eligibility must use eligible, uncertain, or ineligible")
    if any(len(scores) != len(test) for scores in scores_by_ranker.values()):
        raise ValueError("every ranker must score the full reserved-test pool")

    gold_indices = [
        index for index, row in enumerate(test)
        if row.get("eligibility_approved", True)
        and str(row.get("eligibility_status") or "") in valid_statuses
    ]
    confusion = {gold: {predicted: 0 for predicted in sorted(valid_statuses)} for gold in sorted(valid_statuses)}
    for index in gold_indices:
        gold = str(test[index]["eligibility_status"])
        predicted = str(predicted_eligibility[index])
        confusion[gold][predicted] += 1
    gold_ineligible = sum(
        str(test[index]["eligibility_status"]) == "ineligible"
        for index in gold_indices
    )
    gold_eligible = sum(
        str(test[index]["eligibility_status"]) == "eligible"
        for index in gold_indices
    )
    ineligible_correct = confusion["ineligible"]["ineligible"]
    false_rejections = confusion["eligible"]["ineligible"]

    retained_indices = [
        index for index, status in enumerate(predicted_eligibility)
        if status != "ineligible"
    ]
    retained_ids = [job_ids[index] for index in retained_indices]
    retained_relevance = [relevance[index] for index in retained_indices]
    retained_scores = {
        name: [float(scores[index]) for index in retained_indices]
        for name, scores in scores_by_ranker.items()
    }
    policy_ranking = compare_rankers(
        retained_ids,
        retained_relevance,
        retained_scores,
        k_values=k_values,
    )
    approved_retained = [index for index in retained_indices if index in set(gold_indices)]
    utility_metrics: dict[str, dict[str, float | int]] = {}
    for name, scores in scores_by_ranker.items():
        local_order = rank_indices(
            [float(scores[index]) for index in approved_retained],
            tie_breakers=[job_ids[index] for index in approved_retained],
        )
        ordered_indices = [approved_retained[index] for index in local_order]
        metrics: dict[str, float | int] = {}
        for raw_k in k_values:
            k = int(raw_k)
            if k <= 0:
                raise ValueError("k values must be positive")
            top = ordered_indices[:k]
            strict = sum(
                relevance[index] >= 2
                and str(test[index]["eligibility_status"]) == "eligible"
                for index in top
            )
            uncertain_inclusive = sum(
                relevance[index] >= 2
                and str(test[index]["eligibility_status"]) in {"eligible", "uncertain"}
                for index in top
            )
            metrics[f"strict_useful_precision@{k}"] = strict / k
            metrics[f"uncertain_inclusive_useful_precision@{k}"] = uncertain_inclusive / k
            metrics[f"recommendation_shortfall@{k}"] = max(0, k - len(retained_indices))
        utility_metrics[name] = metrics
    return {
        "test_count": len(test),
        "partition_disjointness_checked": [
            "job_id",
            "split_group_id",
            "canonical_url",
            "description_sha256",
        ],
        "full_pool_relevance": {
            "candidate_pool_count": len(test),
            "relevance_threshold_for_precision": 2,
            "rankers": full_pool_metrics,
        },
        "eligibility_policy": {
            "predicted_policy": "exclude predicted ineligible; retain eligible and uncertain",
            "predicted_status_counts": {
                status: sum(str(value) == status for value in predicted_eligibility)
                for status in ("eligible", "uncertain", "ineligible")
            },
            "candidate_pool": {
                "full_count": len(test),
                "retained_count": len(retained_indices),
                "coverage": len(retained_indices) / len(test),
                "gold_eligibility_approved_count": len(gold_indices),
                "gold_eligibility_coverage": len(gold_indices) / len(test),
                "utility_metric_pool": "predicted-policy retained rows with approved gold eligibility",
            },
            "policy_relevance_rankers": policy_ranking,
            "useful_precision_rankers": utility_metrics,
            "gold_eligibility_confusion_matrix": confusion,
            "gold_eligibility_agreement": (
                sum(
                    confusion[status][status]
                    for status in valid_statuses
                ) / len(gold_indices)
                if gold_indices else None
            ),
            "gold_ineligible_recall": (
                ineligible_correct / gold_ineligible if gold_ineligible else None
            ),
            "false_rejection_rate_of_gold_eligible": (
                false_rejections / gold_eligible if gold_eligible else None
            ),
            "gold_eligibility_used_for_inference_or_filtering": False,
        },
        "fit_or_model_selection_performed": False,
        "gold_eligibility_used_for_filtering_or_features": False,
        "reserved_test_used": True,
    }


def write_final_evaluation_outputs(
    test: list[dict],
    scores_by_ranker: Mapping[str, Sequence[float]],
    predicted_eligibility: Sequence[str],
    report: dict,
    output_dir: str | Path,
) -> None:
    """Write local prediction, comparison, and error-analysis artifacts once."""
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite final evaluation output directory: {target}")
    if len(predicted_eligibility) != len(test):
        raise ValueError("eligibility predictions must align with test records")
    if any(len(scores) != len(test) for scores in scores_by_ranker.values()):
        raise ValueError("every ranker must score the full test candidate pool")

    target.mkdir(parents=True)
    retained_indices = [
        index for index, status in enumerate(predicted_eligibility)
        if status != "ineligible"
    ]
    rank_by_model: dict[str, dict[int, int | None]] = {}
    for name, scores in scores_by_ranker.items():
        order = rank_indices(
            [scores[index] for index in retained_indices],
            tie_breakers=[str(test[index]["job_id"]) for index in retained_indices],
        )
        rank_by_model[name] = {index: None for index in range(len(test))}
        for rank, local_index in enumerate(order):
            rank_by_model[name][retained_indices[local_index]] = rank + 1

    prediction_path = target / "predictions.csv"
    fields = [
        "job_id",
        "split_group_id",
        "canonical_url",
        "description_sha256",
        "gold_relevance_0_3",
        "gold_eligibility",
        "predicted_eligibility",
        *[f"{name}_score" for name in scores_by_ranker],
        *[f"{name}_rank" for name in scores_by_ranker],
    ]
    with prediction_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(test):
            output = {
                "job_id": row["job_id"],
                "split_group_id": row["split_group_id"],
                "canonical_url": row.get("canonical_url") or row.get("url") or "",
                "description_sha256": row["description_sha256"],
                "gold_relevance_0_3": row["relevance_0_3"],
                "gold_eligibility": row["eligibility_status"],
                "predicted_eligibility": predicted_eligibility[index],
            }
            for name, scores in scores_by_ranker.items():
                output[f"{name}_score"] = float(scores[index])
                output[f"{name}_rank"] = rank_by_model[name][index]
            writer.writerow(output)

    comparison_path = target / "comparison.csv"
    with comparison_path.open("x", encoding="utf-8", newline="") as stream:
        fieldnames = ["ranker"] + sorted({
            metric
            for values in report["full_pool_relevance"]["rankers"].values()
            for metric in values
        })
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for name, metrics in report["full_pool_relevance"]["rankers"].items():
            writer.writerow({"ranker": name, **metrics})

    policy_path = target / "eligibility_policy_comparison.csv"
    with policy_path.open("x", encoding="utf-8", newline="") as stream:
        rows = []
        for group, key in (
            ("retained_pool_relevance", "policy_relevance_rankers"),
            ("useful_precision", "useful_precision_rankers"),
        ):
            for name, metrics in report["eligibility_policy"][key].items():
                rows.append({"metric_group": group, "ranker": name, **metrics})
        fieldnames = ["metric_group", "ranker"] + sorted({
            metric for row in rows for metric in row if metric not in {"metric_group", "ranker"}
        })
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    error_rows = []
    for index, row in enumerate(test):
        predicted = predicted_eligibility[index]
        gold = str(row["eligibility_status"])
        if predicted != gold or any(
            rank_by_model[name][index] is not None
            and rank_by_model[name][index] <= 10
            and int(row["relevance_0_3"]) < 2
            for name in scores_by_ranker
        ):
            error_rows.append({
                "job_id": row["job_id"],
                "gold_relevance_0_3": int(row["relevance_0_3"]),
                "gold_eligibility": gold,
                "predicted_eligibility": predicted,
                "ranker_scores": {
                    name: float(scores[index]) for name, scores in scores_by_ranker.items()
                },
                "ranker_ranks": {
                    name: rank_by_model[name][index] for name in scores_by_ranker
                },
            })
    (target / "error_analysis.json").write_text(
        json.dumps(error_rows, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (target / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(report["full_pool_relevance"]["rankers"])
    x_values = list(range(len(names)))
    width = 0.18
    available_metrics = set(report["full_pool_relevance"]["rankers"][names[0]])
    evaluated_k = sorted({
        int(metric.rsplit("@", 1)[1])
        for metric in available_metrics
        if metric.startswith(("ndcg@", "precision@"))
    })
    metric_names = [
        metric
        for k in evaluated_k
        for metric in (f"ndcg@{k}", f"precision@{k}")
        if metric in available_metrics
    ]
    figure, axis = plt.subplots(figsize=(max(8, len(names) * 2), 5))
    for offset, metric in enumerate(metric_names):
        values = [
            report["full_pool_relevance"]["rankers"][name][metric]
            for name in names
        ]
        axis.bar(
            [x + (offset - (len(metric_names) - 1) / 2) * width for x in x_values],
            values,
            width,
            label=metric,
        )
    axis.set_xticks(x_values, names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Reserved-test full-pool relevance comparison")
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(target / "comparison.png", dpi=150)
    plt.close(figure)

    utility_names = list(report["eligibility_policy"]["useful_precision_rankers"])
    utility_metrics = [
        metric
        for metric in report["eligibility_policy"]["useful_precision_rankers"][utility_names[0]]
        if metric.startswith(("strict_useful_precision@", "uncertain_inclusive_useful_precision@"))
    ] if utility_names else []
    figure, axis = plt.subplots(figsize=(max(8, len(utility_names) * 2), 5))
    for offset, metric in enumerate(utility_metrics):
        values = [
            report["eligibility_policy"]["useful_precision_rankers"][name][metric]
            for name in utility_names
        ]
        axis.bar(
            [x + (offset - (len(utility_metrics) - 1) / 2) * width for x in range(len(utility_names))],
            values,
            width,
            label=metric,
        )
    axis.set_xticks(range(len(utility_names)), utility_names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Precision; fixed K denominator")
    axis.set_title("Eligibility-aware useful precision")
    if utility_metrics:
        axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(target / "eligibility_policy_comparison.png", dpi=150)
    plt.close(figure)
