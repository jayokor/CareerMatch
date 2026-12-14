"""Aggregate the current conservative eligibility rule against approved dev labels only."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix

from src.features.candidate_profile import load_candidate_profile
from src.features.eligibility import assess_eligibility
from src.processing.datasets import load_development_labeled_partitions

STATUSES = ("eligible", "uncertain", "ineligible")
SPLIT_ID = "development_group_stratified_seed42_v1.1"


def _approved(rows: list[dict]) -> list[dict]:
    return [
        row for row in rows
        if row.get("eligibility_approved") is True
        and row.get("eligibility_human_approved") is True
        and row.get("eligibility_status") in STATUSES
    ]


def _summarize(rows: list[dict], profile: dict) -> dict:
    approved = _approved(rows)
    if not approved:
        raise ValueError("eligibility audit requires approved development judgments")
    predictions = [assess_eligibility(row, profile) for row in approved]
    gold = [str(row["eligibility_status"]) for row in approved]
    predicted = [row["status"] for row in predictions]
    matrix = confusion_matrix(gold, predicted, labels=STATUSES).tolist()
    gold_counts = Counter(gold)
    predicted_counts = Counter(predicted)
    requirement_counts: Counter[str] = Counter()
    for prediction in predictions:
        requirement_counts.update(prediction["checks_performed"])
    gold_eligible_count = gold_counts["eligible"]
    gold_ineligible_count = gold_counts["ineligible"]
    correct_ineligible = sum(
        actual == "ineligible" and estimate == "ineligible"
        for actual, estimate in zip(gold, predicted)
    )
    false_rejections = sum(
        actual == "eligible" and estimate == "ineligible"
        for actual, estimate in zip(gold, predicted)
    )
    return {
        "approved_count": len(approved),
        "gold_counts": {status: gold_counts[status] for status in STATUSES},
        "predicted_counts": {status: predicted_counts[status] for status in STATUSES},
        "confusion_matrix_labels": list(STATUSES),
        "confusion_matrix_gold_rows_predicted_columns": matrix,
        "agreement": sum(actual == estimate for actual, estimate in zip(gold, predicted)) / len(gold),
        "ineligible_recall": correct_ineligible / gold_ineligible_count if gold_ineligible_count else None,
        "false_rejection_rate_of_gold_eligible": (
            false_rejections / gold_eligible_count if gold_eligible_count else None
        ),
        "requirement_detection": {
            "rows_with_any_supported_check": sum(bool(item["checks_performed"]) for item in predictions),
            "rows_without_detected_supported_check": sum(not item["checks_performed"] for item in predictions),
            "checks_performed_counts_overlap": dict(sorted(requirement_counts.items())),
            "interpretation": (
                "A detected check is not proof that every mandatory condition was found or resolved."
            ),
        },
        "reserved_test_used": False,
    }


def run(
    *,
    normalized_path: Path,
    train_path: Path,
    validation_path: Path,
    profile_path: Path,
    previous_report_path: Path | None,
    output_path: Path,
) -> dict:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite eligibility audit: {output_path}")
    profile = load_candidate_profile(profile_path)
    partitions = load_development_labeled_partitions(
        normalized_path,
        train_path=train_path,
        validation_path=validation_path,
    )
    train = partitions["train"]
    validation = partitions["validation"]
    train_result = _summarize(train, profile)
    validation_result = _summarize(validation, profile)
    combined_result = _summarize(train + validation, profile)
    previous_v2 = None
    if previous_report_path is not None and previous_report_path.exists():
        old_report = json.loads(previous_report_path.read_text(encoding="utf-8"))
        comparison = old_report.get("eligibility_rule_comparison", {})
        previous_v2 = {
            "report": str(previous_report_path),
            "validation_count": old_report.get("eligibility_requirement_detection", {}).get(
                "approved_validation_count"
            ),
            "agreement": comparison.get("v2_agreement"),
            "confusion_matrix_labels": comparison.get("confusion_matrix_labels"),
            "confusion_matrix_gold_rows_predicted_columns": comparison.get(
                "v2_confusion_matrix"
            ),
            "predicted_counts": comparison.get("v2_predicted_counts"),
            "ineligible_recall": comparison.get("v2_ineligible_recall"),
            "false_rejection_rate_of_gold_eligible": comparison.get(
                "v2_false_rejection_rate_of_gold_eligible"
            ),
        }
    report = {
        "experiment": "development_eligibility_error_analysis_v3",
        "policy": "mandatory-conflicts-only-v3",
        "split_id": SPLIT_ID,
        "profile_version": "v1.1",
        "rubric_version": "pilot_v1.1",
        "training_approved_eligibility": train_result,
        "validation_approved_eligibility": validation_result,
        "combined_approved_eligibility": combined_result,
        "previous_v2_validation_reference": previous_v2,
        "approved_rows_only": True,
        "gold_eligibility_used_as_features_or_filter": False,
        "test_labels_or_outcomes_accessed": False,
        "eligibility_is_advisory": True,
        "limitations": [
            "Small single-person development split; agreement does not establish screening fitness.",
            "Unknown or unsupported mandatory facts remain uncertain.",
            "Rule-check coverage is a parser signal, not exhaustive requirement coverage.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/splits/development_train_v1.1_seed42.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/splits/development_validation_v1.1_seed42.jsonl"))
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(os.environ.get("CAREERMATCH_PROFILE", "data/private/candidate_profile.v1.1.json")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/models/development_eligibility_audit_v3_seed42.json"),
    )
    parser.add_argument(
        "--previous-report",
        type=Path,
        default=Path("data/models/development_baseline_report_v2_seed42_final.json"),
    )
    args = parser.parse_args(argv)
    report = run(
        normalized_path=args.normalized,
        train_path=args.train,
        validation_path=args.validation,
        profile_path=args.profile,
        previous_report_path=args.previous_report,
        output_path=args.output,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
