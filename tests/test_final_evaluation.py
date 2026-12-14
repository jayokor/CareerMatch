import csv

import pytest

from scripts.run_final_evaluation import run
from src.evaluation.final_evaluation import (
    evaluate_frozen_test_predictions,
    write_final_evaluation_outputs,
)
from src.processing.annotations import validate_exact_sample_coverage


def _row(job_id, role, relevance, eligibility):
    return {
        "job_id": job_id,
        "split_group_id": f"group-{job_id}",
        "canonical_url": f"https://example.test/{job_id}",
        "description_sha256": f"hash-{job_id}",
        "dataset_roles": [role],
        "relevance_0_3": relevance,
        "eligibility_status": eligibility,
    }


def test_final_evaluation_checks_partition_isolation_and_writes_synthetic_outputs(tmp_path):
    train = [_row("train", "development", 2, "eligible")]
    validation = [_row("validation", "development", 1, "uncertain")]
    test = [
        _row("test-a", "reserved_test", 3, "eligible"),
        _row("test-b", "reserved_test", 1, "uncertain"),
        _row("test-c", "reserved_test", 2, "ineligible"),
    ]
    scores = {
        "keyword": [0.9, 0.8, 0.7],
        "tfidf": [2.8, 1.2, 2.0],
    }
    predicted = ["eligible", "uncertain", "ineligible"]
    report = evaluate_frozen_test_predictions(
        train, validation, test, scores, predicted, k_values=(2, 5)
    )
    assert report["fit_or_model_selection_performed"] is False
    assert report["full_pool_relevance"]["rankers"]["keyword"]["precision@2"] == 0.5
    assert report["eligibility_policy"]["gold_eligibility_used_for_inference_or_filtering"] is False
    assert report["eligibility_policy"]["useful_precision_rankers"]["keyword"]["strict_useful_precision@2"] == 0.5
    assert report["eligibility_policy"]["useful_precision_rankers"]["keyword"]["uncertain_inclusive_useful_precision@2"] == 0.5
    assert report["eligibility_policy"]["gold_eligibility_agreement"] == 1.0

    output = tmp_path / "synthetic-final-eval"
    write_final_evaluation_outputs(test, scores, predicted, report, output)
    assert {
        "predictions.csv",
        "comparison.csv",
        "eligibility_policy_comparison.csv",
        "error_analysis.json",
        "report.json",
        "comparison.png",
        "eligibility_policy_comparison.png",
    }.issubset({path.name for path in output.iterdir()})
    with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(test)
    assert "description_text" not in rows[0]
    excluded = next(row for row in rows if row["job_id"] == "test-c")
    assert excluded["keyword_rank"] == ""
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_final_evaluation_outputs(test, scores, predicted, report, output)


def test_final_evaluation_rejects_cross_partition_group_leakage():
    train = [_row("train", "development", 2, "eligible")]
    validation = [_row("validation", "development", 1, "uncertain")]
    test = [_row("test", "reserved_test", 3, "eligible")]
    test[0]["split_group_id"] = train[0]["split_group_id"]
    with pytest.raises(ValueError, match="split_group_id leakage"):
        evaluate_frozen_test_predictions(
            train,
            validation,
            test,
            {"ranker": [1.0]},
            ["eligible"],
        )


def test_exact_test_sample_coverage_requires_all_unique_annotations():
    sample = [{"job_id": f"test-{index}"} for index in range(50)]
    annotations = [{"job_id": f"test-{index}"} for index in range(50)]

    validate_exact_sample_coverage(annotations, sample, expected_count=50)

    with pytest.raises(ValueError, match="exactly the frozen sample membership"):
        validate_exact_sample_coverage(annotations[:-1], sample, expected_count=50)


def test_direct_final_evaluation_requires_explicit_authorization(tmp_path):
    with pytest.raises(PermissionError, match="explicit user authorization"):
        run(
            normalized_path=tmp_path / "not-read.jsonl",
            test_annotations_path=tmp_path / "not-read.csv",
            test_sample_path=tmp_path / "not-read-sample.jsonl",
            train_path=tmp_path / "not-read-train.jsonl",
            validation_path=tmp_path / "not-read-validation.jsonl",
            profile_path=tmp_path / "not-read-profile.json",
            tfidf_path=tmp_path / "not-read-model.joblib",
            mlp_path=tmp_path / "not-read-mlp.joblib",
            output_dir=tmp_path / "not-created",
        )
