import csv
import json

import pytest

from src.processing.annotations import (
    assert_partitions_disjoint,
    build_development_splits,
    classify_posting,
    description_fingerprint,
    import_annotations,
    import_test_annotations,
)
from scripts.import_annotations import main as import_development_cli
from scripts.import_test_annotations import main as import_test_cli


def _normalized(index: int, *, role: str = "development", title: str = "Software Engineer") -> dict:
    return {
        "job_id": f"job_{index}",
        "split_group_id": f"group_{index}",
        "dataset_roles": [role],
        "source_files": ["dev.jsonl" if role == "development" else "test.jsonl"],
        "title": title,
        "company": "Example",
        "url": f"https://example.test/jobs/{index}",
        "description_text": f"Unique description for job {index}.",
    }


def _annotation(record: dict, **updates: str) -> dict:
    return {
        "job_id": record["job_id"],
        "split_group_id": record["split_group_id"],
        "url": record["url"],
        "description_text": record["description_text"],
        "relevance_0_3": "2",
        "eligibility_status": "uncertain",
        "approval_status": "human_approved",
        "relevance_review_status": "human_approved",
        "eligibility_review_status": "reassessed_after_profile_update",
        "annotation_source": "AI draft; human reviewed",
        "reviewer": "candidate (chat approval)",
        "reviewed_at": "2026-12-10",
        "profile_version": "v1.1",
        "rubric_version": "pilot_v1.1",
        "disposition": "include",
        **updates,
    }


def test_posting_classifier_distinguishes_general_specialized_and_boilerplate_mentions():
    general = classify_posting("Don't see a fit? Fill out a general application!")
    specialized = classify_posting("Software Engineering Talent Pool")
    campus_pool = classify_posting("2027 EU Campus Programme Talent Community")
    specific = classify_posting(
        "Security Engineer",
        "If no position is right, join our talent network for future roles.",
    )

    assert general["posting_type"] == "general_application"
    assert general["exclusion_reason"] == "non_specific_general_application"
    assert specialized["posting_type"] == "specialized_pool"
    assert campus_pool["posting_type"] == "specialized_pool"
    assert specific["posting_type"] == "specific_job"
    assert specific["description_pool_mention_only"] is True


def test_import_separates_relevance_approval_from_eligibility_and_excludes_non_jobs():
    job = _normalized(1)
    general = _normalized(2, title="General Application")
    unapproved = _normalized(3)
    rows = [
        _annotation(job),
        _annotation(general, approval_status="excluded_non_job", relevance_0_3="", disposition="exclude_non_job"),
        _annotation(unapproved, relevance_review_status="draft"),
    ]

    imported, report = import_annotations(rows, [job, general, unapproved])

    assert len(imported) == 1
    assert imported[0]["relevance_0_3"] == 2
    assert imported[0]["relevance_approved"] is True
    assert imported[0]["eligibility_assessed"] is True
    assert imported[0]["eligibility_approved"] is False
    assert imported[0]["eligibility_status"] == ""
    assert imported[0]["eligibility_approval_status"] == "unapproved"
    assert imported[0]["eligibility_ai_reassessed"] is True
    assert imported[0]["eligibility_human_approved"] is False
    assert imported[0]["relevance_drafted_by_ai"] is True
    assert imported[0]["annotation_source"] == "AI draft; human reviewed"
    assert imported[0]["relevance_source"] == "AI draft; human reviewed"
    assert imported[0]["reviewer"] == "candidate (chat approval)"
    assert imported[0]["reviewed_at"]
    assert imported[0]["profile_version"] == "v1.1"
    assert imported[0]["rubric_version"] == "pilot_v1.1"
    assert report["excluded_non_job"] == 1
    assert report["skipped_unapproved_relevance"] == 1
    assert report["eligibility_counts"] == {"eligible": 0, "ineligible": 0, "uncertain": 0}
    assert report["eligibility_reassessed_but_unapproved"] == 1


def test_only_explicit_human_eligibility_approval_is_approved():
    record = _normalized(11)
    row = _annotation(
        record,
        eligibility_review_status="reassessed_after_profile_update",
        eligibility_approval_status="human_approved",
        eligibility_assessment_source="AI reassessment",
    )
    imported, report = import_annotations([row], [record])
    assert imported[0]["eligibility_approved"] is True
    assert imported[0]["eligibility_status"] == "uncertain"
    assert imported[0]["eligibility_assessment_source"] == "AI reassessment"
    assert imported[0]["eligibility_approval_status"] == "human_approved"
    assert report["eligibility_approved"] == 1

    prior = _annotation(record, eligibility_review_status="prior_judgment_accepted")
    prior_imported, _ = import_annotations([prior], [record])
    assert prior_imported[0]["eligibility_human_approved"] is True
    assert prior_imported[0]["eligibility_approval_status"] == "prior_judgment_accepted"


def test_declared_sample_membership_batch_and_versions_are_validated():
    record = _normalized(12)
    record["sampling_batch"] = "development_batch_01"
    row = _annotation(record, sampling_batch="development_batch_01")
    imported, _ = import_annotations(
        [row],
        [record],
        annotation_sample="dev-batch-01",
        sample_records=[record],
    )
    assert imported[0]["annotation_sample"] == "dev-batch-01"
    assert imported[0]["sampling_batch"] == "development_batch_01"
    with pytest.raises(ValueError, match="profile version mismatch"):
        import_annotations(
            [row],
            [record],
            annotation_sample="dev-batch-01",
            sample_records=[record],
            expected_profile_version="v2",
        )

    with pytest.raises(ValueError, match="absent from declared sample"):
        import_annotations(
            [row],
            [record],
            annotation_sample="different-sample",
            sample_records=[],
        )
    with pytest.raises(ValueError, match="sampling_batch mismatch"):
        import_annotations(
            [_annotation(record, sampling_batch="development_batch_02")],
            [record],
            annotation_sample="dev-batch-01",
            sample_records=[record],
        )
    second = _normalized(13)
    with pytest.raises(ValueError, match="mixed rubric versions"):
        import_annotations(
            [row, _annotation(second, rubric_version="other")],
            [record, second],
            annotation_sample="combined-sample",
            sample_records=[record, second],
        )


def test_test_import_validates_sample_and_is_disjoint_from_development():
    dev = _normalized(14)
    test = _normalized(15, role="reserved_test")
    dev_label, _ = import_annotations([_annotation(dev)], [dev])
    test_labels, report = import_test_annotations(
        [_annotation(test)],
        [dev, test],
        annotation_sample="reserved-test-review",
        sample_records=[test],
        development_partitions={"train": dev_label, "validation": []},
    )
    assert len(test_labels) == 1
    assert test_labels[0]["dataset_roles"] == ["reserved_test"]
    assert report["development_partition_overlap_checks"]["split_group_id"] == 0

    overlapping_test = dict(test, split_group_id=dev["split_group_id"])
    with pytest.raises(ValueError, match="split_group_id leakage"):
        import_test_annotations(
            [_annotation(overlapping_test)],
            [dev, overlapping_test],
            annotation_sample="reserved-test-review",
            sample_records=[overlapping_test],
            development_partitions={"train": dev_label, "validation": []},
        )

    unlabelled_dev = _normalized(16)
    test_same_description = _normalized(17, role="reserved_test")
    test_same_description["description_text"] = unlabelled_dev["description_text"]
    with pytest.raises(ValueError, match="description_sha256 leakage"):
        import_test_annotations(
            [_annotation(test_same_description)],
            [dev, unlabelled_dev, test_same_description],
            annotation_sample="reserved-test-review",
            sample_records=[test_same_description],
            development_partitions={"train": dev_label, "validation": []},
        )


def test_development_import_cli_pairs_multiple_csvs_with_declared_samples(tmp_path, capsys):
    records = [_normalized(20), _normalized(21)]
    annotation_paths = []
    manifest_paths = []
    for index, record in enumerate(records, 1):
        batch = f"sample_{index}"
        record["sampling_batch"] = batch
        row = _annotation(record, sampling_batch=batch)
        csv_path = tmp_path / f"annotations_{index}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        manifest_path = tmp_path / f"sample_{index}.jsonl"
        manifest_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        annotation_paths.append(csv_path)
        manifest_paths.append(manifest_path)

    normalized_path = tmp_path / "normalized.jsonl"
    normalized_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    args = ["--normalized", str(normalized_path)]
    for annotation_path, manifest_path in zip(annotation_paths, manifest_paths):
        args.extend(("--annotations", str(annotation_path), "--sample-manifest", str(manifest_path)))
    args.extend((
        "--import-output", str(tmp_path / "approved.jsonl"),
        "--train-output", str(tmp_path / "train.jsonl"),
        "--validation-output", str(tmp_path / "validation.jsonl"),
        "--minimum-approved", "3",
    ))

    assert import_development_cli(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["import"]["input_rows"] == 2
    assert result["import"]["imported_approved_relevance"] == 2
    assert result["development_split"]["minimum_approved_required"] == 3
    assert result["development_split"]["ready"] is False
    assert not (tmp_path / "train.jsonl").exists()
    assert not (tmp_path / "validation.jsonl").exists()


def test_reserved_test_import_cli_requires_separate_disjoint_manifests(tmp_path, capsys):
    dev = _normalized(30)
    test = _normalized(31, role="reserved_test")
    dev_labels, _ = import_annotations([_annotation(dev)], [dev])
    normalized_path = tmp_path / "normalized.jsonl"
    normalized_path.write_text(
        json.dumps(dev) + "\n" + json.dumps(test) + "\n",
        encoding="utf-8",
    )
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(json.dumps(dev_labels[0]) + "\n", encoding="utf-8")
    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_text("", encoding="utf-8")
    annotation = _annotation(test)
    annotation_path = tmp_path / "test_annotations.csv"
    with annotation_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(annotation))
        writer.writeheader()
        writer.writerow(annotation)
    manifest_path = tmp_path / "reserved_test_sample.jsonl"
    manifest_path.write_text(json.dumps(test) + "\n", encoding="utf-8")
    output_path = tmp_path / "approved_test.jsonl"

    assert import_test_cli([
        "--normalized", str(normalized_path),
        "--annotations", str(annotation_path),
        "--sample-manifest", str(manifest_path),
        "--train", str(train_path),
        "--validation", str(validation_path),
        "--output", str(output_path),
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    imported_test = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["imported_test_annotations"] == 1
    assert result["test_labels_are_for_final_evaluation_only"] is True
    assert imported_test["dataset_roles"] == ["reserved_test"]


def test_import_validates_split_group_and_approved_label_range():
    record = _normalized(4)
    with pytest.raises(ValueError, match="split_group_id mismatch"):
        import_annotations([_annotation(record, split_group_id="wrong")], [record])
    with pytest.raises(ValueError, match="integer from 0 to 3"):
        import_annotations([_annotation(record, relevance_0_3="4")], [record])


def test_import_detects_conflicting_annotations_and_rejects_reserved_test_rows():
    record = _normalized(5)
    row = _annotation(record)
    with pytest.raises(ValueError, match="conflicting duplicate annotations"):
        import_annotations([row, _annotation(record, relevance_0_3="3")], [record])

    test_record = _normalized(6, role="reserved_test")
    with pytest.raises(ValueError, match="reserved-test annotation"):
        import_annotations([_annotation(test_record)], [test_record])


def test_identical_duplicate_annotations_are_deduplicated():
    record = _normalized(7)
    row = _annotation(record)
    imported, report = import_annotations([row, dict(row)], [record])
    assert len(imported) == 1
    assert report["duplicate_identical_rows"] == 1


@pytest.mark.parametrize(("size", "expected_train", "expected_validation"), ((150, 120, 30), (200, 160, 40)))
def test_split_readiness_requires_minimum_and_then_keeps_pilot_and_groups_together(
    size: int,
    expected_train: int,
    expected_validation: int,
):
    records = []
    for index in range(size):
        record = _normalized(index)
        imported, _ = import_annotations([_annotation(record, relevance_0_3=str(index % 4))], [record])
        imported[0]["calibration_pilot"] = index < 23
        imported[0]["description_sha256"] = description_fingerprint(record["description_text"])
        records.extend(imported)

    short_train, short_validation, short_report = build_development_splits(records[:23])
    assert short_train is None and short_validation is None
    assert short_report["ready"] is False

    train, validation, report = build_development_splits(records)
    assert report["ready"] is True
    assert len(train) == expected_train
    assert len(validation) == expected_validation
    assert report["pilot_labels_in_train"] == 23
    assert all(
        abs(report["validation_relevance_counts"].get(label, 0) - target) <= 1
        for label, target in report["validation_relevance_target_counts"].items()
    )
    assert all(row["calibration_pilot"] for row in train if row["job_id"] in {f"job_{i}" for i in range(23)})
    assert_partitions_disjoint({"train": train, "validation": validation})


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("job_id", "same-job"),
        ("split_group_id", "same-group"),
        ("canonical_url", "https://example.test/jobs/same"),
        ("description_sha256", description_fingerprint("Same text")),
    ),
)
def test_partition_guard_rejects_any_shared_leakage_key(field: str, value: str):
    train = {"job_id": "a", "split_group_id": "g1", field: value}
    validation = {"job_id": "b", "split_group_id": "g2", field: value}
    with pytest.raises(ValueError, match=f"{field} leakage"):
        assert_partitions_disjoint({"train": [train], "validation": [validation]})
