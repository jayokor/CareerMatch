import pytest

from src.processing.annotations import description_fingerprint, import_annotations
from src.processing.datasets import (
    join_approved_annotations,
    load_development_labeled_partitions,
)


def _posting(job_id: str, *, roles: list[str] | None = None, group: str | None = None) -> dict:
    return {
        "job_id": job_id,
        "split_group_id": group or f"group-{job_id}",
        "dataset_roles": roles or ["development"],
        "reserved_test_held_out": False,
        "url": f"https://example.test/jobs/{job_id}",
        "title": f"Engineer {job_id}",
        "description_text": f"Full source description for {job_id}.",
    }


def _label(posting: dict) -> dict:
    labels, _ = import_annotations(
        [{
            "job_id": posting["job_id"],
            "split_group_id": posting["split_group_id"],
            "url": posting["url"],
            "description_text": posting["description_text"],
            "relevance_0_3": "2",
            "eligibility_status": "",
            "approval_status": "human_approved",
            "relevance_review_status": "human_approved",
            "eligibility_review_status": "not_applicable",
            "profile_version": "v1",
            "rubric_version": "r1",
        }],
        [posting],
        dataset_role="reserved_test" if "reserved_test" in posting["dataset_roles"] else "development",
    )
    return labels[0]


def test_join_checks_source_alignment_and_returns_full_posting_fields():
    posting = _posting("a")
    label = _label(posting)
    joined = join_approved_annotations([posting], [label])
    assert joined[0]["description_text"] == posting["description_text"]
    assert joined[0]["relevance_0_3"] == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("split_group_id", "wrong", "split_group_id mismatch"),
        ("canonical_url", "https://example.test/other", "canonical URL mismatch"),
        ("description_sha256", description_fingerprint("wrong"), "description fingerprint mismatch"),
    ),
)
def test_join_rejects_misaligned_annotation_fields(field: str, value: str, message: str):
    posting = _posting("b")
    label = _label(posting)
    label[field] = value
    with pytest.raises(ValueError, match=message):
        join_approved_annotations([posting], [label])


def test_join_fails_for_missing_postings_and_reserved_test_leakage():
    dev = _posting("dev")
    test = _posting("test", roles=["reserved_test"])
    with pytest.raises(ValueError, match="absent from normalized source"):
        join_approved_annotations([dev], [_label(test)])
    with pytest.raises(ValueError, match="reserved-test"):
        join_approved_annotations([test], [_label(test)])
    heldout = _posting("heldout")
    heldout_label = _label(heldout)
    heldout["reserved_test_held_out"] = True
    with pytest.raises(ValueError, match="held-out"):
        join_approved_annotations([heldout], [heldout_label])


def test_development_loader_deserializes_only_manifest_listed_records(tmp_path):
    dev = _posting("dev")
    dev["title"] = "Development Engineer"
    dev["description_text"] = "Development source text."
    dev["url"] = "https://example.test/jobs/dev"
    label = _label(dev)
    validation_posting = _posting("validation")
    validation_label = _label(validation_posting)
    reserved_line = (
        '{"job_id":"test","dataset_roles":["reserved_test"],'
        '"reserved_test_held_out":false,"original": '
        "this reserved-test body is not parsed}\n"
    )
    unselected_dev_line = (
        '{"job_id":"unselected","dataset_roles":["development"],'
        '"reserved_test_held_out":false,"original": '
        "this unselected development body is not parsed}\n"
    )
    source = tmp_path / "normalized.jsonl"
    source.write_text(
        __import__("json").dumps(dev)
        + "\n"
        + __import__("json").dumps(validation_posting)
        + "\n"
        + unselected_dev_line
        + reserved_line,
        encoding="utf-8",
    )
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(__import__("json").dumps(label) + "\n", encoding="utf-8")
    validation.write_text(__import__("json").dumps(validation_label) + "\n", encoding="utf-8")
    partitions = load_development_labeled_partitions(
        source, train_path=train, validation_path=validation
    )
    assert [row["job_id"] for row in partitions["train"]] == ["dev"]
    assert [row["job_id"] for row in partitions["validation"]] == ["validation"]
