"""Load approved annotation manifests and join them to normalized job postings."""

from __future__ import annotations

import json
from pathlib import Path

from src.processing.annotations import (
    VALID_RELEVANCE,
    assert_partitions_disjoint,
    canonical_url,
    description_fingerprint,
)
from src.processing.development_pool import iter_development_records


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSON Lines records without altering their content."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def join_approved_annotations(
    normalized_records: list[dict],
    annotations: list[dict],
    *,
    expected_role: str = "development",
) -> list[dict]:
    """Join approved labels to postings, refusing missing or misaligned source records."""
    if expected_role not in {"development", "reserved_test"}:
        raise ValueError(f"unsupported expected dataset role: {expected_role}")
    by_job_id = {str(record.get("job_id", "")): record for record in normalized_records}
    if "" in by_job_id or len(by_job_id) != len(normalized_records):
        raise ValueError("normalized records must have unique, nonempty job_id values")
    seen: set[str] = set()
    joined: list[dict] = []
    for label in annotations:
        job_id = str(label.get("job_id") or "")
        if not job_id:
            raise ValueError("annotation record has no job_id")
        if job_id in seen:
            raise ValueError(f"duplicate annotation job_id: {job_id}")
        seen.add(job_id)
        posting = by_job_id.get(job_id)
        if posting is None:
            raise ValueError(f"annotation job_id {job_id} is absent from normalized source")
        roles = set(posting.get("dataset_roles", []))
        if "reserved_test" in roles and expected_role != "reserved_test":
            raise ValueError(f"reserved-test job_id {job_id} cannot enter development")
        if expected_role not in roles:
            raise ValueError(f"job_id {job_id} is not in the {expected_role} source")
        if expected_role == "development" and posting.get("reserved_test_held_out"):
            raise ValueError(f"reserved-test-held-out job_id {job_id} cannot enter development")
        source_group = str(posting.get("split_group_id") or "")
        if not source_group or str(label.get("split_group_id") or "") != source_group:
            raise ValueError(f"split_group_id mismatch for job_id {job_id}")
        source_url = canonical_url(posting.get("url"))
        if not source_url or canonical_url(label.get("canonical_url") or label.get("url")) != source_url:
            raise ValueError(f"canonical URL mismatch for job_id {job_id}")
        expected_description = description_fingerprint(posting.get("description_text"))
        label_description = str(label.get("description_sha256") or "")
        if not expected_description or label_description != expected_description:
            raise ValueError(f"normalized description fingerprint mismatch for job_id {job_id}")
        if not label.get("relevance_approved"):
            raise ValueError(f"annotation for job_id {job_id} is not human-approved relevance")
        raw_relevance = label.get("relevance_0_3")
        try:
            relevance = int(raw_relevance)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid relevance label for job_id {job_id}") from exc
        if isinstance(raw_relevance, bool) or str(relevance) != str(raw_relevance) or relevance not in VALID_RELEVANCE:
            raise ValueError(f"invalid relevance label for job_id {job_id}")
        joined.append({**posting, **label, "relevance_0_3": relevance})
    return joined


def load_labeled_partitions(
    normalized_path: str | Path,
    *,
    train_path: str | Path,
    validation_path: str | Path,
    test_path: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Load aligned train/validation and optional test manifests, then assert separation."""
    normalized = read_jsonl(normalized_path)
    train = join_approved_annotations(normalized, read_jsonl(train_path))
    validation = join_approved_annotations(normalized, read_jsonl(validation_path))
    partitions = {"train": train, "validation": validation}
    if test_path is not None:
        partitions["test"] = join_approved_annotations(
            normalized,
            read_jsonl(test_path),
            expected_role="reserved_test",
        )
    assert_partitions_disjoint(partitions)
    return partitions


def load_development_labeled_partitions(
    normalized_path: str | Path,
    *,
    train_path: str | Path,
    validation_path: str | Path,
) -> dict[str, list[dict]]:
    """Load only manifest-listed development postings from a normalized JSONL stream."""
    manifests = {
        "train": read_jsonl(train_path),
        "validation": read_jsonl(validation_path),
    }
    requested_ids: set[str] = set()
    for name, rows in manifests.items():
        ids = [str(row.get("job_id") or "") for row in rows]
        if not ids or "" in ids or len(ids) != len(set(ids)):
            raise ValueError(f"{name} manifest must have unique nonempty job IDs")
        if any(
            "reserved_test" in set(row.get("dataset_roles", []))
            or row.get("reserved_test_held_out")
            for row in rows
        ):
            raise ValueError(f"{name} manifest contains reserved-test or held-out rows")
        requested_ids.update(ids)

    postings: dict[str, dict] = {}
    for record in iter_development_records(normalized_path, job_ids=requested_ids):
        job_id = str(record["job_id"])
        if job_id in postings:
            raise ValueError(f"duplicate normalized job_id: {job_id}")
        postings[job_id] = record

    missing = requested_ids - postings.keys()
    if missing:
        raise ValueError(f"development manifest job_id {sorted(missing)[0]} is absent from source")
    partitions = {
        name: join_approved_annotations(
            [postings[str(row["job_id"])] for row in rows],
            rows,
        )
        for name, rows in manifests.items()
    }
    assert_partitions_disjoint(partitions)
    return partitions
