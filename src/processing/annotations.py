"""Validate reviewed job annotations and construct leakage-safe development splits."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit

GENERAL_APPLICATION_PATTERNS = (
    re.compile(r"\bgeneral application\b", re.I),
    re.compile(r"\bopen application\b", re.I),
    re.compile(r"\bgeneral interest\b", re.I),
    re.compile(r"\bdon['’]?t see (?:a |the )?fit\b", re.I),
    re.compile(r"\bno (?:current )?(?:openings|positions)\b", re.I),
)
POOL_PATTERN = re.compile(r"\b(talent pool|talent community|talent network|candidate pool)\b", re.I)
SPECIALIZED_POOL_PATTERN = re.compile(
    r"\b(security|cyber|software|engineering|data|machine learning|AI|cloud|"
    r"hardware|robotics|product|sales|finance|marketing|phd|doctoral|university|"
    r"campus|graduate|early career|internship|co[\s-]?op)\b",
    re.I,
)
POOL_DESCRIPTION_PATTERN = re.compile(
    r"\b(talent pool|talent community|talent network|future opportunities)\b", re.I
)
VALID_RELEVANCE = {0, 1, 2, 3}
VALID_ELIGIBILITY = {"eligible", "uncertain", "ineligible"}
APPROVED_ELIGIBILITY_REVIEWS = {"human_approved", "prior_judgment_accepted"}


def canonical_url(value: object) -> str:
    """Canonicalize URL case, trailing path slashes, and fragments for leakage checks."""
    text = str(value or "").strip()
    if not text:
        return ""
    parts = urlsplit(text)
    if not parts.scheme or not parts.netloc:
        return text
    return urlunsplit(
        (parts.scheme.casefold(), parts.netloc.casefold(), parts.path.rstrip("/"), parts.query, "")
    )


def description_fingerprint(value: object) -> str:
    """Hash normalized full text so partition checks need not duplicate descriptions."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


def classify_posting(title: object, description: object = "") -> dict[str, str | bool]:
    """Flag non-specific applications and specialized pools conservatively by title."""
    title_text = str(title or "")
    description_text = str(description or "")
    if any(pattern.search(title_text) for pattern in GENERAL_APPLICATION_PATTERNS):
        posting_type = "general_application"
        reason = "non_specific_general_application"
    elif POOL_PATTERN.search(title_text):
        if SPECIALIZED_POOL_PATTERN.search(title_text):
            posting_type = "specialized_pool"
            reason = "specialized_pool_requires_human_review"
        else:
            posting_type = "general_application"
            reason = "non_specific_general_talent_pool"
    else:
        posting_type = "specific_job"
        reason = ""
    return {
        "posting_type": posting_type,
        "exclusion_reason": reason,
        "description_pool_mention_only": bool(
            posting_type == "specific_job" and POOL_DESCRIPTION_PATTERN.search(description_text)
        ),
    }


def _text(row: dict, key: str) -> str:
    value = row.get(key)
    return str(value).strip() if value is not None else ""


def _is_explicitly_approved(value: object) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "human_approved"}


def _annotation_signature(row: dict) -> str:
    normalized = {str(key): _text(row, str(key)) for key in sorted(row)}
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def import_annotations(
    annotation_rows: list[dict],
    normalized_records: list[dict],
    *,
    annotation_sample: str | None = None,
    sample_records: list[dict] | None = None,
    dataset_role: str = "development",
    expected_profile_version: str | None = None,
    expected_rubric_version: str | None = None,
) -> tuple[list[dict], dict]:
    """Validate annotations against their declared sample and normalized postings."""
    if dataset_role not in {"development", "reserved_test"}:
        raise ValueError(f"unsupported annotation dataset role: {dataset_role}")
    if (annotation_sample is None) != (sample_records is None):
        raise ValueError("annotation_sample and sample_records must be provided together")
    if annotation_sample is not None and not annotation_sample.strip():
        raise ValueError("annotation_sample must not be empty")
    by_job_id = {str(record.get("job_id", "")): record for record in normalized_records}
    if "" in by_job_id or len(by_job_id) != len(normalized_records):
        raise ValueError("normalized records must have unique, nonempty job_id values")
    sample_by_job_id: dict[str, dict] = {}
    if sample_records is not None:
        sample_by_job_id = {str(record.get("job_id", "")): record for record in sample_records}
        if "" in sample_by_job_id or len(sample_by_job_id) != len(sample_records):
            raise ValueError("declared sample must have unique, nonempty job_id values")

    report: dict = {
        "input_rows": len(annotation_rows),
        "imported_approved_relevance": 0,
        "excluded_non_job": 0,
        "skipped_unapproved_relevance": 0,
        "skipped_non_development": 0,
        "duplicate_identical_rows": 0,
        "eligibility_approved": 0,
        "eligibility_reassessed_but_unapproved": 0,
        "eligibility_unapproved_or_missing": 0,
        "annotation_sample": annotation_sample or "",
        "dataset_role": dataset_role,
        "exclusion_reasons": {},
        "relevance_counts": {str(label): 0 for label in sorted(VALID_RELEVANCE)},
        "eligibility_counts": {status: 0 for status in sorted(VALID_ELIGIBILITY)},
        "profile_versions": [],
        "rubric_versions": [],
    }
    imported: list[dict] = []
    seen_annotations: dict[str, str] = {}
    excluded_reasons: Counter[str] = Counter()
    profile_versions: set[str] = set()
    rubric_versions: set[str] = set()

    for row_number, row in enumerate(annotation_rows, 1):
        job_id = _text(row, "job_id")
        if not job_id:
            raise ValueError(f"annotation row {row_number} has no job_id")
        signature = _annotation_signature(row)
        if job_id in seen_annotations:
            if seen_annotations[job_id] == signature:
                report["duplicate_identical_rows"] += 1
                continue
            raise ValueError(f"conflicting duplicate annotations for job_id {job_id}")
        seen_annotations[job_id] = signature

        record = by_job_id.get(job_id)
        if record is None:
            raise ValueError(f"annotation job_id {job_id} is absent from normalized source")
        role_set = set(record.get("dataset_roles", []))
        if dataset_role == "development" and "reserved_test" in role_set:
            raise ValueError(f"reserved-test annotation {job_id} cannot enter development import")
        if dataset_role == "reserved_test" and "reserved_test" not in role_set:
            raise ValueError(f"annotation {job_id} is not a reserved-test source record")

        if sample_records is not None:
            sample_record = sample_by_job_id.get(job_id)
            if sample_record is None:
                raise ValueError(
                    f"annotation job_id {job_id} is absent from declared sample {annotation_sample}"
                )
            sample_group = _text(sample_record, "split_group_id")
            if sample_group and sample_group != _text(row, "split_group_id"):
                raise ValueError(f"declared sample split_group_id mismatch for job_id {job_id}")
            declared_batch = _text(sample_record, "sampling_batch")
            annotation_batch = _text(row, "sampling_batch")
            if declared_batch and annotation_batch != declared_batch:
                raise ValueError(f"sampling_batch mismatch for job_id {job_id}")

        expected_group = str(record.get("split_group_id") or "")
        if not expected_group or _text(row, "split_group_id") != expected_group:
            raise ValueError(f"split_group_id mismatch for job_id {job_id}")
        row_url = _text(row, "url")
        if row_url and canonical_url(row_url) != canonical_url(record.get("url")):
            raise ValueError(f"canonical URL mismatch for job_id {job_id}")
        row_description = row.get("description_text")
        if row_description and description_fingerprint(row_description) != description_fingerprint(
            record.get("description_text")
        ):
            raise ValueError(f"description mismatch for job_id {job_id}")

        expected_role = "development" if dataset_role == "development" else "reserved_test"
        if expected_role not in role_set or (
            dataset_role == "development" and record.get("reserved_test_held_out")
        ):
            report["skipped_non_development"] += 1
            excluded_reasons[f"not_{expected_role}_or_test_held_out"] += 1
            continue

        posting = classify_posting(record.get("title"), record.get("description_text"))
        approval_status = _text(row, "approval_status").casefold()
        disposition = _text(row, "disposition").casefold()
        if (
            posting["posting_type"] != "specific_job"
            or approval_status == "excluded_non_job"
            or disposition == "exclude_non_job"
        ):
            report["excluded_non_job"] += 1
            reason = str(posting["exclusion_reason"] or "reviewed_as_non_job")
            excluded_reasons[reason] += 1
            continue

        relevance_review = _text(row, "relevance_review_status").casefold()
        relevance_approved = (
            approval_status == "human_approved"
            and relevance_review == "human_approved"
            and disposition in {"", "include"}
        )
        if not relevance_approved:
            report["skipped_unapproved_relevance"] += 1
            excluded_reasons["relevance_not_human_approved"] += 1
            continue

        profile_version = _text(row, "profile_version")
        rubric_version = _text(row, "rubric_version")
        if not profile_version or not rubric_version:
            raise ValueError(f"approved annotation for {job_id} must declare profile and rubric versions")
        if expected_profile_version and profile_version != expected_profile_version:
            raise ValueError(f"profile version mismatch for job_id {job_id}")
        if expected_rubric_version and rubric_version != expected_rubric_version:
            raise ValueError(f"rubric version mismatch for job_id {job_id}")
        if profile_versions and profile_version not in profile_versions:
            raise ValueError(f"mixed profile versions in declared annotation sample {annotation_sample or ''}")
        if rubric_versions and rubric_version not in rubric_versions:
            raise ValueError(f"mixed rubric versions in declared annotation sample {annotation_sample or ''}")

        raw_label = _text(row, "relevance_0_3")
        try:
            relevance = int(raw_label)
        except ValueError as exc:
            raise ValueError(
                f"approved relevance label for {job_id} must be an integer from 0 to 3"
            ) from exc
        if str(relevance) != raw_label or relevance not in VALID_RELEVANCE:
            raise ValueError(f"approved relevance label for {job_id} must be an integer from 0 to 3")

        raw_eligibility = _text(row, "eligibility_status").casefold()
        if raw_eligibility and raw_eligibility not in VALID_ELIGIBILITY:
            raise ValueError(f"invalid eligibility_status for {job_id}: {raw_eligibility}")
        eligibility_review = _text(row, "eligibility_review_status").casefold()
        eligibility_approved = (
            raw_eligibility in VALID_ELIGIBILITY
            and (
                eligibility_review in APPROVED_ELIGIBILITY_REVIEWS
                or _text(row, "eligibility_approval_status").casefold() == "human_approved"
                or _is_explicitly_approved(row.get("eligibility_approved"))
            )
        )
        if eligibility_approved:
            report["eligibility_approved"] += 1
            report["eligibility_counts"][raw_eligibility] += 1
        else:
            report["eligibility_unapproved_or_missing"] += 1
            if eligibility_review == "reassessed_after_profile_update":
                report["eligibility_reassessed_but_unapproved"] += 1

        if profile_version:
            profile_versions.add(profile_version)
        if rubric_version:
            rubric_versions.add(rubric_version)

        imported.append({
            "job_id": job_id,
            "split_group_id": expected_group,
            "canonical_url": canonical_url(record.get("url")),
            "description_sha256": description_fingerprint(record.get("description_text")),
            "dataset_roles": sorted(role_set),
            "source_files": sorted(record.get("source_files", [])),
            "relevance_0_3": relevance,
            "relevance_approved": True,
            "annotation_source": _text(row, "annotation_source"),
            "relevance_source": _text(row, "relevance_source") or _text(row, "annotation_source"),
            "relevance_drafted_by_ai": (
                "ai" in (_text(row, "relevance_source") or _text(row, "annotation_source")).casefold()
                and "draft" in (_text(row, "relevance_source") or _text(row, "annotation_source")).casefold()
            ),
            "relevance_approval_status": relevance_review,
            "relevance_human_approved": True,
            "reviewer": _text(row, "reviewer"),
            "reviewed_at": _text(row, "reviewed_at"),
            "approval_status": approval_status,
            "relevance_review_status": relevance_review,
            "eligibility_status": raw_eligibility if eligibility_approved else "",
            "eligibility_assessed": raw_eligibility in VALID_ELIGIBILITY,
            "eligibility_approved": eligibility_approved,
            "eligibility_human_approved": eligibility_approved,
            "eligibility_ai_reassessed": eligibility_review == "reassessed_after_profile_update",
            "eligibility_assessment_source": (
                _text(row, "eligibility_assessment_source")
                or _text(row, "eligibility_source")
            ),
            "eligibility_approval_status": (
                eligibility_review
                if eligibility_approved and eligibility_review in APPROVED_ELIGIBILITY_REVIEWS
                else "human_approved" if eligibility_approved else "unapproved"
            ),
            "eligibility_review_status": eligibility_review,
            "profile_version": profile_version,
            "rubric_version": rubric_version,
            "calibration_pilot": not bool(_text(row, "sampling_batch")),
            "annotation_sample": annotation_sample or "",
            "sampling_batch": _text(row, "sampling_batch"),
            "dataset_roles": sorted(role_set),
            "posting_type": str(posting["posting_type"]),
            "description_pool_mention_only": bool(posting["description_pool_mention_only"]),
        })
        report["imported_approved_relevance"] += 1
        report["relevance_counts"][str(relevance)] += 1

    report["exclusion_reasons"] = dict(sorted(excluded_reasons.items()))
    report["profile_versions"] = sorted(profile_versions)
    report["rubric_versions"] = sorted(rubric_versions)
    return imported, report


def validate_exact_sample_coverage(
    annotation_rows: list[dict],
    sample_records: list[dict],
    *,
    expected_count: int,
) -> None:
    """Require each reviewed annotation to match one unique row in a frozen sample."""
    if expected_count <= 0 or len(sample_records) != expected_count:
        raise ValueError(f"reserved-test sample must contain exactly {expected_count} rows")
    sample_ids = [str(row.get("job_id") or "").strip() for row in sample_records]
    annotation_ids = [str(row.get("job_id") or "").strip() for row in annotation_rows]
    if (
        "" in sample_ids
        or "" in annotation_ids
        or len(sample_ids) != len(set(sample_ids))
        or len(annotation_ids) != len(set(annotation_ids))
        or len(annotation_rows) != expected_count
        or set(annotation_ids) != set(sample_ids)
    ):
        raise ValueError(
            "reviewed annotations must cover exactly the frozen sample membership"
        )


def import_test_annotations(
    annotation_rows: list[dict],
    normalized_records: list[dict],
    *,
    annotation_sample: str,
    sample_records: list[dict],
    development_partitions: dict[str, list[dict]],
    expected_sample_size: int | None = None,
    expected_profile_version: str | None = None,
    expected_rubric_version: str | None = None,
) -> tuple[list[dict], dict]:
    """Import only approved annotations from the declared reserved-test review sample."""
    if expected_sample_size is not None:
        validate_exact_sample_coverage(
            annotation_rows,
            sample_records,
            expected_count=expected_sample_size,
        )
    imported, report = import_annotations(
        annotation_rows,
        normalized_records,
        annotation_sample=annotation_sample,
        sample_records=sample_records,
        dataset_role="reserved_test",
        expected_profile_version=expected_profile_version,
        expected_rubric_version=expected_rubric_version,
    )
    development_sources = [
        {
            "job_id": record.get("job_id"),
            "split_group_id": record.get("split_group_id"),
            "canonical_url": canonical_url(record.get("url")),
            "description_sha256": description_fingerprint(record.get("description_text")),
        }
        for record in normalized_records
        if "development" in set(record.get("dataset_roles", []))
    ]
    assert_partitions_disjoint(development_partitions)
    development_rows = [
        row for partition in development_partitions.values() for row in partition
    ]
    assert_partitions_disjoint({
        "development": development_rows + development_sources,
        "reserved_test": imported,
    })
    report["development_partition_overlap_checks"] = {
        "job_id": 0,
        "split_group_id": 0,
        "canonical_url": 0,
        "description_sha256": 0,
    }
    return imported, report


def assert_partitions_disjoint(partitions: dict[str, list[dict]]) -> None:
    """Raise if any job, group, canonical URL, or normalized description crosses partitions."""
    for field in ("job_id", "split_group_id", "canonical_url", "description_sha256"):
        owner: dict[str, str] = {}
        for partition_name, records in partitions.items():
            for record in records:
                value = str(record.get(field) or "")
                if not value:
                    continue
                previous = owner.get(value)
                if previous is not None and previous != partition_name:
                    raise ValueError(
                        f"{field} leakage between {previous} and {partition_name}: {value}"
                    )
                owner[value] = partition_name


def build_development_splits(
    annotations: list[dict],
    *,
    seed: int = 42,
    target_train: int = 120,
    target_validation: int = 30,
    minimum_approved: int = 150,
) -> tuple[list[dict] | None, list[dict] | None, dict]:
    """Create approximate relevance-stratified group splits only above readiness threshold."""
    import random

    if minimum_approved <= 0 or target_train <= 0 or target_validation <= 0:
        raise ValueError("minimum_approved and split targets must all be positive")
    approved = [
        row for row in annotations
        if row.get("relevance_approved")
        and "development" in row.get("dataset_roles", [])
        and "reserved_test" not in row.get("dataset_roles", [])
    ]
    report = {
        "ready": False,
        "approved_development_labels": len(approved),
        "minimum_approved_required": minimum_approved,
        "requested_train": target_train,
        "requested_validation": target_validation,
        "pilot_labels_preferred_in_training": sum(bool(row.get("calibration_pilot")) for row in approved),
        "reason": "",
    }
    if len(approved) < minimum_approved:
        report["reason"] = "insufficient human-approved development labels; no splits written"
        return None, None, report
    job_ids = [str(row.get("job_id") or "") for row in approved]
    if "" in job_ids or len(set(job_ids)) != len(job_ids):
        raise ValueError("approved annotations must have unique, nonempty job_id values")
    if any(int(row.get("relevance_0_3", -1)) not in VALID_RELEVANCE for row in approved):
        raise ValueError("approved annotations must have relevance labels from 0 to 3")

    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in approved:
        group_id = str(row.get("split_group_id") or "")
        if not group_id:
            raise ValueError(f"approved annotation {row.get('job_id')} has no split_group_id")
        by_group[group_id].append(row)

    total = len(approved)
    validation_target = max(
        1,
        round(total * target_validation / (target_train + target_validation)),
    )
    train_target = total - validation_target
    class_totals = Counter(int(row["relevance_0_3"]) for row in approved)
    class_targets = {label: count * validation_target / total for label, count in class_totals.items()}
    pilot_groups: list[tuple[str, list[dict]]] = []
    candidate_groups: list[tuple[str, list[dict]]] = []
    for group_id, rows in by_group.items():
        if any(row.get("calibration_pilot") for row in rows):
            pilot_groups.append((group_id, rows))
        else:
            candidate_groups.append((group_id, rows))

    rng = random.Random(seed)
    tie_rank = {group_id: rng.random() for group_id in by_group}
    validation: list[dict] = []
    validation_counts: Counter[int] = Counter()

    def stratification_error(size: int, counts: Counter[int]) -> float:
        size_error = ((size - validation_target) / max(validation_target, 1)) ** 2
        class_error = sum(
            ((counts[label] - class_targets.get(label, 0)) / max(class_targets.get(label, 1), 1)) ** 2
            for label in class_totals
        )
        return size_error + class_error

    remaining = list(candidate_groups)
    while remaining and len(validation) < validation_target:
        choices = []
        for group_id, rows in remaining:
            group_counts = Counter(int(row["relevance_0_3"]) for row in rows)
            candidate_counts = validation_counts + group_counts
            choices.append((
                stratification_error(len(validation) + len(rows), candidate_counts),
                tie_rank[group_id],
                group_id,
                rows,
                group_counts,
            ))
        _, _, selected_group, selected_rows, selected_counts = min(choices)
        validation.extend(selected_rows)
        validation_counts.update(selected_counts)
        remaining = [(group_id, rows) for group_id, rows in remaining if group_id != selected_group]

    training_groups = pilot_groups + remaining

    training = [row for _, rows in training_groups for row in rows]
    if not validation:
        report["reason"] = "no non-calibration groups available for validation; no splits written"
        return None, None, report
    assert_partitions_disjoint({"train": training, "validation": validation})
    report.update({
        "ready": True,
        "reason": "",
        "train_count": len(training),
        "validation_count": len(validation),
        "train_target": train_target,
        "validation_target": validation_target,
        "train_relevance_counts": dict(sorted(Counter(int(row["relevance_0_3"]) for row in training).items())),
        "validation_relevance_counts": dict(sorted(Counter(int(row["relevance_0_3"]) for row in validation).items())),
        "validation_relevance_target_counts": {
            label: round(target, 3) for label, target in sorted(class_targets.items())
        },
        "train_groups": len({row["split_group_id"] for row in training}),
        "validation_groups": len({row["split_group_id"] for row in validation}),
        "pilot_labels_in_train": sum(bool(row.get("calibration_pilot")) for row in training),
    })
    return training, validation, report
