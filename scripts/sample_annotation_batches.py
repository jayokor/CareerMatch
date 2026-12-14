"""Create reproducible development annotation batches and a separate reserved-test sample."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import random

from scripts.audit_jobs import EARLY_CAREER_LEVELS, estimate_role
from src.processing.annotations import (
    canonical_url,
    classify_posting,
    description_fingerprint,
)

DEVELOPMENT_TARGETS = {
    "early_career_technical": 55,
    "unknown_seniority_technical": 45,
    "senior_technical": 15,
    "unrelated_weakly_related": 12,
}
TEST_TARGETS = {
    "early_career_technical": 20,
    "ambiguous_technical": 10,
    "senior_technical": 10,
    "unrelated_weakly_related": 10,
}
DEVELOPMENT_BATCH_SIZES = (43, 42, 42)
INTERNATIONAL_EARLY_CAREER_MINIMUM = 4
DEVELOPMENT_EMPLOYER_CAP = 20
TEST_EMPLOYER_CAP = 15
PRIORITY_DOMAINS = (
    "cybersecurity",
    "data_ai",
    "software_engineering",
    "systems_networking",
    "cloud_devops",
    "hardware_robotics",
    "technical_support",
)
ANNOTATION_COLUMNS = (
    "relevance_0_3",
    "eligibility_status",
    "reason_positive",
    "reason_negative",
    "evidence_snippet",
    "reviewer",
    "reviewed_at",
    "annotation_source",
    "approval_status",
    "relevance_review_status",
    "eligibility_review_status",
    "eligibility_assessed",
    "eligibility_approved",
    "profile_version",
    "rubric_version",
    "eligibility_followup",
    "disposition",
)
CSV_COLUMNS = (
    "review_number",
    "job_id",
    "split_group_id",
    "title",
    "company",
    "normalized_location",
    "url",
    "source",
    "provider",
    "board_token",
    "source_files",
    "dataset_roles",
    "description_text",
    "sampling_batch",
    "sampling_seed",
    "sampling_stratum",
    "sampling_seniority_estimate",
    "sampling_domain_estimates",
    "posting_type",
    "description_pool_mention_only",
    *ANNOTATION_COLUMNS,
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _stratum(record: dict, *, test: bool = False) -> tuple[str | None, str, list[str]]:
    seniority, domains = estimate_role(
        str(record.get("title") or ""),
        str(record.get("description_text") or ""),
    )
    technical = domains != ["unrelated"]
    if technical and seniority in EARLY_CAREER_LEVELS:
        return "early_career_technical", seniority, domains
    if technical and seniority == "senior":
        return "senior_technical", seniority, domains
    if technical and seniority == "unknown":
        return ("ambiguous_technical" if test else "unknown_seniority_technical"), seniority, domains
    if not technical or domains == ["technical_support"]:
        return "unrelated_weakly_related", seniority, domains
    return None, seniority, domains


def _location_scope(record: dict) -> str:
    location = " ".join(
        str(record.get(key) or "")
        for key in ("normalized_location", "location")
    ).casefold()
    if not location:
        return "unknown"
    us_markers = (
        "united states", "remote us", "u.s.", " usa",
        "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
        "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
        "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
        "maine", "maryland", "massachusetts", "michigan", "minnesota",
        "mississippi", "missouri", "montana", "nebraska", "nevada",
        "new hampshire", "new jersey", "new mexico", "new york", "north carolina",
        "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
        "rhode island", "south carolina", "south dakota", "tennessee", "texas",
        "utah", "vermont", "virginia", "washington", "west virginia",
        "wisconsin", "wyoming", "district of columbia",
    )
    if any(marker in location for marker in us_markers):
        return "us"
    international_markers = (
        "canada", "australia", "united kingdom", "england", "scotland", "wales",
        "ireland", "argentina", "brazil", "mexico", "india", "france", "germany",
        "netherlands", "singapore", "japan", "china", "spain", "poland", "israel",
        "south africa", "new zealand", "italy", "sweden", "switzerland", "uae",
        "united arab emirates", "latam",
    )
    if any(marker in location for marker in international_markers):
        return "international"
    return "unknown"


def _international(record: dict) -> bool:
    return _location_scope(record) == "international"


def _program_title(record: dict) -> bool:
    title = str(record.get("title") or "").casefold()
    return any(marker in title for marker in ("intern", "co-op", "coop", "fellow", "fellowship"))


def _employment_term_priority(record: dict) -> int:
    if _program_title(record):
        return 0
    title = str(record.get("title") or "").casefold()
    if any(marker in title for marker in ("permanent", "full-time", "full time")):
        return 0
    if any(marker in title for marker in ("contract", "temporary", "fixed-term", "fixed term", "seasonal")):
        return 2
    return 1


def _employment_term_label(record: dict) -> str:
    if _program_title(record):
        return "internship_or_fellowship_title"
    priority = _employment_term_priority(record)
    if priority == 0:
        return "explicit_permanent_or_full_time_title"
    if priority == 2:
        return "explicit_temporary_or_contract_title"
    return "not_specified_by_title"


def _group_key(record: dict) -> str:
    return str(record.get("split_group_id") or record["job_id"])


def _prepare_candidates(
    records: list[dict],
    *,
    dataset_role: str,
    test: bool = False,
) -> tuple[dict[str, list[dict]], Counter[str], list[dict]]:
    pools: dict[str, list[dict]] = {key: [] for key in (TEST_TARGETS if test else DEVELOPMENT_TARGETS)}
    skipped: Counter[str] = Counter()
    posting_exclusions = []
    for record in records:
        roles = set(record.get("dataset_roles", []))
        if dataset_role not in roles:
            skipped["wrong_dataset_role"] += 1
            continue
        if not test and ("reserved_test" in roles or record.get("reserved_test_held_out")):
            skipped["reserved_test_or_held_out"] += 1
            continue
        if test and "reserved_test" not in roles:
            skipped["not_reserved_test"] += 1
            continue
        posting = classify_posting(record.get("title"), record.get("description_text"))
        if posting["posting_type"] == "general_application":
            skipped["non_specific_general_application"] += 1
            posting_exclusions.append({
                "job_id": record.get("job_id", ""),
                "title": record.get("title", ""),
                "source_files": record.get("source_files", []),
                "dataset_role": dataset_role,
                "posting_type": posting["posting_type"],
                "exclusion_reason": posting["exclusion_reason"],
            })
            continue
        if posting["posting_type"] == "specialized_pool":
            skipped["specialized_pool_review_only"] += 1
            posting_exclusions.append({
                "job_id": record.get("job_id", ""),
                "title": record.get("title", ""),
                "source_files": record.get("source_files", []),
                "dataset_role": dataset_role,
                "posting_type": posting["posting_type"],
                "exclusion_reason": posting["exclusion_reason"],
            })
            continue
        stratum, seniority, domains = _stratum(record, test=test)
        if stratum is None:
            skipped["outside_requested_strata"] += 1
            continue
        candidate = record.copy()
        candidate["posting_type_estimate"] = posting["posting_type"]
        candidate["description_pool_mention_only"] = posting["description_pool_mention_only"]
        candidate["sampling_stratum"] = stratum
        candidate["sampling_seniority_estimate"] = seniority
        candidate["sampling_domain_estimates"] = domains
        candidate["sampling_heuristic_caveat"] = (
            "Weak title/description estimates for balanced manual sampling only; not relevance "
            "or eligibility labels, predictions, or exclusion decisions."
        )
        if posting["description_pool_mention_only"]:
            candidate["posting_review_flag"] = "pool language appears in description only; title remains a specific job"
        else:
            candidate["posting_review_flag"] = ""
        pools[stratum].append(candidate)
    return pools, skipped, posting_exclusions


def _rank_candidates(pools: dict[str, list[dict]], seed: int) -> dict[str, int]:
    ids = sorted({str(row["job_id"]) for pool in pools.values() for row in pool})
    random.Random(seed).shuffle(ids)
    return {job_id: index for index, job_id in enumerate(ids)}


def _select_from_pool(
    pool: list[dict],
    count: int,
    *,
    selected_ids: set[str],
    selected_groups: set[str],
    employer_counts: Counter[str],
    domain_counts: Counter[str],
    random_rank: dict[str, int],
    employer_cap: int | None = None,
) -> list[dict]:
    chosen = []
    for _ in range(count):
        eligible = [
            row for row in pool
            if str(row["job_id"]) not in selected_ids and _group_key(row) not in selected_groups
            and (
                employer_cap is None
                or employer_counts[str(row.get("company") or "(missing)").strip().casefold()] < employer_cap
            )
        ]
        if not eligible:
            break

        def rank(row: dict) -> tuple:
            company = str(row.get("company") or "(missing)").strip().casefold()
            domains = row["sampling_domain_estimates"]
            matched_priority = [domain for domain in PRIORITY_DOMAINS if domain in domains]
            min_domain_count = min(
                (domain_counts[domain] for domain in matched_priority),
                default=0,
            )
            priority = PRIORITY_DOMAINS.index(matched_priority[0]) if matched_priority else len(PRIORITY_DOMAINS)
            # International program candidates remain selectable; US jobs are a preference only.
            location_penalty = {
                "us": 0,
                "unknown": 1,
                "international": 2,
            }[_location_scope(row)]
            return (
                employer_counts[company],
                min_domain_count,
                priority,
                _employment_term_priority(row),
                location_penalty,
                random_rank[str(row["job_id"])],
            )

        candidate = min(eligible, key=rank)
        chosen.append(candidate)
        job_id = str(candidate["job_id"])
        selected_ids.add(job_id)
        selected_groups.add(_group_key(candidate))
        company = str(candidate.get("company") or "(missing)").strip().casefold()
        employer_counts[company] += 1
        domain_counts.update(
            domain for domain in candidate["sampling_domain_estimates"] if domain != "unrelated"
        )
    return chosen


def _selected_report(
    selected: list[dict],
    targets: dict[str, int],
    eligible_counts: dict[str, int],
    skipped: Counter[str],
) -> dict:
    selected_counts = Counter(row["sampling_stratum"] for row in selected)
    shortfalls = {
        key: max(0, target - selected_counts[key])
        for key, target in targets.items()
        if selected_counts[key] < target
    }
    redistributed = {
        key: max(0, selected_counts[key] - target)
        for key, target in targets.items()
        if selected_counts[key] > target
    }
    employers = Counter(str(row.get("company") or "(missing)").strip() for row in selected)
    domains = Counter(
        domain
        for row in selected
        for domain in row["sampling_domain_estimates"]
        if domain != "unrelated"
    )
    location_counts = Counter(_location_scope(row) for row in selected)
    employment_term_counts = Counter(_employment_term_label(row) for row in selected)
    return {
        "requested_targets": targets,
        "eligible_candidates_by_stratum": eligible_counts,
        "selected_by_stratum": dict(selected_counts),
        "quota_shortfalls": shortfalls,
        "redistributed_extra_selections": redistributed,
        "selected_total": len(selected),
        "employers_selected": dict(sorted(employers.items())),
        "domain_counts_overlap": dict(sorted(domains.items())),
        "selected_by_location_scope": dict(sorted(location_counts.items())),
        "selected_by_title_employment_term_signal": dict(sorted(employment_term_counts.items())),
        "excluded_counts": dict(sorted(skipped.items())),
        "selected_records_with_description_only_pool_mention": sum(
            bool(row.get("description_pool_mention_only")) for row in selected
        ),
    }


def select_development_batches(
    records: list[dict],
    reviewed_pilot_rows: list[dict],
    *,
    seed: int = 42,
) -> tuple[list[list[dict]], dict]:
    """Choose development batches, excluding all prior pilot IDs and represented groups."""
    by_id = {str(record.get("job_id")): record for record in records}
    pilot_ids = {str(row.get("job_id") or "").strip() for row in reviewed_pilot_rows}
    pilot_ids.discard("")
    missing_pilot_ids = sorted(pilot_ids - set(by_id))
    if missing_pilot_ids:
        raise ValueError(f"{len(missing_pilot_ids)} reviewed pilot job IDs are absent from normalized source")
    pilot_groups = {_group_key(by_id[job_id]) for job_id in pilot_ids}

    pools, skipped, posting_exclusions = _prepare_candidates(records, dataset_role="development")
    for pool in pools.values():
        pool[:] = [
            row for row in pool
            if str(row["job_id"]) not in pilot_ids and _group_key(row) not in pilot_groups
        ]
    excluded_prior_ids = len(pilot_ids)
    skipped["previously_reviewed_pilot_id"] += excluded_prior_ids
    skipped["previously_reviewed_pilot_group"] += max(0, sum(
        1 for row in records
        if "development" in row.get("dataset_roles", [])
        and _group_key(row) in pilot_groups
        and str(row.get("job_id")) not in pilot_ids
    ))

    targets = DEVELOPMENT_TARGETS.copy()
    random_rank = _rank_candidates(pools, seed)
    selected_ids: set[str] = set()
    selected_groups: set[str] = set()
    employer_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    selected_by_stratum: dict[str, list[dict]] = {key: [] for key in targets}

    early_international = [
        row for row in pools["early_career_technical"]
        if _international(row) and _program_title(row)
    ]
    selected_by_stratum["early_career_technical"].extend(
        _select_from_pool(
            early_international,
            INTERNATIONAL_EARLY_CAREER_MINIMUM,
            selected_ids=selected_ids,
            selected_groups=selected_groups,
            employer_counts=employer_counts,
            domain_counts=domain_counts,
            random_rank=random_rank,
            employer_cap=DEVELOPMENT_EMPLOYER_CAP,
        )
    )
    for stratum, target in targets.items():
        selected_by_stratum[stratum].extend(
            _select_from_pool(
                pools[stratum],
                target - len(selected_by_stratum[stratum]),
                selected_ids=selected_ids,
                selected_groups=selected_groups,
                employer_counts=employer_counts,
                domain_counts=domain_counts,
                random_rank=random_rank,
                employer_cap=DEVELOPMENT_EMPLOYER_CAP,
            )
        )

    requested_total = sum(targets.values())
    while len(selected_ids) < requested_total:
        order = sorted(
            targets,
            key=lambda key: (
                len(selected_by_stratum[key]) / max(targets[key], 1),
                list(targets).index(key),
            ),
        )
        progressed = False
        for stratum in order:
            extra = _select_from_pool(
                pools[stratum],
                1,
                selected_ids=selected_ids,
                selected_groups=selected_groups,
                employer_counts=employer_counts,
                domain_counts=domain_counts,
                random_rank=random_rank,
                employer_cap=DEVELOPMENT_EMPLOYER_CAP,
            )
            if extra:
                selected_by_stratum[stratum].extend(extra)
                progressed = True
                if len(selected_ids) >= requested_total:
                    break
        if not progressed:
            break

    all_selected = [row for stratum in targets for row in selected_by_stratum[stratum]]
    batches = [[] for _ in DEVELOPMENT_BATCH_SIZES]
    for stratum in targets:
        rows = sorted(
            selected_by_stratum[stratum],
            key=lambda row: random_rank[str(row["job_id"])],
        )
        for row in rows:
            target_batch = min(range(len(batches)), key=lambda index: (len(batches[index]), index))
            batches[target_batch].append(row)
    for index, batch in enumerate(batches):
        random.Random(seed + index + 1).shuffle(batch)
        if len(batch) != DEVELOPMENT_BATCH_SIZES[index] and len(all_selected) == sum(DEVELOPMENT_BATCH_SIZES):
            raise AssertionError("development batch allocation did not match declared sizes")

    eligible_counts = {key: len(pool) for key, pool in pools.items()}
    report = _selected_report(all_selected, targets, eligible_counts, skipped)
    report.update({
        "seed": seed,
        "employer_cap": DEVELOPMENT_EMPLOYER_CAP,
        "sample_method": (
            "Fixed-seed quota strata with deterministic greedy employer/domain balancing; "
            "one posting per normalized split_group_id across all batches."
        ),
        "previous_pilot_ids_excluded": excluded_prior_ids,
        "previous_pilot_groups_excluded": len(pilot_groups),
        "international_early_career_programs_selected": sum(
            _international(row) and _program_title(row)
            for row in selected_by_stratum["early_career_technical"]
        ),
        "international_early_career_programs_target_minimum": INTERNATIONAL_EARLY_CAREER_MINIMUM,
        "international_early_career_programs_eligible": len(early_international),
        "international_early_career_programs_target_shortfall": max(
            0,
            INTERNATIONAL_EARLY_CAREER_MINIMUM
            - sum(
                _international(row) and _program_title(row)
                for row in selected_by_stratum["early_career_technical"]
            ),
        ),
        "international_early_career_programs_available_shortfall": max(
            0,
            INTERNATIONAL_EARLY_CAREER_MINIMUM - len(early_international),
        ),
        "international_early_career_programs_selection_shortfall": max(
            0,
            min(INTERNATIONAL_EARLY_CAREER_MINIMUM, len(early_international))
            - sum(
                _international(row) and _program_title(row)
                for row in selected_by_stratum["early_career_technical"]
            ),
        ),
        "batch_sizes": [len(batch) for batch in batches],
        "batch_strata": [
            dict(Counter(row["sampling_stratum"] for row in batch))
            for batch in batches
        ],
        "heuristic_caveat": (
            "Seniority, domain, posting type, and geography use conservative text signals only; "
            "they are not relevance labels, eligibility decisions, or model predictions."
        ),
        "reviewable_posting_exclusions": posting_exclusions,
    })
    if len({row["job_id"] for row in all_selected}) != len(all_selected):
        raise AssertionError("duplicate job IDs selected")
    if len({_group_key(row) for row in all_selected}) != len(all_selected):
        raise AssertionError("duplicate split groups selected across development batches")
    return batches, report


def select_reserved_test_sample(
    records: list[dict],
    development_batches: list[list[dict]],
    *,
    size: int = 50,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """Select a separately labeled reserved-test review sample; never mixes it into dev data."""
    if size != sum(TEST_TARGETS.values()):
        raise ValueError("reserved-test target strata must sum to the requested sample size")
    pools, skipped, posting_exclusions = _prepare_candidates(
        records,
        dataset_role="reserved_test",
        test=True,
    )
    random_rank = _rank_candidates(pools, seed)
    selected_ids: set[str] = set()
    selected_groups: set[str] = set()
    employer_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    selected_by_stratum: dict[str, list[dict]] = {key: [] for key in TEST_TARGETS}
    for stratum, target in TEST_TARGETS.items():
        selected_by_stratum[stratum] = _select_from_pool(
            pools[stratum],
            target,
            selected_ids=selected_ids,
            selected_groups=selected_groups,
            employer_counts=employer_counts,
            domain_counts=domain_counts,
            random_rank=random_rank,
            employer_cap=TEST_EMPLOYER_CAP,
        )
    selected = [row for stratum in TEST_TARGETS for row in selected_by_stratum[stratum]]
    dev_ids = {str(row["job_id"]) for batch in development_batches for row in batch}
    dev_groups = {_group_key(row) for batch in development_batches for row in batch}
    dev_urls = {
        canonical_url(row.get("url"))
        for batch in development_batches
        for row in batch
        if row.get("url")
    }
    dev_descriptions = {
        description_fingerprint(row.get("description_text"))
        for batch in development_batches
        for row in batch
        if row.get("description_text")
    }
    if any(str(row["job_id"]) in dev_ids for row in selected):
        raise AssertionError("reserved-test sample overlaps development job IDs")
    if any(_group_key(row) in dev_groups for row in selected):
        raise AssertionError("reserved-test sample overlaps development split groups")
    if any(canonical_url(row.get("url")) in dev_urls for row in selected):
        raise AssertionError("reserved-test sample overlaps development URLs")
    if any(
        description_fingerprint(row.get("description_text")) in dev_descriptions
        for row in selected
        if row.get("description_text")
    ):
        raise AssertionError("reserved-test sample overlaps development descriptions")
    if len({_group_key(row) for row in selected}) != len(selected):
        raise AssertionError("duplicate split groups selected in reserved-test sample")
    report = _selected_report(
        selected,
        TEST_TARGETS,
        {key: len(pool) for key, pool in pools.items()},
        skipped,
    )
    report.update({
        "seed": seed,
        "employer_cap": TEST_EMPLOYER_CAP,
        "sample_method": (
            "Reserved-test-only fixed-seed quota sample, balanced by employer/domain; "
            "kept separate from development fitting and validation."
        ),
        "development_overlap_checks": {
            "job_id": 0,
            "split_group_id": 0,
            "canonical_url": 0,
            "normalized_description": 0,
        },
        "heuristic_caveat": (
            "Early-career, unknown-seniority/ambiguous, senior, and unrelated strata use weak "
            "metadata/text signals only; no relevance, eligibility, or model predictions were used."
        ),
        "reviewable_posting_exclusions": posting_exclusions,
    })
    return selected, report


def _review_row(record: dict, index: int, batch_name: str, seed: int) -> dict:
    return {
        "review_number": index,
        "job_id": record["job_id"],
        "split_group_id": record.get("split_group_id", ""),
        "title": record.get("title", ""),
        "company": record.get("company", ""),
        "normalized_location": record.get("normalized_location", ""),
        "url": record.get("url", ""),
        "source": record.get("source", ""),
        "provider": record.get("provider", ""),
        "board_token": record.get("board_token", ""),
        "source_files": "; ".join(record.get("source_files", [])),
        "dataset_roles": "; ".join(record.get("dataset_roles", [])),
        "description_text": record.get("description_text", ""),
        "sampling_batch": batch_name,
        "sampling_seed": seed,
        "sampling_stratum": record["sampling_stratum"],
        "sampling_seniority_estimate": record["sampling_seniority_estimate"],
        "sampling_domain_estimates": "; ".join(record["sampling_domain_estimates"]),
        "posting_type": record.get("posting_type_estimate", "specific_job"),
        "description_pool_mention_only": record.get("description_pool_mention_only", False),
        **{column: "" for column in ANNOTATION_COLUMNS},
    }


def write_sample_pairs(
    outputs: list[tuple[list[dict], str, Path, Path]],
    *,
    seed: int,
) -> list[dict]:
    """Write all named JSONL/CSV pairs without overwriting any existing output."""
    targets = [path for _, _, jsonl_path, csv_path in outputs for path in (jsonl_path, csv_path)]
    if len({path.resolve() for path in targets}) != len(targets):
        raise ValueError("output paths must be unique")
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output: {existing[0]}")

    summaries = []
    for records, batch_name, jsonl_path, csv_path in outputs:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("x", encoding="utf-8") as stream:
            for index, record in enumerate(records, 1):
                row = {
                    **record,
                    "sampling_batch": batch_name,
                    "sampling_seed": seed,
                    **{column: "" for column in ANNOTATION_COLUMNS},
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for index, record in enumerate(records, 1):
                writer.writerow(_review_row(record, index, batch_name, seed))
        summaries.append({
            "batch": batch_name,
            "count": len(records),
            "jsonl": str(jsonl_path),
            "csv": str(csv_path),
        })
    return summaries


def _write_report(path: Path, report: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--reviewed-pilot-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--mode", choices=("all", "development", "test"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    records = _read_jsonl(args.normalized)
    outputs = []
    report = {"seed": args.seed, "normalized_records": len(records)}
    dev_batches: list[list[dict]] = []
    if args.mode in {"all", "development"}:
        dev_batches, dev_report = select_development_batches(
            records,
            _read_csv(args.reviewed_pilot_csv),
            seed=args.seed,
        )
        report["development"] = dev_report
        for index, batch in enumerate(dev_batches, 1):
            base = f"annotation_dev_seed{args.seed}_batch{index:02d}"
            outputs.append((
                batch,
                f"development_batch_{index:02d}",
                args.output_dir / f"{base}.jsonl",
                args.output_dir / f"{base}_review.csv",
            ))
    if args.mode == "all":
        # Test sample isolation is checked against the selected development batches.
        test_rows, test_report = select_reserved_test_sample(records, dev_batches, seed=args.seed)
        report["reserved_test"] = test_report
        base = f"annotation_test_reserved_seed{args.seed}"
        outputs.append((
            test_rows,
            "reserved_test_review",
            args.output_dir / f"{base}.jsonl",
            args.output_dir / f"{base}_review.csv",
        ))
    elif args.mode == "test":
        test_rows, test_report = select_reserved_test_sample(records, [], seed=args.seed)
        report["reserved_test"] = test_report
        base = f"annotation_test_reserved_seed{args.seed}"
        outputs.append((
            test_rows,
            "reserved_test_review",
            args.output_dir / f"{base}.jsonl",
            args.output_dir / f"{base}_review.csv",
        ))
    report_path = args.output_dir / f"annotation_sampling_report_seed{args.seed}_{args.mode}.json"
    all_paths = [
        path
        for _, _, jsonl_path, csv_path in outputs
        for path in (jsonl_path, csv_path)
    ] + [report_path]
    existing = [path for path in all_paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output: {existing[0]}")
    report["outputs"] = write_sample_pairs(outputs, seed=args.seed)
    report["report_path"] = str(report_path)
    _write_report(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
