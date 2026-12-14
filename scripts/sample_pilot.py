"""Create a fixed-seed, development-only review sample without assigning labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random

from scripts.audit_jobs import EARLY_CAREER_LEVELS, estimate_role

SAMPLE_SIZE = 24
EMPLOYER_CAP = 4
STRATUM_QUOTAS = {
    "internship_technical": 4,
    "new_graduate_technical": 4,
    "junior_technical": 2,
    "unknown_seniority_technical": 5,
    "mid_senior_technical": 4,
    "unrelated": 5,
}
LABEL_COLUMNS = (
    "relevance_0_3",
    "eligibility_status",
    "reason_positive",
    "reason_negative",
    "evidence_snippet",
    "reviewer",
    "reviewed_at",
)


def _stratum(record: dict) -> tuple[str, str, list[str]]:
    title = str(record.get("title") or "")
    description = str(record.get("description_text") or "")
    seniority, domains = estimate_role(title, description)
    technical = domains != ["unrelated"]
    if not technical:
        category = "unrelated"
    elif seniority == "internship":
        category = "internship_technical"
    elif seniority == "new_graduate":
        category = "new_graduate_technical"
    elif seniority == "junior":
        category = "junior_technical"
    elif seniority == "unknown":
        category = "unknown_seniority_technical"
    else:
        category = "mid_senior_technical"
    return category, seniority, domains


def select_sample(
    records: list[dict],
    *,
    limit: int = SAMPLE_SIZE,
    seed: int = 42,
    employer_cap: int = EMPLOYER_CAP,
) -> tuple[list[dict], dict]:
    """Select by declared quotas, then redistribute shortfalls among remaining strata."""
    if limit < 1:
        raise ValueError("sample size must be positive")
    if employer_cap < 1:
        raise ValueError("employer cap must be positive")

    quotas = STRATUM_QUOTAS.copy()
    if sum(quotas.values()) != limit:
        raise ValueError("the configured strata quotas must sum to the requested sample size")
    rng = random.Random(seed)
    pools = {stratum: [] for stratum in quotas}
    excluded_reserved = 0
    excluded_non_development = 0
    for record in records:
        roles = set(record.get("dataset_roles", []))
        if record.get("reserved_test_held_out") or "reserved_test" in roles:
            excluded_reserved += 1
            continue
        if "development" not in roles:
            excluded_non_development += 1
            continue
        stratum, seniority, domains = _stratum(record)
        candidate = record.copy()
        candidate["sampling_stratum"] = stratum
        candidate["pilot_sampling_estimates"] = {
            "seniority": seniority,
            "technical_domains": domains,
            "caveat": "Exploratory sampling metadata only; no relevance or eligibility label.",
        }
        pools[stratum].append(candidate)

    random_rank = {}
    for pool in pools.values():
        pool.sort(key=lambda record: record["job_id"])
        rng.shuffle(pool)
        for rank, record in enumerate(pool):
            random_rank[record["job_id"]] = rank

    selected = []
    selected_ids = set()
    selected_groups = set()
    employer_counts = {}
    domain_counts = {}
    selected_by_stratum = {stratum: 0 for stratum in quotas}
    constraint_skips = {"employer_cap": 0, "split_group_already_selected": 0}

    def employer_key(record: dict) -> str:
        return str(record.get("company") or "(missing)").strip().casefold()

    def group_key(record: dict) -> str:
        return str(record.get("split_group_id") or record["job_id"])

    def can_add(record: dict) -> bool:
        if record["job_id"] in selected_ids:
            return False
        if group_key(record) in selected_groups:
            return False
        if employer_counts.get(employer_key(record), 0) >= employer_cap:
            return False
        return True

    def add(record: dict) -> None:
        selected.append(record)
        selected_ids.add(record["job_id"])
        selected_groups.add(group_key(record))
        employer = employer_key(record)
        employer_counts[employer] = employer_counts.get(employer, 0) + 1
        selected_by_stratum[record["sampling_stratum"]] += 1
        for domain in record["pilot_sampling_estimates"]["technical_domains"]:
            if domain != "unrelated":
                domain_counts[domain] = domain_counts.get(domain, 0) + 1

    def choose_from(stratum: str) -> dict | None:
        available = [record for record in pools[stratum] if record["job_id"] not in selected_ids]
        for record in available:
            if group_key(record) in selected_groups:
                constraint_skips["split_group_already_selected"] += 1
            elif employer_counts.get(employer_key(record), 0) >= employer_cap:
                constraint_skips["employer_cap"] += 1
        valid = [record for record in available if can_add(record)]
        if not valid:
            return None
        return min(
            valid,
            key=lambda record: (
                max(
                    (domain_counts.get(domain, 0) for domain in record["pilot_sampling_estimates"]["technical_domains"] if domain != "unrelated"),
                    default=0,
                ),
                employer_counts.get(employer_key(record), 0),
                random_rank[record["job_id"]],
            ),
        )

    # First attempt each target quota; then fill any shortfall from surplus strata.
    for stratum, quota in quotas.items():
        while selected_by_stratum[stratum] < quota:
            candidate = choose_from(stratum)
            if candidate is None:
                break
            add(candidate)

    while len(selected) < limit:
        order = sorted(
            quotas,
            key=lambda stratum: (
                selected_by_stratum[stratum] / max(quotas[stratum], 1),
                list(quotas).index(stratum),
            ),
        )
        progressed = False
        for stratum in order:
            candidate = choose_from(stratum)
            if candidate is None:
                continue
            add(candidate)
            progressed = True
            if len(selected) == limit:
                break
        if not progressed:
            break

    selected_counts = dict(selected_by_stratum)
    shortfalls = {
        stratum: max(0, quota - selected_counts[stratum])
        for stratum, quota in quotas.items()
        if selected_counts[stratum] < quota
    }
    redistributed = {
        stratum: max(0, selected_counts[stratum] - quota)
        for stratum, quota in quotas.items()
        if selected_counts[stratum] > quota
    }
    report = {
        "seed": seed,
        "requested_sample_size": limit,
        "selected_sample_size": len(selected),
        "employer_cap": employer_cap,
        "one_per_split_group": True,
        "input_records": len(records),
        "eligible_development_candidates": sum(map(len, pools.values())),
        "excluded_reserved_test_or_held_out": excluded_reserved,
        "excluded_non_development": excluded_non_development,
        "requested_quotas": quotas,
        "eligible_candidates_by_stratum": {stratum: len(pool) for stratum, pool in pools.items()},
        "selected_by_stratum": selected_counts,
        "quota_shortfalls": shortfalls,
        "redistributed_extra_selections": redistributed,
        "employers_selected": dict(sorted(employer_counts.items())),
        "domain_counts_overlap": dict(sorted(domain_counts.items())),
        "constraint_skip_observations": constraint_skips,
        "limitations": [
            "Strata use weak title/description keywords only and are not annotation labels.",
            "Exact-description groups may reflect shared employer boilerplate rather than duplicate roles.",
            "Employer cap and one-per-group constraints are hard; a short sample is reported rather than silently relaxing them.",
        ],
    }
    return selected, report


def write_sample(
    selected: list[dict],
    jsonl_path: Path,
    csv_path: Path,
    *,
    seed: int = 42,
) -> None:
    if jsonl_path.resolve() == csv_path.resolve():
        raise ValueError("JSONL and CSV output paths must be different")
    existing = [path for path in (jsonl_path, csv_path) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output: {existing[0]}")

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("x", encoding="utf-8") as output:
        for record in selected:
            row = {
                **record,
                "pilot_sample_seed": seed,
                **{column: "" for column in LABEL_COLUMNS},
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    with csv_path.open("x", encoding="utf-8", newline="") as output:
        columns = (
            "job_id",
            "title",
            "company",
            "normalized_location",
            "url",
            "source",
            "provider",
            "board_token",
            "source_files",
            "description_text",
            *LABEL_COLUMNS,
        )
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for record in selected:
            writer.writerow({
                "job_id": record["job_id"],
                "title": record.get("title", ""),
                "company": record.get("company", ""),
                "normalized_location": record.get("normalized_location", ""),
                "url": record.get("url", ""),
                "source": record.get("source", ""),
                "provider": record.get("provider", ""),
                "board_token": record.get("board_token", ""),
                "source_files": "; ".join(record.get("source_files", [])),
                "description_text": record.get("description_text", ""),
                **{column: "" for column in LABEL_COLUMNS},
            })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/career_match_all_sources.normalized.jsonl"),
        help="normalized multi-source JSONL",
    )
    parser.add_argument("--jsonl-output", type=Path, default=Path("data/labels/pilot_jobs.jsonl"))
    parser.add_argument("--csv-output", type=Path, default=Path("data/labels/pilot_review.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--employer-cap", type=int, default=EMPLOYER_CAP)
    args = parser.parse_args(argv)
    with args.input.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    selected, report = select_sample(
        records,
        seed=args.seed,
        employer_cap=args.employer_cap,
    )
    write_sample(selected, args.jsonl_output, args.csv_output, seed=args.seed)
    report["jsonl_output"] = str(args.jsonl_output)
    report["csv_output"] = str(args.csv_output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
