"""Freeze a reproducible, model-independent supplemental development sample."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.sample_annotation_batches import (
    PRIORITY_DOMAINS,
    _group_key,
    _prepare_candidates,
    write_sample_pairs,
)
from src.processing.annotations import canonical_url, description_fingerprint
from src.processing.datasets import read_jsonl
from src.processing.development_pool import read_development_records

TARGETS = {
    "early_career_technical": 12,
    "unknown_seniority_technical": 8,
    "senior_technical": 5,
    "unrelated_weakly_related": 5,
}
SAMPLE_SIZE = 30
EMPLOYER_CAP = 5


def _company(record: dict) -> str:
    return str(record.get("company") or "(missing)").strip().casefold()


def _domains(record: dict) -> list[str]:
    return [
        domain for domain in record["sampling_domain_estimates"]
        if domain in PRIORITY_DOMAINS
    ]


def _candidate_rank(
    record: dict,
    *,
    employer_counts: Counter[str],
    domain_counts: Counter[str],
    random_rank: dict[str, int],
) -> tuple:
    domains = _domains(record)
    return (
        employer_counts[_company(record)],
        min((domain_counts[domain] for domain in domains), default=0),
        sum(domain_counts[domain] for domain in domains),
        random_rank[str(record["job_id"])],
        str(record["job_id"]),
    )


def _exclusion_sets(partitions: dict[str, list[dict]]) -> tuple[set[str], set[str], set[str], set[str]]:
    prior = partitions["train"] + partitions["validation"]
    return (
        {str(row["job_id"]) for row in prior},
        {str(row["split_group_id"]) for row in prior},
        {canonical_url(row.get("canonical_url") or row.get("url")) for row in prior},
        {str(row.get("description_sha256") or "") for row in prior},
    )


def select_supplemental_validation(
    records: list[dict],
    partitions: dict[str, list[dict]],
    *,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """Select one balanced, label-free sample without using model output."""
    labeled_ids, labeled_groups, labeled_urls, labeled_descriptions = _exclusion_sets(partitions)
    eligible_by_stratum, skipped, _ = _prepare_candidates(
        records,
        dataset_role="development",
    )
    skipped_counts: Counter[str] = Counter(skipped)
    candidates: dict[str, list[dict]] = {key: [] for key in TARGETS}
    for stratum, pool in eligible_by_stratum.items():
        for record in pool:
            job_id = str(record["job_id"])
            group_id = _group_key(record)
            url = canonical_url(record.get("url"))
            fingerprint = description_fingerprint(record.get("description_text"))
            if job_id in labeled_ids:
                skipped_counts["previously_labeled_job_id"] += 1
                continue
            if group_id in labeled_groups:
                skipped_counts["previously_labeled_split_group"] += 1
                continue
            if url and url in labeled_urls:
                skipped_counts["previously_labeled_canonical_url"] += 1
                continue
            if fingerprint and fingerprint in labeled_descriptions:
                skipped_counts["previously_labeled_description"] += 1
                continue
            candidates[stratum].append(record)

    all_ids = sorted({
        str(record["job_id"])
        for pool in candidates.values()
        for record in pool
    })
    shuffled = all_ids.copy()
    random.Random(seed).shuffle(shuffled)
    random_rank = {job_id: index for index, job_id in enumerate(shuffled)}
    selected_ids: set[str] = set()
    selected_groups: set[str] = set()
    selected: list[dict] = []
    selected_by_stratum: Counter[str] = Counter()
    employer_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()

    def choose(pool: list[dict], count: int) -> int:
        added = 0
        for _ in range(count):
            eligible = [
                row for row in pool
                if str(row["job_id"]) not in selected_ids
                and _group_key(row) not in selected_groups
                and employer_counts[_company(row)] < EMPLOYER_CAP
            ]
            if not eligible:
                break
            candidate = min(
                eligible,
                key=lambda row: _candidate_rank(
                    row,
                    employer_counts=employer_counts,
                    domain_counts=domain_counts,
                    random_rank=random_rank,
                ),
            )
            selected.append(candidate)
            selected_ids.add(str(candidate["job_id"]))
            selected_groups.add(_group_key(candidate))
            selected_by_stratum[candidate["sampling_stratum"]] += 1
            employer_counts[_company(candidate)] += 1
            domain_counts.update(_domains(candidate))
            added += 1
        return added

    for stratum, target in TARGETS.items():
        choose(candidates[stratum], target)
    while len(selected) < SAMPLE_SIZE:
        progress = False
        for stratum in sorted(
            TARGETS,
            key=lambda key: (
                selected_by_stratum[key] / max(TARGETS[key], 1),
                list(TARGETS).index(key),
            ),
        ):
            if selected_by_stratum[stratum] >= len(candidates[stratum]):
                continue
            if choose(candidates[stratum], 1):
                progress = True
                if len(selected) == SAMPLE_SIZE:
                    break
        if not progress:
            break

    counts = Counter(row["sampling_stratum"] for row in selected)
    report = {
        "sample_id": "supplemental_validation_seed42_v1",
        "seed": seed,
        "requested_total": SAMPLE_SIZE,
        "selected_total": len(selected),
        "target_by_stratum": TARGETS,
        "eligible_candidates_by_stratum": {
            key: len(candidates[key]) for key in TARGETS
        },
        "selected_by_stratum": {key: counts[key] for key in TARGETS},
        "quota_shortfalls": {
            key: max(0, target - counts[key])
            for key, target in TARGETS.items()
            if counts[key] < target
        },
        "selection_method": (
            "Fixed-seed quota strata with greedy employer/domain balancing; "
            "no model predictions or annotation labels used to rank candidates."
        ),
        "employer_cap": EMPLOYER_CAP,
        "selected_employers": dict(sorted(Counter(
            str(row.get("company") or "(missing)").strip()
            for row in selected
        ).items())),
        "selected_domain_counts_overlap": dict(sorted(domain_counts.items())),
        "excluded_counts": dict(sorted(skipped_counts.items())),
        "prior_label_overlap_checks": {
            "job_id": len(selected_ids & labeled_ids),
            "split_group_id": len(selected_groups & labeled_groups),
            "canonical_url": sum(
                canonical_url(row.get("url")) in labeled_urls for row in selected
            ),
            "normalized_description": sum(
                description_fingerprint(row.get("description_text")) in labeled_descriptions
                for row in selected
            ),
        },
        "heuristic_caveat": (
            "Seniority/domain strata are weak text estimates for sample balance only; "
            "they are not relevance labels, eligibility decisions, or model predictions."
        ),
    }
    if len(selected_ids) != len(selected) or len(selected_groups) != len(selected):
        raise AssertionError("supplemental validation IDs/groups are not unique")
    if len(selected) != SAMPLE_SIZE:
        raise ValueError(f"only {len(selected)} of {SAMPLE_SIZE} validation candidates were available")
    return selected, report


def _write_report(path: Path, report: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/splits/development_train_v1.1_seed42.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/splits/development_validation_v1.1_seed42.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    records = read_development_records(args.normalized)
    partitions = {
        "train": read_jsonl(args.train),
        "validation": read_jsonl(args.validation),
    }
    selected, report = select_supplemental_validation(records, partitions, seed=args.seed)
    base = f"supplemental_validation_seed{args.seed}_v1"
    outputs = [(
        selected,
        "supplemental_validation",
        args.output_dir / f"{base}.jsonl",
        args.output_dir / f"{base}_review.csv",
    )]
    report_path = args.output_dir / f"{base}_report.json"
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {report_path}")
    written = write_sample_pairs(outputs, seed=args.seed)
    report["outputs"] = written
    report["report_path"] = str(report_path)
    _write_report(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
