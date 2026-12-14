"""Select three score-guided development annotation batches without exposing scores."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
import random
import re

import numpy as np

from scripts.audit_jobs import EARLY_CAREER_LEVELS, estimate_role
from scripts.sample_annotation_batches import (
    _group_key,
    write_sample_pairs,
)
from src.features.candidate_profile import (
    load_candidate_profile,
    profile_background_text,
)
from src.features.compact_semantic import extract_compact_semantic_features
from src.features.semantic_embeddings import FrozenSentenceEmbedder
from src.models.semantic_baseline import SemanticMLPBaseline
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline
from src.processing.annotations import (
    canonical_url,
    classify_posting,
    description_fingerprint,
)
from src.processing.datasets import join_approved_annotations, read_jsonl
from src.processing.development_pool import read_development_records

SAMPLE_SIZE = 90
BATCH_SIZE = 30
GLOBAL_EMPLOYER_CAP = 18
BATCH_EMPLOYER_CAP = 6
SAMPLE_VERSION = "v2"
SIGNAL_WEIGHTS = {
    "mean_model_score": 0.20,
    "tfidf_entropy": 0.18,
    "rank_disagreement": 0.20,
    "terminology_ambiguity": 0.15,
    "underrepresented_domain": 0.12,
    "underrepresented_employer": 0.10,
    "seeded_random": 0.05,
}
TECHNICAL_TERMS = {
    "ai", "api", "aws", "cloud", "cybersecurity", "data", "database", "devops",
    "firmware", "linux", "machine", "network", "python", "robotics", "security",
    "software", "systems",
}
NONTECHNICAL_TITLE = re.compile(
    r"\b(?:account executive|sales|recruiter|recruiting|customer success|"
    r"finance|marketing|human resources|operations|business development)\b",
    re.I,
)
ANNOTATION_OUTPUT_COLUMNS = (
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


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#.]+", text.casefold()))


def _stratum(record: dict) -> tuple[str, str, list[str]]:
    seniority, domains = estimate_role(
        str(record.get("title") or ""),
        str(record.get("description_text") or ""),
    )
    if domains == ["unrelated"] or domains == ["technical_support"]:
        label = "unrelated_weakly_related"
    elif seniority in EARLY_CAREER_LEVELS:
        label = "early_career_technical"
    elif seniority == "senior":
        label = "senior_technical"
    elif seniority == "unknown":
        label = "unknown_seniority_technical"
    else:
        label = "mid_level_technical"
    return label, seniority, domains


def _labeled_overlap_sets(rows: list[dict]) -> tuple[set[str], set[str], set[str], set[str]]:
    return (
        {str(row["job_id"]) for row in rows},
        {str(row["split_group_id"]) for row in rows},
        {
            canonical_url(row.get("canonical_url") or row.get("url"))
            for row in rows
            if canonical_url(row.get("canonical_url") or row.get("url"))
        },
        {
            str(
                row.get("description_sha256")
                or description_fingerprint(row.get("description_text"))
                or ""
            )
            for row in rows
        },
    )


def _eligible_pool(
    records: list[dict],
    prior_rows: list[dict],
    validation_rows: list[dict],
) -> tuple[list[dict], Counter[str]]:
    excluded = Counter()
    prior_ids, prior_groups, prior_urls, prior_descriptions = _labeled_overlap_sets(prior_rows)
    validation_ids, validation_groups, validation_urls, validation_descriptions = (
        _labeled_overlap_sets(validation_rows)
    )
    candidates = []
    seen_ids: set[str] = set()
    for record in records:
        roles = set(record.get("dataset_roles", []))
        if "development" not in roles or "reserved_test" in roles:
            excluded["wrong_or_reserved_dataset_role"] += 1
            continue
        if record.get("reserved_test_held_out"):
            excluded["reserved_test_held_out"] += 1
            continue
        posting = classify_posting(record.get("title"), record.get("description_text"))
        if posting["posting_type"] != "specific_job":
            excluded[f"non_job_{posting['posting_type']}"] += 1
            continue
        job_id = str(record.get("job_id") or "")
        group_id = _group_key(record)
        url = canonical_url(record.get("url"))
        description = description_fingerprint(record.get("description_text"))
        if not job_id or job_id in seen_ids:
            raise ValueError(f"duplicate or empty development job_id: {job_id}")
        seen_ids.add(job_id)
        if job_id in prior_ids or group_id in prior_groups or url in prior_urls or description in prior_descriptions:
            excluded["existing_label_or_group"] += 1
            continue
        if job_id in validation_ids or group_id in validation_groups or url in validation_urls or description in validation_descriptions:
            excluded["supplemental_validation_overlap"] += 1
            continue
        stratum, seniority, domains = _stratum(record)
        candidate = dict(record)
        candidate.update({
            "sampling_stratum": stratum,
            "sampling_seniority_estimate": seniority,
            "sampling_domain_estimates": domains,
            "posting_type_estimate": posting["posting_type"],
            "description_pool_mention_only": posting["description_pool_mention_only"],
        })
        candidates.append(candidate)
    return candidates, excluded


def _rank_percentiles(scores: np.ndarray) -> np.ndarray:
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("model scores must be a finite vector")
    if len(scores) <= 1:
        return np.ones(len(scores), dtype=float)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(len(scores), dtype=float) / (len(scores) - 1)
    return ranks


def _terminology_ambiguity(record: dict) -> float:
    title = str(record.get("title") or "")
    description = str(record.get("description_text") or "")
    if not NONTECHNICAL_TITLE.search(title):
        return 0.0
    title_tokens = _tokens(title)
    body_tokens = _tokens(description)
    body_hits = TECHNICAL_TERMS & body_tokens
    title_hits = TECHNICAL_TERMS & title_tokens
    unexplained_hits = len(body_hits - title_hits)
    return min(1.0, unexplained_hits / 3.0)


def _selection_signals(
    records: list[dict],
    tfidf_scores: np.ndarray,
    tfidf_probabilities: np.ndarray,
    mlp_scores: np.ndarray,
    *,
    labeled_rows: list[dict],
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    count = len(records)
    if not (
        len(tfidf_scores)
        == len(mlp_scores)
        == len(tfidf_probabilities)
        == count
    ):
        raise ValueError("candidate model outputs must align")
    if tfidf_probabilities.shape != (count, 4):
        raise ValueError("TF-IDF probabilities must have four relevance classes")
    if not all(np.isfinite(values).all() for values in (tfidf_scores, mlp_scores, tfidf_probabilities)):
        raise ValueError("active-learning signals must be finite")
    if np.any(tfidf_probabilities < 0) or not np.allclose(tfidf_probabilities.sum(axis=1), 1.0):
        raise ValueError("TF-IDF probabilities must be normalized")

    entropy = -np.sum(
        tfidf_probabilities * np.log(np.clip(tfidf_probabilities, 1e-12, 1.0)),
        axis=1,
    ) / math.log(4)
    rank_disagreement = np.abs(
        _rank_percentiles(tfidf_scores) - _rank_percentiles(mlp_scores)
    )
    mean_model_score = (np.clip(tfidf_scores, 0.0, 3.0) + np.clip(mlp_scores, 0.0, 3.0)) / 6.0

    labeled_employers = Counter(
        str(row.get("company") or "(missing)").strip().casefold()
        for row in labeled_rows
    )
    labeled_domains: Counter[str] = Counter()
    for row in labeled_rows:
        _, _, domains = _stratum(row)
        labeled_domains.update(domain for domain in domains if domain != "unrelated")
    max_employer_count = max(labeled_employers.values(), default=0)
    max_domain_count = max(labeled_domains.values(), default=0)
    candidate_domains = [
        [domain for domain in _stratum(record)[2] if domain != "unrelated"]
        for record in records
    ]
    underrepresented_employer = np.asarray([
        1.0 - labeled_employers[
            str(record.get("company") or "(missing)").strip().casefold()
        ] / max_employer_count
        if max_employer_count else 1.0
        for record in records
    ])
    underrepresented_domain = np.asarray([
        (
            1.0 - min(labeled_domains[domain] for domain in matched_domains) / max_domain_count
            if max_domain_count
            else 1.0
        ) if matched_domains else 0.0
        for matched_domains in candidate_domains
    ])
    terminology = np.asarray([_terminology_ambiguity(record) for record in records])
    rng = random.Random(seed)
    random_component = np.asarray([rng.random() for _ in records])
    signals = {
        "mean_model_score": mean_model_score,
        "tfidf_entropy": np.clip(entropy, 0.0, 1.0),
        "rank_disagreement": np.clip(rank_disagreement, 0.0, 1.0),
        "terminology_ambiguity": terminology,
        "underrepresented_domain": np.clip(underrepresented_domain, 0.0, 1.0),
        "underrepresented_employer": np.clip(underrepresented_employer, 0.0, 1.0),
        "seeded_random": random_component,
    }
    acquisition = sum(SIGNAL_WEIGHTS[name] * values for name, values in signals.items())
    return acquisition, signals


def _select_batches(
    candidates: list[dict],
    acquisition: np.ndarray,
    signals: dict[str, np.ndarray],
) -> tuple[list[list[dict]], dict]:
    if len(candidates) != len(acquisition):
        raise ValueError("candidate scores must align")
    groups = [_group_key(record) for record in candidates]
    ids = [str(record["job_id"]) for record in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate pool contains duplicate job IDs")
    selected_ids: set[str] = set()
    selected_groups: set[str] = set()
    global_employers: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    selected_indices: list[list[int]] = [[] for _ in range(3)]
    relaxations: list[dict] = []

    def domains(index: int) -> list[str]:
        return [
            domain for domain in candidates[index]["sampling_domain_estimates"]
            if domain != "unrelated"
        ]

    for batch_index in range(3):
        batch_employers: Counter[str] = Counter()
        while len(selected_indices[batch_index]) < BATCH_SIZE:
            eligible = []
            for index, record in enumerate(candidates):
                job_id = ids[index]
                group_id = groups[index]
                company = str(record.get("company") or "(missing)").strip().casefold()
                if job_id in selected_ids or group_id in selected_groups:
                    continue
                if global_employers[company] >= GLOBAL_EMPLOYER_CAP:
                    continue
                eligible.append(index)
            capped = [
                index for index in eligible
                if batch_employers[
                    str(candidates[index].get("company") or "(missing)").strip().casefold()
                ] < BATCH_EMPLOYER_CAP
            ]
            if capped:
                eligible = capped
            elif eligible:
                relaxed_cap = BATCH_EMPLOYER_CAP + 1
                eligible = [
                    index for index in eligible
                    if batch_employers[
                        str(candidates[index].get("company") or "(missing)").strip().casefold()
                    ] < relaxed_cap
                ]
                relaxations.append({
                    "batch": batch_index + 1,
                    "batch_employer_cap_relaxed_to": relaxed_cap,
                })
            if not eligible:
                raise ValueError(
                    f"only {sum(map(len, selected_indices))} of {SAMPLE_SIZE} active-training candidates "
                    "satisfy group/employer diversity constraints"
                )

            def dynamic_score(index: int) -> tuple:
                record = candidates[index]
                company = str(record.get("company") or "(missing)").strip().casefold()
                matched_domains = domains(index)
                employer_balance = 1.0 / (1 + global_employers[company])
                domain_balance = (
                    sum(1.0 / (1 + domain_counts[domain]) for domain in matched_domains)
                    / len(matched_domains)
                    if matched_domains
                    else 0.0
                )
                final = (
                    0.82 * float(acquisition[index])
                    + 0.10 * employer_balance
                    + 0.08 * domain_balance
                )
                return (-final, str(record["job_id"]))

            chosen = min(eligible, key=dynamic_score)
            record = candidates[chosen]
            selected_indices[batch_index].append(chosen)
            selected_ids.add(ids[chosen])
            selected_groups.add(groups[chosen])
            company = str(record.get("company") or "(missing)").strip().casefold()
            batch_employers[company] += 1
            global_employers[company] += 1
            domain_counts.update(domains(chosen))

    batches = [
        [dict(candidates[index]) for index in batch]
        for batch in selected_indices
    ]
    selected = [record for batch in batches for record in batch]
    if len(selected) != SAMPLE_SIZE or len({str(row["job_id"]) for row in selected}) != SAMPLE_SIZE:
        raise AssertionError("active training selection must contain 90 unique jobs")
    if len({_group_key(row) for row in selected}) != SAMPLE_SIZE:
        raise AssertionError("active training selection must use unique duplicate groups")

    summary = {
        "batch_sizes": [len(batch) for batch in batches],
        "batch_strata": [
            dict(sorted(Counter(row["sampling_stratum"] for row in batch).items()))
            for batch in batches
        ],
        "batch_employer_counts": [
            dict(sorted(Counter(
                str(row.get("company") or "(missing)").strip()
                for row in batch
            ).items()))
            for batch in batches
        ],
        "selected_strata": dict(sorted(Counter(
            row["sampling_stratum"] for row in selected
        ).items())),
        "selected_domains_overlap": dict(sorted(domain_counts.items())),
        "selected_employers": dict(sorted(Counter(
            str(row.get("company") or "(missing)").strip()
            for row in selected
        ).items())),
        "diversity_relaxations": relaxations,
        "aggregate_signal_means": {
            name: round(float(np.mean([values[index] for batch in selected_indices for index in batch])), 6)
            for name, values in signals.items()
        },
        "weighting": SIGNAL_WEIGHTS,
    }
    return batches, summary


def select_active_training_batches(
    candidates: list[dict],
    tfidf_scores: np.ndarray,
    tfidf_probabilities: np.ndarray,
    mlp_scores: np.ndarray,
    *,
    labeled_rows: list[dict],
    seed: int = 42,
) -> tuple[list[list[dict]], dict]:
    acquisition, signals = _selection_signals(
        candidates,
        tfidf_scores,
        tfidf_probabilities,
        mlp_scores,
        labeled_rows=labeled_rows,
        seed=seed,
    )
    batches, report = _select_batches(candidates, acquisition, signals)
    report["seed"] = seed
    report["strategy"] = (
        "Frozen TF-IDF and compact-MLP expected scores, TF-IDF entropy, score-rank disagreement, "
        "a conservative misleading-terminology signal, historical employer/domain undercoverage, "
        "seeded random exploration, and greedy per-batch/global employer plus duplicate-group limits."
    )
    report["heuristics_are_labels_or_predictions_for_reviewers"] = False
    return batches, report


def _write_report(path: Path, report: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _write_batches(batches: list[list[dict]], output_dir: Path, seed: int) -> list[dict]:
    outputs = []
    for index, batch in enumerate(batches, 1):
        batch_name = f"active_development_batch_{index:02d}"
        base = f"active_train_seed{seed}_batch{index:02d}"
        outputs.append((
            batch,
            batch_name,
            output_dir / f"{base}.jsonl",
            output_dir / f"{base}_review.csv",
        ))
    return write_sample_pairs(outputs, seed=seed)


def _load_labeled_development_rows(
    records: list[dict],
    train_path: Path,
    validation_path: Path,
) -> tuple[list[dict], list[dict]]:
    postings_by_id = {str(row["job_id"]): row for row in records}
    if len(postings_by_id) != len(records):
        raise ValueError("safe development source contains duplicate job_id values")

    def load_partition(path: Path) -> list[dict]:
        manifest = read_jsonl(path)
        try:
            source_rows = [postings_by_id[str(row["job_id"])] for row in manifest]
        except KeyError as exc:
            raise ValueError(
                f"development label is missing from the safe source pool: {exc.args[0]}"
            ) from exc
        return join_approved_annotations(source_rows, manifest)

    return load_partition(train_path), load_partition(validation_path)


def run(
    *,
    normalized_path: Path,
    train_path: Path,
    validation_path: Path,
    supplemental_validation_path: Path,
    profile_path: Path,
    tfidf_path: Path,
    semantic_path: Path,
    output_dir: Path,
    seed: int = 42,
) -> dict:
    supplemental_validation = read_jsonl(supplemental_validation_path)
    if len(supplemental_validation) != 30:
        raise ValueError("active selection requires the frozen 30-row supplemental validation sample")
    base = f"active_train_seed{seed}"
    report_path = output_dir / f"{base}_sampling_report.json"
    output_paths = [report_path]
    for index in range(1, 4):
        output_paths.extend([
            output_dir / f"{base}_batch{index:02d}.jsonl",
            output_dir / f"{base}_batch{index:02d}_review.csv",
        ])
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output: {existing[0]}")

    records = read_development_records(normalized_path)
    train, validation = _load_labeled_development_rows(
        records, train_path, validation_path
    )
    labeled_rows = train + validation
    candidates, excluded = _eligible_pool(records, labeled_rows, supplemental_validation)
    if len(candidates) < SAMPLE_SIZE:
        raise ValueError(f"only {len(candidates)} unlabeled development candidates remain")

    profile = load_candidate_profile(profile_path)
    tfidf_model = TfidfLogisticRegressionBaseline.load(tfidf_path)
    semantic_model = SemanticMLPBaseline.load(semantic_path)
    embedder = FrozenSentenceEmbedder()
    saved_encoder = getattr(semantic_model, "encoder_metadata_", None) or {}
    if saved_encoder.get("encoder_revision") and saved_encoder["encoder_revision"] != embedder.revision:
        raise ValueError("compact MLP and current encoder revisions do not match")
    model_metadata = getattr(semantic_model, "experiment_metadata_", None) or {}
    if model_metadata.get("profile_version") != "v1.1" or model_metadata.get("rubric_version") != "pilot_v1.1":
        raise ValueError("compact MLP does not match the frozen profile/rubric versions")

    tfidf_probabilities = tfidf_model.predict_proba(candidates)
    tfidf_scores = tfidf_probabilities @ np.arange(4, dtype=float)
    candidate_vector, _ = embedder.encode_texts([profile_background_text(profile)])
    features, _, feature_metadata = extract_compact_semantic_features(
        candidates,
        candidate_vector[0],
        profile,
        embedder,
        batch_size=128,
    )
    mlp_scores = semantic_model.predict(features)
    batches, report = select_active_training_batches(
        candidates,
        tfidf_scores,
        tfidf_probabilities,
        mlp_scores,
        labeled_rows=labeled_rows,
        seed=seed,
    )
    selected_ids = {
        str(row["job_id"]) for batch in batches for row in batch
    }
    selected_groups = {
        _group_key(row) for batch in batches for row in batch
    }
    selected_urls = {
        canonical_url(row.get("url"))
        for batch in batches
        for row in batch
        if canonical_url(row.get("url"))
    }
    selected_descriptions = {
        description_fingerprint(row.get("description_text"))
        for batch in batches
        for row in batch
        if description_fingerprint(row.get("description_text"))
    }
    prior_ids, prior_groups, prior_urls, prior_descriptions = _labeled_overlap_sets(labeled_rows)
    validation_ids, validation_groups, validation_urls, validation_descriptions = (
        _labeled_overlap_sets(supplemental_validation)
    )
    report.update({
        "sample_id": f"active_training_seed{seed}_{SAMPLE_VERSION}",
        "sampling_version": SAMPLE_VERSION,
        "supersedes_report": "data/labels/active_train_seed42_sampling_report.json",
        "supersedes_reason": (
            "The retained v1 run incorrectly gave unrelated, unclassified postings "
            "the underrepresented-domain bonus; use only this corrected v2 sample."
        ),
        "requested_total": SAMPLE_SIZE,
        "excluded_counts": dict(sorted(excluded.items())),
        "supplemental_validation_manifest": str(supplemental_validation_path),
        "prior_label_overlap_checks": {
            "job_id": len(selected_ids & prior_ids),
            "split_group_id": len(selected_groups & prior_groups),
            "canonical_url": len(selected_urls & prior_urls),
            "normalized_description": len(selected_descriptions & prior_descriptions),
        },
        "validation_overlap_checks": {
            "job_id": len(selected_ids & validation_ids),
            "split_group_id": len(selected_groups & validation_groups),
            "canonical_url": len(selected_urls & validation_urls),
            "normalized_description": len(selected_descriptions & validation_descriptions),
        },
        "model_provenance": {
            "tfidf_artifact": str(tfidf_path),
            "tfidf_C": tfidf_model.C,
            "compact_mlp_artifact": str(semantic_path),
            "compact_mlp_configuration": {
                "hidden_layer_sizes": list(semantic_model.hidden_layer_sizes),
                "alpha": semantic_model.alpha,
                "solver": semantic_model.solver,
                "feature_count": int(features.shape[1]),
            },
            "encoder_revision": embedder.revision,
            "candidate_feature_extraction_seconds": feature_metadata["elapsed_seconds"],
        },
        "annotation_state": (
            "All 90 rows are unreviewed candidates. Do not fit on these rows until "
            "human-approved relevance labels are imported."
        ),
    })
    if report["prior_label_overlap_checks"] != {
        "job_id": 0,
        "split_group_id": 0,
        "canonical_url": 0,
        "normalized_description": 0,
    }:
        raise AssertionError("active sample overlaps existing labels")
    if report["validation_overlap_checks"] != {
        "job_id": 0,
        "split_group_id": 0,
        "canonical_url": 0,
        "normalized_description": 0,
    }:
        raise AssertionError("active sample overlaps supplemental validation")
    report["outputs"] = _write_batches(batches, output_dir, seed)
    report["report_path"] = str(report_path)
    _write_report(report_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/splits/development_train_v1.1_seed42.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/splits/development_validation_v1.1_seed42.jsonl"))
    parser.add_argument("--supplemental-validation", type=Path, required=True)
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(os.environ.get("CAREERMATCH_PROFILE", "data/private/candidate_profile.v1.1.json")),
    )
    parser.add_argument("--tfidf-model", type=Path, default=Path("data/models/tfidf_dev_v1.1_verified.joblib"))
    parser.add_argument("--semantic-model", type=Path, default=Path("data/models/semantic_mlp_development_v2_seed42_final.joblib"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/labels/active_training_v2"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    report = run(
        normalized_path=args.normalized,
        train_path=args.train,
        validation_path=args.validation,
        supplemental_validation_path=args.supplemental_validation,
        profile_path=args.profile,
        tfidf_path=args.tfidf_model,
        semantic_path=args.semantic_model,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
