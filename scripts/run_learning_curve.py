"""Run nested, train-only development learning curves; report unapproved sizes as not ready."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error

from src.evaluation.ranking import (
    blend_relevance_scores,
    compare_rankers,
)
from src.features.candidate_profile import (
    load_candidate_profile,
    profile_background_text,
    profile_terms,
)
from src.features.compact_semantic import extract_compact_semantic_features
from src.features.keyword_baseline import score_keywords
from src.features.semantic_embeddings import (
    FrozenSentenceEmbedder,
    cosine_scores,
)
from src.models.semantic_baseline import SemanticMLPBaseline
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline
from src.processing.annotations import (
    assert_partitions_disjoint,
    import_annotations,
)
from src.processing.datasets import (
    join_approved_annotations,
    load_development_labeled_partitions,
    read_jsonl,
)
from src.processing.development_pool import read_development_records

TRAIN_SIZES = (120, 150, 180, 209)
BASE_TRAIN_SIZE = 120
VALIDATION_SIZE = 30
ADDITIONAL_TRAIN_SIZE = 89
SUPPLEMENTAL_SAMPLE_SIZE = 30
SPLIT_ID = "development_expanded_group_stratified_seed42_v2"
BASE_SPLIT_ID = "development_group_stratified_seed42_v1.1"
PROFILE_VERSION = "v1.1"
RUBRIC_VERSION = "pilot_v1.1"


def _class_counts(rows: list[dict]) -> dict[str, int]:
    return {
        str(label): sum(int(row["relevance_0_3"]) == label for row in rows)
        for label in range(4)
    }


def _fit_size(
    train_rows: list[dict],
    validation_rows: list[dict],
    train_features: np.ndarray,
    validation_features: np.ndarray,
) -> tuple[dict, TfidfLogisticRegressionBaseline, SemanticMLPBaseline]:
    if not train_rows or not validation_rows:
        raise ValueError("learning-curve training and validation rows must be nonempty")
    if len(train_rows) != len(train_features) or len(validation_rows) != len(validation_features):
        raise ValueError("features must align with their source records")
    if train_features.ndim != 2 or validation_features.ndim != 2:
        raise ValueError("compact features must be two-dimensional")
    if train_features.shape[1] != validation_features.shape[1]:
        raise ValueError("training and validation feature widths must match")
    train_labels = [int(row["relevance_0_3"]) for row in train_rows]
    validation_labels = [int(row["relevance_0_3"]) for row in validation_rows]
    validation_ids = [str(row["job_id"]) for row in validation_rows]

    tfidf = TfidfLogisticRegressionBaseline(C=10.0, random_state=42).fit(
        train_rows,
        train_labels,
    )
    tfidf_train = tfidf.expected_relevance(train_rows)
    tfidf_validation = tfidf.expected_relevance(validation_rows)
    semantic = SemanticMLPBaseline(
        hidden_layer_sizes=(4,),
        alpha=10.0,
        max_iter=2000,
        random_state=42,
        solver="lbfgs",
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        semantic.fit(train_features, train_labels)
    mlp_train = semantic.predict(train_features)
    mlp_validation = semantic.predict(validation_features)
    hybrid_validation = blend_relevance_scores(
        tfidf_validation,
        mlp_validation,
        semantic_weight=0.5,
    )
    rank_metrics = compare_rankers(
        validation_ids,
        validation_labels,
        {
            "tfidf_c10": tfidf_validation,
            "compact_mlp_4_alpha10": mlp_validation,
            "hybrid_50_50": hybrid_validation,
        },
        k_values=(5, 10),
    )
    report = {
        "status": "ready",
        "n_train": len(train_rows),
        "train_class_counts": _class_counts(train_rows),
        "validation_count": len(validation_rows),
        "validation_class_counts": _class_counts(validation_rows),
        "configuration": {
            "tfidf_C": 10.0,
            "tfidf_ngram_range": list(tfidf.ngram_range),
            "compact_mlp_hidden_layer_sizes": [4],
            "compact_mlp_alpha": 10.0,
            "compact_mlp_solver": "lbfgs",
            "compact_mlp_input_dimensions": int(train_features.shape[1]),
            "scaler_fit_rows": int(semantic.scaler_.n_samples_seen_),
            "reserved_test_used": False,
            "model_selection": "none; fixed hyperparameters",
        },
        "train_mse": {
            "tfidf_c10": float(mean_squared_error(train_labels, tfidf_train)),
            "compact_mlp_4_alpha10": float(mean_squared_error(train_labels, mlp_train)),
        },
        "validation_mse": {
            "tfidf_c10": float(mean_squared_error(validation_labels, tfidf_validation)),
            "compact_mlp_4_alpha10": float(
                mean_squared_error(validation_labels, mlp_validation)
            ),
        },
        "validation_ranking_metrics": rank_metrics,
        "fit_warnings": sorted({
            str(item.message) for item in captured
            if issubclass(item.category, ConvergenceWarning)
        }),
    }
    return report, tfidf, semantic


def _write_learning_plots(report: dict, output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = report["learning_curve"]
    ready = [curve[str(size)] for size in TRAIN_SIZES if curve[str(size)]["status"] == "ready"]
    sizes = [item["n_train"] for item in ready]
    if not ready:
        return []

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    metrics = (
        ("precision@5", "Precision@5"),
        ("ndcg@5", "NDCG@5"),
        ("precision@10", "Precision@10"),
        ("ndcg@10", "NDCG@10"),
    )
    for axis, (metric, title) in zip(axes.flat, metrics):
        for ranker in ("tfidf_c10", "compact_mlp_4_alpha10", "hybrid_50_50"):
            axis.plot(
                sizes,
                [
                    item["validation_ranking_metrics"][ranker][metric]
                    for item in ready
                ],
                marker="o",
                label=ranker,
            )
        axis.set(title=title, xlabel="Approved training labels", ylabel=title, ylim=(0, 1.05))
        axis.set_xticks(TRAIN_SIZES)
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize="small")
    for axis in axes.flat:
        for size in TRAIN_SIZES:
            if curve[str(size)]["status"] != "ready":
                axis.annotate(
                    "not ready",
                    (size, 0.96),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    va="top",
                    fontsize=7,
                    color="dimgray",
                )
    metrics_path = output_dir / "learning_curve_ranking.png"
    figure.savefig(metrics_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for ranker, metric_name in (
        ("tfidf_c10", "TF-IDF"),
        ("compact_mlp_4_alpha10", "Compact MLP"),
    ):
        for split in ("train_mse", "validation_mse"):
            axis.plot(
                sizes,
                [item[split][ranker] for item in ready],
                marker="o",
                label=f"{metric_name} {split.replace('_', ' ')}",
            )
    axis.set(
        title="Fixed-configuration relevance MSE",
        xlabel="Approved training labels",
        ylabel="MSE",
    )
    axis.set_xticks(TRAIN_SIZES)
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    loss_path = output_dir / "learning_curve_mse.png"
    figure.savefig(loss_path, dpi=150)
    plt.close(figure)
    return [str(metrics_path), str(loss_path)]


def _read_annotation_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _is_imc_pact_2026_form(record: dict) -> bool:
    company = " ".join(
        str(record.get(key) or "")
        for key in ("company", "company_name", "employer")
    ).casefold()
    title = str(record.get("title") or "").casefold()
    return "imc" in company and "pact" in title and "2026" in title


def _load_reviewed_sample(
    normalized_records: list[dict],
    annotation_path: Path,
    sample_path: Path,
    *,
    expected_count: int,
    exclude_imc_pact_form: bool = False,
) -> tuple[list[dict], dict, list[str]]:
    source_by_id = {str(row["job_id"]): row for row in normalized_records}
    sample_rows = read_jsonl(sample_path)
    sample_ids = [str(row.get("job_id") or "") for row in sample_rows]
    if (
        len(sample_rows) != expected_count
        or "" in sample_ids
        or len(sample_ids) != len(set(sample_ids))
    ):
        raise ValueError(
            f"sample manifest must contain {expected_count} unique job IDs: {sample_path}"
        )
    annotation_rows = _read_annotation_csv(annotation_path)
    annotation_ids = [str(row.get("job_id") or "").strip() for row in annotation_rows]
    if (
        len(annotation_rows) != expected_count
        or "" in annotation_ids
        or len(annotation_ids) != len(set(annotation_ids))
        or set(annotation_ids) != set(sample_ids)
    ):
        raise ValueError(
            f"reviewed CSV must contain exactly the declared sample membership: {annotation_path}"
        )
    source_rows = []
    for job_id in sample_ids:
        source = source_by_id.get(job_id)
        if source is None:
            raise ValueError(
                f"development sample job_id {job_id} is absent from normalized source"
            )
        source_rows.append(source)

    excluded_ids = [
        str(row["job_id"])
        for row in source_rows
        if exclude_imc_pact_form and _is_imc_pact_2026_form(row)
    ]
    excluded_set = set(excluded_ids)
    rows_for_import = [
        row for row in annotation_rows
        if str(row.get("job_id") or "").strip() not in excluded_set
    ]
    imported, import_report = import_annotations(
        rows_for_import,
        source_rows,
        annotation_sample=str(sample_path),
        sample_records=sample_rows,
        dataset_role="development",
        expected_profile_version=PROFILE_VERSION,
        expected_rubric_version=RUBRIC_VERSION,
    )
    joined = join_approved_annotations(source_rows, imported)
    return joined, {
        "sample_manifest": str(sample_path),
        "sample_manifest_sha256": _sha256_file(sample_path),
        "annotation_csv": str(annotation_path),
        "annotation_csv_sha256": _sha256_file(annotation_path),
        "sample_count": len(sample_rows),
        "explicitly_excluded_job_ids": sorted(excluded_ids),
        "approved_relevance_count": len(joined),
        "import_report": import_report,
    }, excluded_ids


def _load_active_training_labels(
    normalized_records: list[dict],
    annotation_paths: list[Path],
    sample_paths: list[Path],
) -> tuple[list[dict], list[dict]]:
    if len(annotation_paths) != 3 or len(sample_paths) != 3:
        raise ValueError("exactly three reviewed active-training CSV/sample pairs are required")
    additions: list[dict] = []
    import_reports = []
    excluded_ids = []
    for annotation_path, sample_path in zip(annotation_paths, sample_paths):
        batch, import_report, excluded = _load_reviewed_sample(
            normalized_records,
            annotation_path,
            sample_path,
            expected_count=30,
            exclude_imc_pact_form=True,
        )
        additions.extend(batch)
        import_reports.append(import_report)
        excluded_ids.extend(excluded)
    if len(excluded_ids) != 1:
        raise ValueError(
            "expected exactly one IMC PACT 2026 conference-form exclusion; "
            f"found {len(excluded_ids)}"
        )
    if len(additions) != ADDITIONAL_TRAIN_SIZE:
        raise ValueError(
            f"expected {ADDITIONAL_TRAIN_SIZE} approved additional training rows; "
            f"found {len(additions)}"
        )
    job_ids = [str(row.get("job_id") or "") for row in additions]
    groups = [str(row.get("split_group_id") or "") for row in additions]
    if "" in job_ids or len(job_ids) != len(set(job_ids)):
        raise ValueError("active-training annotations must have unique nonempty job IDs")
    if "" in groups or len(groups) != len(set(groups)):
        raise ValueError("active-training annotations must have unique nonempty split groups")
    return additions, import_reports


def _write_jsonl_exclusive(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_membership(rows: list[dict], base_train_ids: set[str]) -> list[dict]:
    return [
        {
            "job_id": str(row["job_id"]),
            "split_group_id": str(row["split_group_id"]),
            "canonical_url": str(row.get("canonical_url") or ""),
            "description_sha256": str(row.get("description_sha256") or ""),
            "relevance_0_3": int(row["relevance_0_3"]),
            "relevance_approved": bool(row.get("relevance_approved")),
            "profile_version": str(row.get("profile_version") or ""),
            "rubric_version": str(row.get("rubric_version") or ""),
            "annotation_sample": str(row.get("annotation_sample") or ""),
            "sampling_batch": str(row.get("sampling_batch") or ""),
            "training_origin": (
                "frozen_original_training_split"
                if str(row["job_id"]) in base_train_ids
                else "approved_active_training_sample"
            ),
        }
        for row in rows
    ]


def _select_training_size(curve: dict[str, dict]) -> int:
    ready = [
        int(size) for size, result in curve.items()
        if result.get("status") == "ready"
    ]
    if not ready:
        raise ValueError("no completed training size is available for model selection")
    return max(
        ready,
        key=lambda size: (
            float(
                curve[str(size)]["validation_ranking_metrics"]
                ["hybrid_50_50"]["ndcg@10"]
            ),
            -size,
        ),
    )


def run(
    *,
    normalized_path: Path,
    train_path: Path,
    validation_path: Path,
    profile_path: Path,
    additional_annotations: list[Path],
    sample_manifests: list[Path],
    supplemental_validation_annotations: Path,
    supplemental_validation_manifest: Path,
    output_dir: Path,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite learning-curve output directory: {output_dir}")
    started = time.perf_counter()
    partitions = load_development_labeled_partitions(
        normalized_path,
        train_path=train_path,
        validation_path=validation_path,
    )
    train = partitions["train"]
    validation = partitions["validation"]
    if len(train) != BASE_TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError("the learning curve requires the frozen 120/30 development split")
    for row in train + validation:
        if row.get("profile_version") != PROFILE_VERSION or row.get("rubric_version") != RUBRIC_VERSION:
            raise ValueError("base split labels do not match the frozen profile/rubric versions")

    normalized = read_development_records(normalized_path)
    additions, import_reports = _load_active_training_labels(
        normalized,
        additional_annotations,
        sample_manifests,
    )
    supplemental_validation, validation_import_report, excluded = _load_reviewed_sample(
        normalized,
        supplemental_validation_annotations,
        supplemental_validation_manifest,
        expected_count=SUPPLEMENTAL_SAMPLE_SIZE,
    )
    if excluded or len(supplemental_validation) != SUPPLEMENTAL_SAMPLE_SIZE:
        raise ValueError("supplemental validation must contain exactly 30 approved job labels")
    assert_partitions_disjoint({
        "original_train": train,
        "original_validation": validation,
        "active_training_v2": additions,
        "supplemental_validation": supplemental_validation,
    })

    profile = load_candidate_profile(profile_path)
    embedder = FrozenSentenceEmbedder()
    candidate_vector, candidate_metadata = embedder.encode_texts(
        [profile_background_text(profile)]
    )
    rows_by_size = train + validation + additions + supplemental_validation
    features, pooled_vectors, feature_metadata = extract_compact_semantic_features(
        rows_by_size,
        candidate_vector[0],
        profile,
        embedder,
    )
    feature_by_id = {
        str(row["job_id"]): features[index]
        for index, row in enumerate(rows_by_size)
    }
    vectors_by_id = {
        str(row["job_id"]): pooled_vectors[index]
        for index, row in enumerate(rows_by_size)
    }
    validation_ids = [str(row["job_id"]) for row in validation]
    validation_labels = [int(row["relevance_0_3"]) for row in validation]
    validation_features = np.vstack([feature_by_id[job_id] for job_id in validation_ids])
    validation_vectors = np.vstack([vectors_by_id[job_id] for job_id in validation_ids])
    terms = profile_terms(profile)
    keyword_validation = np.asarray([
        score_keywords(
            f"{row.get('title', '')}\n\n{row.get('description_text', '')}",
            skills=terms["skills"],
            career_interests=terms["career_interests"],
        )["score"]
        for row in validation
    ])
    cosine_validation = cosine_scores(validation_vectors, candidate_vector[0])

    curve: dict[str, dict] = {}
    models_by_size: dict[int, tuple[list[dict], TfidfLogisticRegressionBaseline, SemanticMLPBaseline]] = {}
    for size in TRAIN_SIZES:
        required_additions = size - BASE_TRAIN_SIZE
        if required_additions > len(additions):
            curve[str(size)] = {
                "status": "not_ready",
                "n_train_required": size,
                "additional_approved_required": required_additions,
                "additional_approved_available": len(additions),
                "reason": "not enough human-approved labels from the frozen active-training samples",
            }
            continue
        size_train = train + additions[:required_additions]
        size_features = np.vstack([
            feature_by_id[str(row["job_id"])] for row in size_train
        ])
        size_started = time.perf_counter()
        size_report, tfidf_model, semantic_model = _fit_size(
            size_train,
            validation,
            size_features,
            validation_features,
        )
        size_report["runtime_seconds"] = round(time.perf_counter() - size_started, 3)
        size_report["training_manifest_count"] = len(size_train)
        models_by_size[size] = (size_train, tfidf_model, semantic_model)
        if size == BASE_TRAIN_SIZE:
            scores = {
                "keyword": keyword_validation,
                "tfidf_c10": tfidf_model.expected_relevance(validation),
                "cosine": cosine_validation,
                "compact_mlp_v2": semantic_model.predict(validation_features),
            }
            scores["hybrid_50_50"] = blend_relevance_scores(
                scores["tfidf_c10"],
                scores["compact_mlp_v2"],
                semantic_weight=0.5,
            )
            size_report["four_baseline_and_hybrid_comparison"] = compare_rankers(
                validation_ids,
                validation_labels,
                scores,
                k_values=(5, 10),
            )
        curve[str(size)] = size_report

    selected_size = _select_training_size(curve)
    selected_train, selected_tfidf, selected_semantic = models_by_size[selected_size]
    supplemental_ids = [str(row["job_id"]) for row in supplemental_validation]
    supplemental_labels = [int(row["relevance_0_3"]) for row in supplemental_validation]
    supplemental_features = np.vstack([
        feature_by_id[job_id] for job_id in supplemental_ids
    ])
    supplemental_vectors = np.vstack([
        vectors_by_id[job_id] for job_id in supplemental_ids
    ])
    supplemental_keyword = np.asarray([
        score_keywords(
            f"{row.get('title', '')}\n\n{row.get('description_text', '')}",
            skills=terms["skills"],
            career_interests=terms["career_interests"],
        )["score"]
        for row in supplemental_validation
    ])
    supplemental_tfidf = selected_tfidf.expected_relevance(supplemental_validation)
    supplemental_mlp = selected_semantic.predict(supplemental_features)
    supplemental_scores = {
        "keyword": supplemental_keyword,
        "tfidf_c10": supplemental_tfidf,
        "cosine": cosine_scores(supplemental_vectors, candidate_vector[0]),
        f"selected_compact_mlp_n{selected_size}": supplemental_mlp,
        "hybrid_50_50": blend_relevance_scores(
            supplemental_tfidf,
            supplemental_mlp,
            semantic_weight=0.5,
        ),
    }
    supplemental_metrics = compare_rankers(
        supplemental_ids,
        supplemental_labels,
        supplemental_scores,
        k_values=(5, 10),
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    base_train_ids = {str(row["job_id"]) for row in train}
    profile_hash = _sha256_file(profile_path)
    model_artifacts = {}
    for size, (size_train, tfidf_model, semantic_model) in models_by_size.items():
        membership_path = output_dir / f"train_membership_n{size}.jsonl"
        membership_rows = _training_membership(size_train, base_train_ids)
        _write_jsonl_exclusive(membership_path, membership_rows)
        membership_hash = _sha256_file(membership_path)
        experiment_metadata = {
            "experiment": "nested_development_learning_curve_v4",
            "training_size": size,
            "split_id": SPLIT_ID,
            "base_split_id": BASE_SPLIT_ID,
            "profile_version": PROFILE_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "profile_sha256": profile_hash,
            "train_manifest": membership_path.name,
            "train_manifest_sha256": membership_hash,
            "encoder_revision": feature_metadata["encoder_revision"],
            "feature_names": feature_metadata["feature_names"],
            "selected_by_original_validation": size == selected_size,
        }
        tfidf_model.experiment_metadata_ = experiment_metadata
        semantic_model.experiment_metadata_ = experiment_metadata
        semantic_model.encoder_metadata_ = feature_metadata
        tfidf_path = output_dir / f"tfidf_n{size}.joblib"
        semantic_path = output_dir / f"compact_mlp_n{size}.joblib"
        tfidf_model.save(tfidf_path)
        semantic_model.save(semantic_path)
        model_artifacts[str(size)] = {
            "training_manifest": membership_path.name,
            "training_manifest_sha256": membership_hash,
            "tfidf_model": tfidf_path.name,
            "tfidf_model_sha256": _sha256_file(tfidf_path),
            "compact_mlp_model": semantic_path.name,
            "compact_mlp_model_sha256": _sha256_file(semantic_path),
        }
        curve[str(size)]["artifacts"] = model_artifacts[str(size)]

    selection_metric = float(
        curve[str(selected_size)]["validation_ranking_metrics"]
        ["hybrid_50_50"]["ndcg@10"]
    )
    selection_manifest = {
        "experiment": "nested_development_learning_curve_v4",
        "selected_training_size": selected_size,
        "selection_rule": (
            "highest hybrid_50_50 NDCG@10 on the unchanged original validation pool; "
            "exact ties select the smaller training size"
        ),
        "selection_partition": "original development validation only",
        "selected_hybrid_ndcg@10": selection_metric,
        "selected_training_manifest": model_artifacts[str(selected_size)]["training_manifest"],
        "selected_training_manifest_sha256": model_artifacts[str(selected_size)]["training_manifest_sha256"],
        "selected_tfidf_model": model_artifacts[str(selected_size)]["tfidf_model"],
        "selected_tfidf_model_sha256": model_artifacts[str(selected_size)]["tfidf_model_sha256"],
        "selected_compact_mlp_model": model_artifacts[str(selected_size)]["compact_mlp_model"],
        "selected_compact_mlp_model_sha256": model_artifacts[str(selected_size)]["compact_mlp_model_sha256"],
        "split_id": SPLIT_ID,
        "base_split_id": BASE_SPLIT_ID,
        "profile_version": PROFILE_VERSION,
        "profile_sha256": profile_hash,
        "rubric_version": RUBRIC_VERSION,
        "encoder_revision": feature_metadata["encoder_revision"],
        "feature_metadata": feature_metadata,
        "configs": curve[str(selected_size)]["configuration"],
        "original_validation_manifest": str(validation_path),
        "original_validation_manifest_sha256": _sha256_file(validation_path),
        "base_training_manifest": str(train_path),
        "base_training_manifest_sha256": _sha256_file(train_path),
        "supplemental_validation_manifest": str(supplemental_validation_manifest),
        "supplemental_validation_manifest_sha256": _sha256_file(
            supplemental_validation_manifest
        ),
        "annotation_inputs": {
            "active_training_batches": import_reports,
            "supplemental_validation": validation_import_report,
        },
        "reserved_test_used": False,
    }
    selection_path = output_dir / "selection_manifest.json"
    selection_path.write_text(
        json.dumps(selection_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = {
        "experiment": "nested_development_learning_curve_v4",
        "profile_version": PROFILE_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "split_id": SPLIT_ID,
        "base_train_count": len(train),
        "fixed_validation_count": len(validation),
        "base_train_class_counts": _class_counts(train),
        "fixed_validation_class_counts": _class_counts(validation),
        "additional_approved_count": len(additions),
        "additional_annotation_imports": import_reports,
        "supplemental_validation_import": validation_import_report,
        "learning_curve": curve,
        "selected_model": selection_manifest,
        "supplemental_validation_no_tuning_check": {
            "sample_manifest": str(supplemental_validation_manifest),
            "annotation_csv": str(supplemental_validation_annotations),
            "candidate_count": len(supplemental_validation),
            "class_counts": _class_counts(supplemental_validation),
            "included_in_training_or_model_selection": False,
            "ranker_metrics": supplemental_metrics,
            "selection_partition": "original development validation only",
        },
        "validation_pool": "the unchanged original 30-row group-aware development validation manifest",
        "supplemental_validation_pool": "separate frozen 30-row development sample; scored only after model selection",
        "ndcg_gain": "2^relevance - 1; logarithmic discount",
        "precision_denominator": "min(k, candidate_pool_size)",
        "hybrid_definition": "0.5 * TF-IDF expected relevance + 0.5 * compact MLP predicted relevance",
        "hybrid_prediction_policy": "fixed equal weights; no hyperparameter selection",
        "feature_metadata": {
            **feature_metadata,
            "candidate_embedding_elapsed_seconds": candidate_metadata["elapsed_seconds"],
        },
        "model_artifact_directory": str(output_dir),
        "profile_sha256": profile_hash,
        "reserved_test_used": False,
        "test_labels_or_outcomes_accessed": False,
        "gold_eligibility_used_for_filtering_or_features": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    report["plots"] = _write_learning_plots(report, output_dir)
    report_path = output_dir / "learning_curve_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
    parser.add_argument("--additional-annotations", type=Path, action="append", default=[])
    parser.add_argument("--sample-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--supplemental-validation-annotations",
        type=Path,
        default=Path("data/labels/supplemental_validation_seed42_v1_reviewed.csv"),
    )
    parser.add_argument(
        "--supplemental-validation-manifest",
        type=Path,
        default=Path("data/labels/supplemental_validation_seed42_v1.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/development_learning_curve_v4_seed42"))
    args = parser.parse_args(argv)
    result = run(
        normalized_path=args.normalized,
        train_path=args.train,
        validation_path=args.validation,
        profile_path=args.profile,
        additional_annotations=args.additional_annotations,
        sample_manifests=args.sample_manifest,
        supplemental_validation_annotations=args.supplemental_validation_annotations,
        supplemental_validation_manifest=args.supplemental_validation_manifest,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
