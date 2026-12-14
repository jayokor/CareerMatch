"""Run a one-time final test only after explicit user authorization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from src.evaluation.final_evaluation import (
    evaluate_frozen_test_predictions,
    write_final_evaluation_outputs,
)
from src.evaluation.ranking import blend_relevance_scores
from src.features.candidate_profile import (
    load_candidate_profile,
    profile_background_text,
    profile_terms,
)
from src.features.compact_semantic import extract_compact_semantic_features
from src.features.eligibility import assess_eligibility
from src.features.keyword_baseline import score_keywords
from src.features.semantic_embeddings import FrozenSentenceEmbedder, cosine_scores
from src.models.semantic_baseline import SemanticMLPBaseline
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline
from src.processing.annotations import import_test_annotations
from src.processing.datasets import (
    join_approved_annotations,
    read_jsonl,
)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    *,
    normalized_path: Path,
    test_annotations_path: Path,
    test_sample_path: Path,
    train_path: Path,
    validation_path: Path,
    profile_path: Path,
    tfidf_path: Path,
    mlp_path: Path,
    output_dir: Path,
    authorized: bool = False,
    selection_manifest_path: Path | None = None,
    supplemental_validation_path: Path | None = None,
) -> dict:
    if not authorized:
        raise PermissionError(
            "reserved-test evaluation requires explicit user authorization"
        )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite final evaluation outputs: {output_dir}")
    if selection_manifest_path is None:
        raise ValueError("final evaluation requires a frozen learning-curve selection manifest")
    selection_path = Path(selection_manifest_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("experiment") != "nested_development_learning_curve_v4":
        raise ValueError("selection manifest is not from the frozen v4 development learning curve")
    if selection.get("selection_partition") != "original development validation only":
        raise ValueError("selected model was not chosen solely on the original validation pool")
    if selection.get("reserved_test_used") is not False:
        raise ValueError("selected model metadata indicates reserved-test use")
    if selection.get("profile_version") != "v1.1" or selection.get("rubric_version") != "pilot_v1.1":
        raise ValueError("selected model profile/rubric metadata does not match v1.1")
    artifact_dir = selection_path.parent
    expected_artifacts = {
        "train": (train_path, selection["selected_training_manifest"], selection["selected_training_manifest_sha256"]),
        "tfidf": (tfidf_path, selection["selected_tfidf_model"], selection["selected_tfidf_model_sha256"]),
        "mlp": (mlp_path, selection["selected_compact_mlp_model"], selection["selected_compact_mlp_model_sha256"]),
    }
    for name, (provided_path, relative_path, expected_hash) in expected_artifacts.items():
        frozen_path = (artifact_dir / relative_path).resolve()
        if Path(provided_path).resolve() != frozen_path:
            raise ValueError(f"{name} path does not match the selected-model manifest")
        if _sha256_file(frozen_path) != expected_hash:
            raise ValueError(f"{name} artifact hash differs from the selected-model manifest")
    if _sha256_file(profile_path) != selection["profile_sha256"]:
        raise ValueError("candidate profile does not match selected-model metadata")
    if _sha256_file(validation_path) != selection["original_validation_manifest_sha256"]:
        raise ValueError("original validation manifest differs from selected-model metadata")
    if supplemental_validation_path is None:
        raise ValueError("final evaluation requires the frozen supplemental validation manifest")
    supplemental_validation = read_jsonl(supplemental_validation_path)
    normalized = read_jsonl(normalized_path)
    train = read_jsonl(train_path)
    validation = read_jsonl(validation_path)
    sample = read_jsonl(test_sample_path)
    if len(train) != int(selection["selected_training_size"]):
        raise ValueError("selected training manifest row count differs from selected size")
    if _sha256_file(supplemental_validation_path) != selection["supplemental_validation_manifest_sha256"]:
        raise ValueError("supplemental validation manifest differs from selected-model metadata")
    annotations, import_report = import_test_annotations(
        _read_csv(test_annotations_path),
        normalized,
        annotation_sample=test_sample_path.stem,
        sample_records=sample,
        development_partitions={
            "train": train,
            "validation": validation,
            "supplemental_validation": supplemental_validation,
        },
        expected_sample_size=50,
        expected_profile_version="v1.1",
        expected_rubric_version="pilot_v1.1",
    )
    test = join_approved_annotations(
        normalized,
        annotations,
        expected_role="reserved_test",
    )
    if len(test) != 50:
        raise ValueError(
            f"final evaluation requires all 50 approved reserved-test annotations; found {len(test)}"
        )

    profile = load_candidate_profile(profile_path)
    terms = profile_terms(profile)
    keyword_scores = [
        score_keywords(
            f"{row.get('title', '')}\n\n{row.get('description_text', '')}",
            skills=terms["skills"],
            career_interests=terms["career_interests"],
        )["score"]
        for row in test
    ]
    tfidf_model = TfidfLogisticRegressionBaseline.load(tfidf_path)
    tfidf_experiment = getattr(tfidf_model, "experiment_metadata_", {})
    expected_size = int(selection["selected_training_size"])
    if (
        tfidf_experiment.get("experiment") != "nested_development_learning_curve_v4"
        or tfidf_experiment.get("training_size") != expected_size
        or tfidf_experiment.get("split_id") != selection.get("split_id")
    ):
        raise ValueError("loaded TF-IDF model does not match the selected learning-curve model")
    tfidf_scores = tfidf_model.expected_relevance(test)

    mlp = SemanticMLPBaseline.load(mlp_path)
    embedder = FrozenSentenceEmbedder()
    expected_encoder = (mlp.encoder_metadata_ or {}).get("encoder_revision")
    if expected_encoder and expected_encoder != embedder.revision:
        raise ValueError("loaded encoder does not match the frozen v2 model metadata")
    experiment = mlp.experiment_metadata_ or {}
    if (
        experiment.get("experiment") != "nested_development_learning_curve_v4"
        or experiment.get("training_size") != expected_size
        or experiment.get("split_id") != selection.get("split_id")
        or selection.get("encoder_revision") != embedder.revision
    ):
        raise ValueError("loaded MLP does not match the selected learning-curve model")
    candidate_vector, _ = embedder.encode_texts([profile_background_text(profile)])
    features, pooled_vectors, feature_metadata = extract_compact_semantic_features(
        test,
        candidate_vector[0],
        profile,
        embedder,
    )
    if (
        experiment.get("profile_version") != "v1.1"
        or experiment.get("rubric_version") != "pilot_v1.1"
        or experiment.get("encoder_revision") != embedder.revision
    ):
        raise ValueError("selected model profile/rubric/encoder metadata does not match evaluation")
    if mlp.encoder_metadata_ and mlp.encoder_metadata_.get("feature_names") != feature_metadata.get("feature_names"):
        raise ValueError("selected model feature schema does not match inference features")

    selected_name = f"compact_mlp_n{expected_size}"
    scores = {
        "keyword": keyword_scores,
        "tfidf_c10": tfidf_scores,
        "cosine": cosine_scores(pooled_vectors, candidate_vector[0]),
        selected_name: mlp.predict(features),
    }
    scores["hybrid_50_50"] = blend_relevance_scores(
        tfidf_scores,
        scores[selected_name],
        semantic_weight=0.5,
    )
    assessments = [assess_eligibility(row, profile) for row in test]
    eligibility_predictions = [assessment["status"] for assessment in assessments]
    report = evaluate_frozen_test_predictions(
        train,
        validation,
        test,
        scores,
        eligibility_predictions,
        supplemental_validation=supplemental_validation,
        k_values=(5, 10),
    )
    report["annotation_import"] = import_report
    report["experiment_metadata"] = {
        "profile_version": "v1.1",
        "rubric_version": "pilot_v1.1",
        "split_id": selection["split_id"],
        "selected_training_size": expected_size,
        "encoder_revision": embedder.revision,
        "feature_names": feature_metadata["feature_names"],
        "selection_manifest": str(selection_path),
        "selection_manifest_sha256": _sha256_file(selection_path),
        "model_hashes": {
            "tfidf": _sha256_file(tfidf_path),
            "compact_mlp": _sha256_file(mlp_path),
        },
        "manifest_hashes": {
            "train": _sha256_file(train_path),
            "original_validation": _sha256_file(validation_path),
            "supplemental_validation": _sha256_file(supplemental_validation_path),
            "reserved_test_sample": _sha256_file(test_sample_path),
            "reserved_test_annotations": _sha256_file(test_annotations_path),
        },
        "reserved_test_is_for_final_evaluation_only": True,
    }
    write_final_evaluation_outputs(
        test,
        scores,
        eligibility_predictions,
        report,
        output_dir,
    )
    return {
        "report": report,
        "output_dir": str(output_dir),
        "fit_or_model_selection_performed": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-authorized-final-evaluation",
        action="store_true",
        help="required only after the user explicitly authorizes final test access",
    )
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--test-annotations", type=Path, required=True)
    parser.add_argument("--test-sample", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path, default=Path("data/splits/development_validation_v1.1_seed42.jsonl"))
    parser.add_argument(
        "--supplemental-validation",
        type=Path,
        default=Path("data/labels/supplemental_validation_seed42_v1.jsonl"),
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(os.environ.get("CAREERMATCH_PROFILE", "data/private/candidate_profile.v1.1.json")),
    )
    parser.add_argument("--tfidf-model", type=Path)
    parser.add_argument("--mlp-model", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/final_eval_v4_seed42"))
    args = parser.parse_args(argv)
    if not args.confirm_authorized_final_evaluation:
        parser.error(
            "refusing to access reserved-test data without --confirm-authorized-final-evaluation "
            "after explicit user authorization"
        )
    selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    artifact_dir = args.selection_manifest.parent
    train_path = args.train or artifact_dir / selection["selected_training_manifest"]
    tfidf_path = args.tfidf_model or artifact_dir / selection["selected_tfidf_model"]
    mlp_path = args.mlp_model or artifact_dir / selection["selected_compact_mlp_model"]
    result = run(
        normalized_path=args.normalized,
        test_annotations_path=args.test_annotations,
        test_sample_path=args.test_sample,
        train_path=train_path,
        validation_path=args.validation,
        profile_path=args.profile,
        tfidf_path=tfidf_path,
        mlp_path=mlp_path,
        output_dir=args.output_dir,
        authorized=True,
        selection_manifest_path=args.selection_manifest,
        supplemental_validation_path=args.supplemental_validation,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
