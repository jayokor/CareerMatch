"""Score one new posting with already-fitted local models; this command never trains."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from src.features.candidate_profile import (
    load_candidate_profile,
    profile_background_text,
    profile_terms,
)
from src.evaluation.ranking import blend_relevance_scores
from src.features.compact_semantic import extract_compact_semantic_features
from src.features.eligibility import assess_eligibility
from src.features.keyword_baseline import score_keywords
from src.features.semantic_embeddings import (
    FrozenSentenceEmbedder,
    build_semantic_features,
    cosine_scores,
)
from src.models.semantic_baseline import SemanticMLPBaseline
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline


def score_new_posting(
    title: str,
    description: str,
    profile: dict,
    *,
    tfidf_model: TfidfLogisticRegressionBaseline | None = None,
    semantic_model: SemanticMLPBaseline | None = None,
    embedder: FrozenSentenceEmbedder | None = None,
) -> dict:
    """Return local ranking scores and separate eligibility assessment."""
    record = {"title": title, "description_text": description}
    terms = profile_terms(profile)
    keyword = score_keywords(
        f"{title}\n\n{description}",
        skills=terms["skills"],
        career_interests=terms["career_interests"],
    )
    result = {
        "keyword_score": float(keyword["score"]),
        "keyword_match_count": len(keyword["matched_terms"]),
        "eligibility": assess_eligibility(record, profile),
    }
    if tfidf_model is not None:
        result["tfidf_expected_relevance"] = float(
            tfidf_model.expected_relevance([record])[0]
        )
    semantic_score = None
    if semantic_model is not None:
        encoder = embedder or FrozenSentenceEmbedder()
        expected = semantic_model.encoder_metadata_ or {}
        expected_name = expected.get("encoder_model") or expected.get("model_name")
        expected_revision = expected.get("encoder_revision") or expected.get("model_revision")
        if expected_name and expected_name != encoder.model_name:
            raise ValueError("the loaded encoder does not match the fitted semantic model")
        if expected_revision and expected_revision != encoder.revision:
            raise ValueError("the loaded encoder does not match the fitted semantic model")
        candidate_vector, _ = encoder.encode_texts([profile_background_text(profile)])
        experiment = semantic_model.experiment_metadata_ or {}
        if experiment.get("experiment") == "nested_development_learning_curve_v4":
            features, pooled_vectors, feature_metadata = extract_compact_semantic_features(
                [record],
                candidate_vector[0],
                profile,
                encoder,
            )
            expected_features = expected.get("feature_names")
            if expected_features and expected_features != feature_metadata["feature_names"]:
                raise ValueError("the loaded compact model feature schema does not match inference")
            result["cosine_similarity"] = float(
                cosine_scores(pooled_vectors, candidate_vector[0])[0]
            )
        else:
            job_vector, _ = encoder.encode_texts([f"{title}\n\n{description}"])
            features = build_semantic_features(job_vector, candidate_vector[0])
            result["cosine_similarity"] = float(
                cosine_scores(job_vector, candidate_vector[0])[0]
            )
        semantic_score = float(semantic_model.predict(features)[0])
        result["semantic_mlp_relevance"] = semantic_score
    if tfidf_model is not None and semantic_score is not None:
        result["hybrid_expected_relevance"] = float(
            blend_relevance_scores(
                [result["tfidf_expected_relevance"]],
                [semantic_score],
                semantic_weight=0.5,
            )[0]
        )
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(os.environ.get("CAREERMATCH_PROFILE", "data/private/candidate_profile.v1.1.json")),
    )
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--tfidf-model", type=Path)
    parser.add_argument("--semantic-model", type=Path)
    parser.add_argument("--skip-tfidf", action="store_true")
    parser.add_argument("--skip-semantic", action="store_true")
    args = parser.parse_args(argv)
    profile = load_candidate_profile(args.profile)
    tfidf_path = args.tfidf_model
    semantic_path = args.semantic_model
    if args.selection_manifest is not None:
        selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
        artifact_dir = args.selection_manifest.parent
        selected_tfidf = artifact_dir / selection["selected_tfidf_model"]
        selected_semantic = artifact_dir / selection["selected_compact_mlp_model"]
        if _sha256_file(selected_tfidf) != selection["selected_tfidf_model_sha256"]:
            raise ValueError("selected TF-IDF artifact hash does not match selection manifest")
        if _sha256_file(selected_semantic) != selection["selected_compact_mlp_model_sha256"]:
            raise ValueError("selected compact MLP artifact hash does not match selection manifest")
        if _sha256_file(args.profile) != selection["profile_sha256"]:
            raise ValueError("candidate profile does not match selected-model manifest")
        tfidf_path = selected_tfidf
        semantic_path = selected_semantic
    tfidf = None if args.skip_tfidf else TfidfLogisticRegressionBaseline.load(
        tfidf_path or Path("data/models/tfidf_dev_v1.1_verified.joblib")
    )
    semantic = None if args.skip_semantic else SemanticMLPBaseline.load(
        semantic_path or Path("data/models/semantic_mlp_dev_v1.1_verified.joblib")
    )
    result = score_new_posting(
        args.title,
        args.description,
        profile,
        tfidf_model=tfidf,
        semantic_model=semantic,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
