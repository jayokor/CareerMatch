import numpy as np
import pytest

from scripts.run_learning_curve import (
    _fit_size,
    _is_imc_pact_2026_form,
    _select_training_size,
    _training_membership,
)


def _row(job_id: str, label: int, description: str) -> dict:
    return {
        "job_id": job_id,
        "split_group_id": f"group-{job_id}",
        "dataset_roles": ["development"],
        "title": f"Engineer {job_id}",
        "description_text": description,
        "relevance_0_3": label,
        "relevance_approved": True,
    }


def test_learning_curve_fit_is_train_only_and_fixed_configuration():
    train = [
        _row(f"train-{index}", index % 4, f"class{index % 4} training token{index}")
        for index in range(16)
    ]
    validation = [
        _row(f"validation-{index}", index % 4, f"class{index % 4} validationonly{index}")
        for index in range(8)
    ]
    train_features = np.arange(16 * 6, dtype=float).reshape(16, 6) / 10
    validation_features = np.arange(8 * 6, dtype=float).reshape(8, 6) / 5 + 100

    report, tfidf, semantic = _fit_size(
        train,
        validation,
        train_features,
        validation_features,
    )

    assert report["status"] == "ready"
    assert report["configuration"]["tfidf_C"] == 10.0
    assert report["configuration"]["compact_mlp_hidden_layer_sizes"] == [4]
    assert report["configuration"]["scaler_fit_rows"] == 16
    assert tfidf.C == 10.0
    assert not any(token.startswith("validationonly") for token in tfidf.vectorizer_.vocabulary_)
    assert semantic.scaler_.mean_ == pytest.approx(train_features.mean(axis=0))
    assert set(report["validation_ranking_metrics"]) == {
        "tfidf_c10",
        "compact_mlp_4_alpha10",
        "hybrid_50_50",
    }


def test_learning_curve_selection_breaks_exact_ties_by_smaller_size():
    curve = {
        "120": {
            "status": "ready",
            "validation_ranking_metrics": {"hybrid_50_50": {"ndcg@10": 0.7}},
        },
        "150": {
            "status": "ready",
            "validation_ranking_metrics": {"hybrid_50_50": {"ndcg@10": 0.8}},
        },
        "180": {
            "status": "ready",
            "validation_ranking_metrics": {"hybrid_50_50": {"ndcg@10": 0.8}},
        },
        "209": {"status": "not_ready"},
    }

    assert _select_training_size(curve) == 150


def test_learning_curve_marks_the_imc_pact_form_for_exclusion():
    assert _is_imc_pact_2026_form({
        "company": "IMC",
        "title": "PACT 2026",
    })
    assert not _is_imc_pact_2026_form({
        "company": "Other Company",
        "title": "PACT 2026",
    })


def test_training_membership_manifest_omits_descriptions_and_tracks_origin():
    rows = [
        {
            "job_id": "base",
            "split_group_id": "group-base",
            "canonical_url": "https://example.test/base",
            "description_sha256": "hash-base",
            "relevance_0_3": 2,
            "relevance_approved": True,
            "profile_version": "v1.1",
            "rubric_version": "pilot_v1.1",
            "description_text": "private source description",
        },
        {
            "job_id": "new",
            "split_group_id": "group-new",
            "canonical_url": "https://example.test/new",
            "description_sha256": "hash-new",
            "relevance_0_3": 3,
            "relevance_approved": True,
            "profile_version": "v1.1",
            "rubric_version": "pilot_v1.1",
            "description_text": "another source description",
        },
    ]

    manifest = _training_membership(rows, {"base"})

    assert [row["training_origin"] for row in manifest] == [
        "frozen_original_training_split",
        "approved_active_training_sample",
    ]
    assert all("description_text" not in row for row in manifest)
