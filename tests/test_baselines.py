import numpy as np
import pytest

from src.evaluation.ranking import (
    blend_relevance_scores,
    classification_regression_metrics,
    compare_rankers,
    eligibility_aware_ranking_metrics,
    ndcg_at_k,
    precision_at_k,
)
from src.features.keyword_baseline import normalize_tokens, score_keywords
from src.models.selection import select_c_with_validation
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline


def _records(prefix: str, *, start: int, labels: range) -> list[dict]:
    records = []
    terms = ("network security", "data science", "web software", "robotics hardware")
    for offset, _ in enumerate(labels):
        label = offset % 4
        index = start + offset
        records.append({
            "job_id": f"{prefix}-{index}",
            "split_group_id": f"group-{prefix}-{index}",
            "dataset_roles": ["development"],
            "title": f"Engineer {index}",
            "description_text": f"{terms[label]} role with unique system {index}.",
            "relevance_0_3": label,
            "relevance_approved": True,
        })
    return records


def test_keyword_baseline_uses_exact_tokens_and_returns_continuous_score():
    assert normalize_tokens("JavaScript, C++ and security") == (
        "javascript", "c++", "and", "security"
    )
    result = score_keywords(
        "JavaScript and C++ security work",
        skills=["Java", "C++", "security"],
        career_interests=["cyber security"],
    )
    assert result == {
        "score": 0.5,
        "matched_terms": ["C++", "security"],
    }


def test_tfidf_model_predicts_all_four_probability_columns_and_round_trips(tmp_path):
    train = _records("train", start=0, labels=range(16))
    model = TfidfLogisticRegressionBaseline(C=1.0).fit(train)
    test_rows = _records("validation", start=20, labels=range(4))
    test_rows[0]["description_text"] += " validationonlytoken"
    assert "validationonlytoken" not in model.vectorizer_.vocabulary_
    probabilities = model.predict_proba(test_rows)
    assert probabilities.shape == (4, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(test_rows)).issubset({0, 1, 2, 3})
    expected = model.expected_relevance(test_rows)
    assert np.all((expected >= 0) & (expected <= 3))

    path = tmp_path / "baseline.joblib"
    model.save(path)
    loaded = TfidfLogisticRegressionBaseline.load(path)
    assert np.allclose(loaded.predict_proba(test_rows), probabilities)
    assert np.allclose(loaded.expected_relevance(test_rows), expected)


def test_model_rejects_reserved_test_rows():
    model = TfidfLogisticRegressionBaseline()
    with pytest.raises(ValueError, match="fit or loaded"):
        model.predict(["new posting"])
    with pytest.raises(ValueError, match="reserved-test"):
        model.fit([{
            "title": "Engineer",
            "description_text": "text",
            "dataset_roles": ["reserved_test"],
            "relevance_0_3": 2,
        }])
    with pytest.raises(ValueError, match="two distinct"):
        model.fit(["one labeled class"], [2])

    model.fit(_records("train", start=0, labels=range(8)))
    reserved = {
        "job_id": "test-inference",
        "dataset_roles": ["reserved_test"],
        "title": "Engineer",
        "description_text": "new role",
        "relevance_approved": False,
    }
    future = {
        "job_id": "future-inference",
        "title": "Engineer",
        "description_text": "future role",
    }
    assert model.predict_proba([reserved, future]).shape == (2, 4)


def test_c_selection_fits_train_and_uses_validation_only():
    train = _records("train", start=0, labels=range(16))
    validation = _records("validation", start=30, labels=range(4))
    model, report = select_c_with_validation(train, validation, c_values=(0.1, 1.0), k=4)
    assert model.C in {0.1, 1.0}
    assert report["selection_partition"] == "validation"
    assert report["fit_partition"] == "train"
    assert report["reserved_test_used"] is False
    with pytest.raises(ValueError, match="reserved-test"):
        select_c_with_validation(
            train,
            [{**validation[0], "dataset_roles": ["reserved_test"]}],
        )


def test_ranking_metrics_use_grade_gains_and_stable_ties_on_common_pool():
    relevance = [3, 0, 2]
    ids = ["job-c", "job-a", "job-b"]
    scores = [1.0, 1.0, 0.0]
    assert precision_at_k(relevance, scores, 1, tie_breakers=ids) == 0.0
    assert ndcg_at_k(relevance, scores, 3, tie_breakers=ids) < 1.0
    results = compare_rankers(
        ids,
        relevance,
        {"keyword": scores, "tfidf": [0.2, 0.1, 0.9]},
        k_values=(1, 3),
    )
    assert set(results) == {"keyword", "tfidf"}
    assert results["tfidf"]["precision@1"] == 1.0
    array_result = precision_at_k(
        np.array([3, 0, 2]),
        np.array([1.0, 1.0, 0.0]),
        1,
        tie_breakers=np.array(ids),
    )
    assert array_result == 0.0
    with pytest.raises(ValueError, match="finite"):
        ndcg_at_k([3, 0], [np.nan, 0.0], 2)
    optional = classification_regression_metrics([0, 3], [0, 2], [0.2, 2.5])
    assert optional["accuracy"] == 0.5
    assert optional["mae"] == pytest.approx(0.35)
    with pytest.raises(ValueError, match="common candidate pool"):
        compare_rankers(ids, relevance, {"short": [0.1]})


def test_hybrid_relevance_scores_use_equal_weight_and_validate_inputs():
    assert blend_relevance_scores([0.0, 3.0], [2.0, 1.0]) == [1.0, 2.0]
    with pytest.raises(ValueError, match="same candidate pool"):
        blend_relevance_scores([1.0], [])
    with pytest.raises(ValueError, match="finite"):
        blend_relevance_scores([np.nan], [1.0])
    with pytest.raises(ValueError, match="0..3"):
        blend_relevance_scores([3.1], [1.0])


def test_eligibility_aware_metrics_use_predicted_pool_and_fixed_k_utility():
    result = eligibility_aware_ranking_metrics(
        ["a", "b", "c"],
        [3, 2, 3],
        ["eligible", "uncertain", "ineligible"],
        ["eligible", "uncertain", "ineligible"],
        {"ranker": [0.9, 0.8, 1.0]},
        k_values=(2, 5),
    )
    assert result["candidate_pool"]["retained_after_predicted_eligibility"] == 2
    assert result["candidate_pool"]["coverage"] == pytest.approx(2 / 3)
    assert result["candidate_pool"]["gold_eligibility_used_for_filtering"] is False
    metrics = result["rankers"]["ranker"]
    assert metrics["strict_useful_precision@2"] == 0.5
    assert metrics["uncertain_inclusive_useful_precision@2"] == 1.0
    assert metrics["strict_useful_precision@5"] == 0.2
    assert metrics["recommendation_shortfall@5"] == 3
