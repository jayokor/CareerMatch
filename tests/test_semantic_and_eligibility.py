import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
import warnings

from src.features.eligibility import assess_eligibility, retain_eligible_candidates
from src.features.compact_semantic import FEATURE_NAMES, extract_compact_semantic_features
from src.features.semantic_embeddings import (
    build_semantic_features,
    chunk_text_on_tokens,
    cosine_scores,
)
from src.models.semantic_baseline import SemanticMLPBaseline, select_feature_mlp
from src.models.tfidf_baseline import TfidfLogisticRegressionBaseline
from scripts.score_job import score_new_posting


class TinyTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token) for token in token_ids)


class TinyBackend:
    def __init__(self):
        self.truncation = {
            "max_length": 4,
            "stride": 0,
            "strategy": "longest_first",
            "direction": "right",
        }

    def no_truncation(self):
        self.truncation = None

    def enable_truncation(self, **settings):
        self.truncation = settings

    def encode(self, text, add_special_tokens=False):
        class Encoded:
            pass

        encoded = Encoded()
        encoded.ids = [ord(character) for character in text]
        if self.truncation:
            encoded.ids = encoded.ids[:self.truncation["max_length"]]
        return encoded


class BackendTokenizer(TinyTokenizer):
    def __init__(self):
        self.backend_tokenizer = TinyBackend()


def test_token_chunking_covers_every_token_and_respects_window():
    tokenizer = TinyTokenizer()
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks, counts = chunk_text_on_tokens(
        tokenizer, text, max_seq_length=10, overlap_tokens=2, safety_margin=0
    )
    reconstructed = chunks[0] + "".join(chunk[2:] for chunk in chunks[1:])
    assert reconstructed == text
    assert max(counts) <= 8
    assert chunks[0] == text[:8]
    assert chunks[1].startswith(text[6:8])
    assert chunks[-1].endswith(text[-8:])
    backend_tokenizer = BackendTokenizer()
    full_chunks, _ = chunk_text_on_tokens(
        backend_tokenizer, text, max_seq_length=10, overlap_tokens=2, safety_margin=0
    )
    assert full_chunks[0] + "".join(chunk[2:] for chunk in full_chunks[1:]) == text
    assert backend_tokenizer.backend_tokenizer.truncation["max_length"] == 4
    with pytest.raises(ValueError, match="overlap"):
        chunk_text_on_tokens(
            tokenizer, text, max_seq_length=10, overlap_tokens=8, safety_margin=0
        )


def test_semantic_features_cosine_and_mlp_round_trip(tmp_path):
    jobs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [-1.0, 0.0]])
    candidate = np.array([1.0, 0.0])
    assert cosine_scores(jobs, candidate)[0] == pytest.approx(1.0)
    features = build_semantic_features(jobs, candidate)
    assert features.shape == (4, 9)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = SemanticMLPBaseline(hidden_layer_sizes=(3,), max_iter=40).fit(
            features, [3, 0, 2, 0]
        )
    predictions = model.predict(features)
    assert np.all((predictions >= 0) & (predictions <= 3))
    path = tmp_path / "semantic.joblib"
    model.save(path)
    loaded = SemanticMLPBaseline.load(path)
    assert np.allclose(loaded.predict(features), predictions)
    with pytest.raises(ValueError, match="finite"):
        model.predict(np.array([[np.inf] * features.shape[1]]))


def test_compact_mlp_selects_only_with_validation_and_fits_scaler_on_train():
    train_X = np.asarray([
        [0.0, 0.1], [0.1, 0.2], [0.2, 0.1], [0.3, 0.2],
        [0.7, 0.8], [0.8, 0.7], [0.9, 0.8], [1.0, 0.9],
    ])
    validation_X = np.asarray([[0.05, 0.1], [0.25, 0.2], [0.75, 0.8], [0.95, 0.9]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model, report = select_feature_mlp(
            train_X,
            [0, 0, 1, 1, 2, 2, 3, 3],
            validation_X,
            [0, 1, 2, 3],
            ["v0", "v1", "v2", "v3"],
            configurations=(((2,), 0.1), ((3,), 1.0)),
        )
    assert model.scaler_.mean_.tolist() == pytest.approx(train_X.mean(axis=0).tolist())
    assert report["fit_partition"] == "train"
    assert report["selection_partition"] == "validation"
    assert report["reserved_test_used"] is False
    assert len(report["configurations"]) == 2


def test_eligibility_requires_explicit_mandatory_conflicts_and_retains_uncertain():
    profile = {
        "eligibility_attributes": {
            "current_enrollment": False,
            "degree_requirement_highest_awarded": "Bachelor's degree",
            "sponsorship_needed": False,
            "us_citizenship": False,
            "current_fulltime_professional_experience_years": None,
            "professional_years_for_matching": None,
            "clearance_status": {"verified_current_status": None},
            "location_required": "",
        },
        "education": [{"degree": "Bachelor's degree", "awarded": "awarded"}],
        "career_goals": {
            "graduation_eligibility_note": "",
            "paid_opportunity_required": True,
        },
    }
    no_requirement = {"title": "Software intern", "description_text": "Training provided"}
    assert assess_eligibility(no_requirement, profile)["status"] == "uncertain"
    no_resolved_requirement = assess_eligibility(
        no_requirement,
        {"career_goals": {"paid_opportunity_required": False}},
    )
    assert no_resolved_requirement["status"] == "uncertain"
    assert any(
        "No applicable mandatory requirement" in reason
        for reason in no_resolved_requirement["reasons"]
    )

    uncertain = {
        "title": "Security Engineer",
        "description_text": (
            "Must have an active security clearance and at least 5 years of "
            "professional experience."
        ),
    }
    assessment = assess_eligibility(uncertain, profile)
    assert assessment["status"] == "uncertain"
    assert "active_clearance" in assessment["checks_performed"]
    assert assessment["evidence"]

    conflicting = {
        "title": "Student Internship",
        "description_text": (
            "Must be currently enrolled. U.S. citizenship required. "
            "This is an unpaid internship."
        ),
    }
    assert assess_eligibility(conflicting, profile)["status"] == "ineligible"
    retained, report = retain_eligible_candidates(
        [no_requirement, conflicting], profile
    )
    assert [row["title"] for row in retained] == ["Software intern"]
    assert report["excluded_ineligible"] == 1


def test_paid_requirement_uses_career_goals_and_unknown_compensation_is_uncertain():
    profile = {
        "eligibility_attributes": {"paid_opportunity_required": False},
        "career_goals": {"paid_opportunity_required": True},
    }
    unpaid = assess_eligibility(
        {"title": "Intern", "description_text": "This is an unpaid internship."},
        profile,
    )
    assert unpaid["status"] == "ineligible"
    assert "compensation" in unpaid["checks_performed"]
    unreported = assess_eligibility(
        {"title": "Intern", "description_text": "Build software with our team."},
        profile,
    )
    assert unreported["status"] == "uncertain"
    assert "compensation" in unreported["checks_performed"]
    paid = assess_eligibility(
        {"title": "Intern", "description_text": "This is a paid internship."},
        profile,
    )
    assert paid["status"] == "eligible"


def test_inactive_verified_clearance_does_not_satisfy_active_requirement():
    profile = {
        "eligibility_attributes": {
            "clearance_status": {"verified_current_status": "inactive"},
        }
    }
    assessment = assess_eligibility(
        {
            "title": "Security Engineer",
            "description_text": "Must have an active security clearance.",
        },
        profile,
    )
    assert assessment["status"] == "ineligible"
    assert any("active clearance" in reason for reason in assessment["reasons"])


def test_missing_authorization_and_timing_facts_remain_uncertain():
    profile = {
        "eligibility_attributes": {
            "work_authorization": "",
            "sponsorship_needed": None,
            "clearance_status": {"verified_current_status": None},
            "location_required": "",
        },
        "career_goals": {"timing_availability": {"summer_internships": ""}},
    }
    authorization = assess_eligibility(
        {
            "title": "Engineer",
            "description_text": "Must be legally authorized to work in the United States.",
        },
        profile,
    )
    assert authorization["status"] == "uncertain"
    clearance = assess_eligibility(
        {
            "title": "Security Engineer",
            "description_text": "Must be able to obtain a security clearance.",
        },
        profile,
    )
    assert clearance["status"] == "uncertain"
    seasonal = assess_eligibility(
        {
            "title": "Summer Software Engineering Intern",
            "description_text": "This internship takes place in summer.",
        },
        profile,
    )
    assert seasonal["status"] == "uncertain"


def test_unclassified_mandatory_condition_stays_uncertain_alongside_resolved_rule():
    profile = {
        "eligibility_attributes": {"current_enrollment": True},
        "career_goals": {"paid_opportunity_required": False},
    }
    assessment = assess_eligibility(
        {
            "title": "Intern",
            "description_text": (
                "Must be currently enrolled and must be able to lift 50 pounds."
            ),
        },
        profile,
    )
    assert assessment["status"] == "uncertain"
    assert "enrollment" in assessment["checks_performed"]
    assert "unclassified_mandatory" in assessment["checks_performed"]


def test_preferred_experience_is_not_a_mandatory_blocker():
    profile = {
        "eligibility_attributes": {
            "current_fulltime_professional_experience_years": None,
            "professional_years_for_matching": None,
        }
    }
    result = assess_eligibility(
        {
            "title": "Junior Engineer",
            "description_text": "2 years of professional experience preferred.",
        },
        profile,
    )
    assert result["status"] == "uncertain"
    assert "experience" not in result["checks_performed"]
    assert not any("experience" in reason.lower() for reason in result["reasons"])


def test_experience_ranges_use_the_lower_mandatory_bound():
    record = {
        "title": "Engineer",
        "description_text": "Must have 2-4 years of professional experience.",
    }
    meets_minimum = assess_eligibility(
        record,
        {"eligibility_attributes": {"current_fulltime_professional_experience_years": 3}},
    )
    below_minimum = assess_eligibility(
        record,
        {"eligibility_attributes": {"current_fulltime_professional_experience_years": 1}},
    )
    assert meets_minimum["status"] == "eligible"
    assert below_minimum["status"] == "ineligible"
    assert "experience" in below_minimum["checks_performed"]


def test_degree_alternatives_accept_the_lowest_explicit_alternative():
    record = {
        "title": "Analyst",
        "description_text": "Bachelor's or Master's degree required.",
    }
    bachelor = assess_eligibility(
        record,
        {"eligibility_attributes": {"degree_requirement_highest_awarded": "Bachelor's degree"}},
    )
    associate = assess_eligibility(
        record,
        {"eligibility_attributes": {"degree_requirement_highest_awarded": "Associate's degree"}},
    )
    assert bachelor["status"] == "eligible"
    assert associate["status"] == "ineligible"


def test_graduation_year_windows_and_enrollment_duration_are_explicit():
    profile = {
        "eligibility_attributes": {"current_enrollment": True},
        "career_goals": {"graduation_eligibility_note": "Expected graduation 2027"},
    }
    in_window = assess_eligibility(
        {
            "title": "Intern",
            "description_text": (
                "Must graduate between 2026 and 2028 and remain enrolled during the internship."
            ),
        },
        profile,
    )
    out_of_window = assess_eligibility(
        {
            "title": "Intern",
            "description_text": "Class of 2029 graduates only.",
        },
        profile,
    )
    assert in_window["status"] == "eligible"
    assert {"graduation_timing", "enrollment"}.issubset(in_window["checks_performed"])
    assert out_of_window["status"] == "ineligible"


def test_country_specific_authorization_does_not_infer_foreign_rights_from_us_citizenship():
    posting = {
        "title": "Engineer",
        "description_text": "Must be legally authorized to work in the United Kingdom.",
    }
    unknown = assess_eligibility(
        posting,
        {"eligibility_attributes": {"us_citizenship": True}},
    )
    authorized = assess_eligibility(
        posting,
        {"eligibility_attributes": {"work_authorization_by_country": {"UK": True}}},
    )
    conflict = assess_eligibility(
        posting,
        {"eligibility_attributes": {"work_authorization_by_country": {"United Kingdom": False}}},
    )
    assert unknown["status"] == "uncertain"
    assert authorized["status"] == "eligible"
    assert conflict["status"] == "ineligible"


def test_explicit_remote_only_constraint_rejects_onsite_location():
    profile = {
        "eligibility_attributes": {
            "location_required": "Remote only",
            "role_open_to_relocation": False,
        },
        "career_goals": {"acceptable_locations": ["United States"]},
    }
    onsite = assess_eligibility(
        {
            "title": "Engineer",
            "normalized_location": "New York, NY",
            "description_text": "On-site role.",
        },
        profile,
    )
    remote = assess_eligibility(
        {
            "title": "Engineer",
            "normalized_location": "Remote US",
            "description_text": "Remote role.",
        },
        profile,
    )
    assert onsite["status"] == "ineligible"
    assert remote["status"] == "eligible"


def test_compact_semantic_features_are_finite_and_small():
    class TinyModel:
        def encode(self, texts, **kwargs):
            return np.asarray([
                [1.0 + str(text).casefold().count("security"),
                 1.0 + str(text).casefold().count("data")]
                for text in texts
            ])

    class TinyEmbedder:
        model_name = "synthetic-encoder"
        revision = "synthetic-revision"
        dimension = 2
        max_seq_length = 16
        model = TinyModel()

        def chunk(self, text, *, overlap_tokens=24):
            return [text], [max(1, len(text.split()))]

        def encode_texts(self, texts, **kwargs):
            vectors = self.model.encode(texts)
            return vectors, {
                "sentence_transformers_version": "synthetic",
                "transformers_version": "synthetic",
                "chunk_tokens": 8,
                "tokenization_safety_margin": 1,
            }

    records = [
        {"title": "Security Engineer", "description_text": "Python security"},
        {"title": "Data Analyst", "description_text": "Data systems"},
    ]
    profile = {
        "skills": [{"name": "Python"}],
        "career_goals": {"special_interests": ["security"]},
    }
    features, pooled, metadata = extract_compact_semantic_features(
        records, np.array([1.0, 0.0]), profile, TinyEmbedder()
    )
    assert features.shape == (2, len(FEATURE_NAMES)) == (2, 6)
    assert pooled.shape == (2, 2)
    assert np.isfinite(features).all()
    assert metadata["feature_count"] == 6
    assert "Python" not in str(metadata)


def test_inference_scores_new_posting_without_training():
    class TinyEmbedder:
        model_name = "test-encoder"
        revision = "test-revision"

        def encode_texts(self, texts):
            return np.tile(np.array([[1.0, 0.0]]), (len(texts), 1)), {}

    profile = {
        "schema_version": 1,
        "skills": [{"name": "Python"}],
        "career_goals": {"special_interests": ["software engineering"]},
        "eligibility_attributes": {"paid_opportunity_required": False},
    }
    tfidf = TfidfLogisticRegressionBaseline().fit(
        ["Python internship", "finance accounting"], [3, 0]
    )
    semantic_features = build_semantic_features(
        np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 0.0])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        semantic = SemanticMLPBaseline(hidden_layer_sizes=(2,), max_iter=40).fit(
            semantic_features, [3, 0]
        )
    result = score_new_posting(
        "Python internship",
        "Build software engineering tools.",
        profile,
        tfidf_model=tfidf,
        semantic_model=semantic,
        embedder=TinyEmbedder(),
    )
    assert 0.0 <= result["keyword_score"] <= 1.0
    assert result["keyword_match_count"] >= 1
    assert "keyword_matched_terms" not in result
    assert 0.0 <= result["tfidf_expected_relevance"] <= 3.0
    assert 0.0 <= result["semantic_mlp_relevance"] <= 3.0
    assert result["hybrid_expected_relevance"] == pytest.approx(
        (result["tfidf_expected_relevance"] + result["semantic_mlp_relevance"]) / 2
    )
    assert result["eligibility"]["status"] == "uncertain"
