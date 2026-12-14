import json

import numpy as np

from scripts.sample_active_training import (
    _load_labeled_development_rows,
    _selection_signals,
    select_active_training_batches,
)
from scripts.sample_supplemental_validation import select_supplemental_validation
from src.processing.annotations import canonical_url, description_fingerprint
from src.processing.development_pool import iter_development_records


def _record(index: int, stratum: str, *, held_out: bool = False) -> dict:
    title, description = {
        "early_career_technical": (
            "Software Engineer Intern",
            "Build software engineering tools and Python services.",
        ),
        "unknown_seniority_technical": (
            "Security Engineer",
            "Develop cybersecurity monitoring tools.",
        ),
        "senior_technical": (
            "Senior Software Engineer",
            "Lead a software engineering team.",
        ),
        "unrelated_weakly_related": (
            "Account Executive",
            "Manage sales accounts and customer relationships.",
        ),
    }[stratum]
    return {
        "job_id": f"job_{index}",
        "split_group_id": f"group_{index}",
        "dataset_roles": ["development"],
        "reserved_test_held_out": held_out,
        "title": title,
        "company": f"Employer {index % 12}",
        "url": f"https://example.test/jobs/{index}",
        "description_text": f"{description} Unique role {index}.",
        "source_files": ["development.jsonl"],
        "original": {"content": f"<p>{description}</p>"},
    }


def _pool() -> list[dict]:
    records = []
    strata = (
        "early_career_technical",
        "unknown_seniority_technical",
        "senior_technical",
        "unrelated_weakly_related",
    )
    index = 0
    for stratum, count in zip(strata, (24, 16, 10, 10)):
        for _ in range(count):
            records.append(_record(index, stratum))
            index += 1
    return records


def test_supplemental_validation_is_repeatable_diverse_and_disjoint():
    records = _pool()
    prior = records[0]
    prior["split_group_id"] = "prior-group"
    train = [{
        "job_id": prior["job_id"],
        "split_group_id": "prior-group",
        "canonical_url": canonical_url(prior["url"]),
        "description_sha256": description_fingerprint(prior["description_text"]),
    }]
    partitions = {"train": train, "validation": []}

    selected, report = select_supplemental_validation(records, partitions, seed=42)
    repeat, repeat_report = select_supplemental_validation(records, partitions, seed=42)

    assert [row["job_id"] for row in selected] == [row["job_id"] for row in repeat]
    assert report == repeat_report
    assert len(selected) == 30
    assert len({row["job_id"] for row in selected}) == 30
    assert len({row["split_group_id"] for row in selected}) == 30
    assert prior["job_id"] not in {row["job_id"] for row in selected}
    assert report["prior_label_overlap_checks"] == {
        "job_id": 0,
        "split_group_id": 0,
        "canonical_url": 0,
        "normalized_description": 0,
    }
    assert max(report["selected_by_stratum"].values()) <= 12


def test_development_reader_skips_non_development_payload_without_decoding(tmp_path, monkeypatch):
    source = tmp_path / "normalized.jsonl"
    source.write_text(
        json.dumps({
            "job_id": "dev",
            "original": {"content": "public development content"},
            "dataset_roles": ["development"],
            "title": "Engineer",
        }) + "\n"
        + '{"job_id":"test","original":{"content":"SECRET_TEST_PAYLOAD"},'
        '"dataset_roles":["reserved_test"],"broken":not-json}\n'
        + '{"job_id":"heldout-dev","original":{"content":"SECRET_TEST_LINKED"},'
        '"dataset_roles":["development"],"reserved_test_held_out":true,"broken":not-json}\n',
        encoding="utf-8",
    )
    import src.processing.development_pool as development_pool

    original_loads = development_pool.json.loads

    def safe_loads(value, *args, **kwargs):
        if isinstance(value, (str, bytes)) and any(
            secret in str(value)
            for secret in ("SECRET_TEST_PAYLOAD", "SECRET_TEST_LINKED")
        ):
            raise AssertionError("non-development posting payload was decoded")
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(development_pool.json, "loads", safe_loads)
    rows = list(iter_development_records(source))
    assert [row["job_id"] for row in rows] == ["dev"]


def test_active_training_selection_is_repeatable_diverse_and_score_private():
    candidates = []
    for index in range(120):
        base = _record(index, "early_career_technical")
        base["company"] = f"Employer {index % 12}"
        base["sampling_stratum"] = "early_career_technical"
        base["sampling_seniority_estimate"] = "internship"
        base["sampling_domain_estimates"] = ["software_engineering"]
        candidates.append(base)
    candidates[1]["split_group_id"] = candidates[0]["split_group_id"]
    probabilities = np.full((len(candidates), 4), 0.25)
    probabilities[:, 0] = 0.1
    probabilities[:, 1:] = 0.3
    scores = np.linspace(0.1, 2.9, len(candidates))
    mlp_scores = scores[::-1].copy()
    existing = [{
        "job_id": "labeled",
        "company": "Employer 0",
        "relevance_0_3": 3,
    }]

    batches, report = select_active_training_batches(
        candidates,
        scores,
        probabilities,
        mlp_scores,
        labeled_rows=existing,
        seed=42,
    )
    repeat, repeat_report = select_active_training_batches(
        candidates,
        scores,
        probabilities,
        mlp_scores,
        labeled_rows=existing,
        seed=42,
    )

    selected = [row for batch in batches for row in batch]
    assert [row["job_id"] for row in selected] == [
        row["job_id"] for batch in repeat for row in batch
    ]
    assert report == repeat_report
    assert [len(batch) for batch in batches] == [30, 30, 30]
    assert len({row["split_group_id"] for row in selected}) == 90
    assert not any(
        key in row
        for row in selected
        for key in ("tfidf_score", "mlp_score", "entropy", "acquisition_score")
    )
    assert set(report["aggregate_signal_means"]) == {
        "mean_model_score",
        "tfidf_entropy",
        "rank_disagreement",
        "terminology_ambiguity",
        "underrepresented_domain",
        "underrepresented_employer",
        "seeded_random",
    }


def test_active_training_counts_labeled_employers_and_domains_from_source(tmp_path):
    source = _record(0, "early_career_technical")
    source["dataset_roles"] = ["development"]
    source["split_group_id"] = "group-labeled"
    manifest = {
        "job_id": source["job_id"],
        "split_group_id": source["split_group_id"],
        "canonical_url": canonical_url(source["url"]),
        "description_sha256": description_fingerprint(source["description_text"]),
        "dataset_roles": ["development"],
        "relevance_0_3": 3,
        "relevance_approved": True,
    }
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    train_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    validation_path.write_text("", encoding="utf-8")

    train, validation = _load_labeled_development_rows(
        [source], train_path, validation_path
    )

    assert validation == []
    assert train[0]["company"] == source["company"]
    assert train[0]["title"] == source["title"]
    assert train[0]["description_text"] == source["description_text"]


def test_unrelated_candidates_receive_no_underrepresented_domain_bonus():
    unrelated = _record(501, "unrelated_weakly_related")
    probabilities = np.full((1, 4), 0.25)
    _, signals = _selection_signals(
        [unrelated],
        np.asarray([1.5]),
        probabilities,
        np.asarray([1.5]),
        labeled_rows=[_record(502, "early_career_technical")],
        seed=42,
    )

    assert signals["underrepresented_domain"].tolist() == [0.0]
