import csv
import json
from pathlib import Path

import pytest

from scripts.sample_annotation_batches import (
    ANNOTATION_COLUMNS,
    select_development_batches,
    select_reserved_test_sample,
    write_sample_pairs,
)


def _record(index: int, role: str, *, dataset_role: str = "development", company: str | None = None) -> dict:
    titles = {
        "early": "Software Engineer Intern",
        "unknown": "Security Engineer",
        "senior": "Senior Software Engineer",
        "unrelated": "Account Executive",
    }
    descriptions = {
        "early": "Build software and Python tools with an engineering team.",
        "unknown": "Develop cybersecurity tools and security monitoring.",
        "senior": "Lead software engineering and architecture for systems.",
        "unrelated": "Manage customer relationships, accounts, and sales targets.",
    }
    location = "Buenos Aires, Argentina" if role == "early" and index % 8 == 0 else "California, United States"
    return {
        "job_id": f"job_{dataset_role}_{index}",
        "split_group_id": f"group_{dataset_role}_{index}",
        "dataset_roles": [dataset_role],
        "reserved_test_held_out": dataset_role == "reserved_test",
        "source_files": ["dev.jsonl" if dataset_role == "development" else "test.jsonl"],
        "title": titles[role],
        "company": company or f"Employer {index % 9}",
        "location": location,
        "normalized_location": location.casefold(),
        "url": f"https://example.test/jobs/{dataset_role}/{index}",
        "source": "greenhouse",
        "provider": "greenhouse",
        "board_token": f"board-{index % 9}",
        "description_text": f"{descriptions[role]} Unique posting number {dataset_role}-{index}.",
        "original": {"content": f"<p>{descriptions[role]}</p>"},
    }


def _development_pool() -> list[dict]:
    records = []
    records.extend(_record(i, "early") for i in range(75))
    records.extend(_record(i, "unknown") for i in range(100, 160))
    records.extend(_record(i, "senior") for i in range(200, 230))
    records.extend(_record(i, "unrelated") for i in range(300, 330))
    records.append(_record(400, "unknown", company="Employer special"))
    records[-1]["title"] = "Software Engineering Talent Pool"
    records.append(_record(401, "unknown", company="Employer boilerplate"))
    records[-1]["description_text"] += " Join our talent network for future opportunities."
    records.append(_record(402, "unknown", company="Employer general"))
    records[-1]["title"] = "Don't see a fit? Fill out a general application!"
    return records


def _test_pool() -> list[dict]:
    records = []
    records.extend(_record(i, "early", dataset_role="reserved_test") for i in range(30))
    records.extend(_record(i, "unknown", dataset_role="reserved_test") for i in range(30, 55))
    records.extend(_record(i, "senior", dataset_role="reserved_test") for i in range(55, 80))
    records.extend(_record(i, "unrelated", dataset_role="reserved_test") for i in range(80, 105))
    return records


def test_development_batches_are_repeatable_group_disjoint_and_exclude_prior_groups():
    records = _development_pool()
    prior = [{"job_id": records[0]["job_id"]}]
    records[1]["split_group_id"] = records[0]["split_group_id"]

    batches, report = select_development_batches(records, prior, seed=42)
    repeat, repeat_report = select_development_batches(records, prior, seed=42)

    assert [row["job_id"] for batch in batches for row in batch] == [
        row["job_id"] for batch in repeat for row in batch
    ]
    assert report == repeat_report
    assert [len(batch) for batch in batches] == [43, 42, 42]
    selected = [row for batch in batches for row in batch]
    assert len({row["split_group_id"] for row in selected}) == 127
    assert records[0]["job_id"] not in {row["job_id"] for row in selected}
    assert report["previous_pilot_groups_excluded"] == 1
    assert report["excluded_counts"]["specialized_pool_review_only"] == 1
    assert report["excluded_counts"]["non_specific_general_application"] == 1
    assert report["international_early_career_programs_selected"] >= 4
    assert report["selected_by_stratum"] == {
        "early_career_technical": 55,
        "unknown_seniority_technical": 45,
        "senior_technical": 15,
        "unrelated_weakly_related": 12,
    }
    assert max(report["employers_selected"].values()) <= 20
    assert report["employer_cap"] == 20


def test_reserved_test_sample_has_required_mix_and_no_development_overlap():
    development, _ = select_development_batches(_development_pool(), [], seed=42)
    selected, report = select_reserved_test_sample(_test_pool(), development, seed=42)

    assert len(selected) == 50
    assert report["selected_by_stratum"] == {
        "early_career_technical": 20,
        "ambiguous_technical": 10,
        "senior_technical": 10,
        "unrelated_weakly_related": 10,
    }
    assert len({row["split_group_id"] for row in selected}) == 50
    assert all(row["dataset_roles"] == ["reserved_test"] for row in selected)
    assert report["development_overlap_checks"] == {
        "job_id": 0,
        "split_group_id": 0,
        "canonical_url": 0,
        "normalized_description": 0,
    }
    assert max(report["employers_selected"].values()) <= 15
    assert report["employer_cap"] == 15


def test_sample_writer_keeps_full_text_blank_annotations_and_refuses_overwrite(tmp_path: Path):
    records = _development_pool()
    batches, _ = select_development_batches(records, [], seed=42)
    jsonl_path = tmp_path / "batch.jsonl"
    csv_path = tmp_path / "batch.csv"
    write_sample_pairs([(batches[0], "development_batch_01", jsonl_path, csv_path)], seed=42)

    json_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(json_rows) == len(csv_rows) == 43
    assert json_rows[0]["description_text"]
    assert json_rows[0]["original"]
    assert json_rows[0]["sampling_batch"] == "development_batch_01"
    assert all(json_rows[0][column] == "" for column in ANNOTATION_COLUMNS)
    assert all(csv_rows[0][column] == "" for column in ANNOTATION_COLUMNS)
    with pytest.raises(FileExistsError):
        write_sample_pairs([(batches[0], "development_batch_01", jsonl_path, csv_path)], seed=42)
