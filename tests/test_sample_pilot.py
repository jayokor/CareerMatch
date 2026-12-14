import csv
import json
from pathlib import Path

import pytest

from scripts.sample_pilot import LABEL_COLUMNS, select_sample, write_sample


def _record(index: int, stratum: str, employer: str) -> dict:
    titles = {
        "internship_technical": "Software Engineer Intern",
        "new_graduate_technical": "Software Engineer (2027 Graduates)",
        "junior_technical": "Junior Software Engineer",
        "unknown_seniority_technical": "Software Engineer",
        "mid_senior_technical": "Senior Software Engineer",
        "unrelated": "Account Executive",
    }
    return {
        "job_id": f"job_{index:03d}",
        "title": titles[stratum],
        "company": employer,
        "description_text": (
            "Manage customer accounts and maintain client relationships."
            if stratum == "unrelated"
            else "Design and deliver software engineering systems using Python."
        ),
        "split_group_id": f"group_{index:03d}",
        "dataset_roles": ["development"],
        "reserved_test_held_out": False,
        "source_files": ["dev.jsonl"],
        "source": "greenhouse",
        "provider": "greenhouse",
        "board_token": employer.casefold().replace(" ", ""),
        "url": f"https://example.test/jobs/{index}",
        "normalized_location": "remote",
        "original": {"content": "<p>Full original job description</p>"},
    }


def _sample_pool() -> list[dict]:
    records = []
    strata = (
        "internship_technical",
        "new_graduate_technical",
        "junior_technical",
        "unknown_seniority_technical",
        "mid_senior_technical",
        "unrelated",
    )
    index = 0
    for stratum in strata:
        for _ in range(6):
            records.append(_record(index, stratum, f"Employer {index % 8}"))
            index += 1
    return records


def test_sample_is_repeatable_development_only_and_respects_caps_and_groups():
    records = _sample_pool()
    reserved = _record(100, "unknown_seniority_technical", "Employer 7")
    reserved["dataset_roles"] = ["reserved_test"]
    reserved["reserved_test_held_out"] = True
    heldout_dev = _record(101, "unknown_seniority_technical", "Employer 0")
    heldout_dev["split_group_id"] = "heldout-group"
    records.extend([reserved, heldout_dev])
    reserved["split_group_id"] = heldout_dev["split_group_id"]
    heldout_dev["reserved_test_held_out"] = True

    sample1, report1 = select_sample(records)
    sample2, report2 = select_sample(records)

    assert [row["job_id"] for row in sample1] == [row["job_id"] for row in sample2]
    assert report1 == report2
    assert len(sample1) == 24
    assert len({row["split_group_id"] for row in sample1}) == 24
    assert all("reserved_test" not in row["dataset_roles"] for row in sample1)
    assert all(not row["reserved_test_held_out"] for row in sample1)
    assert max(report1["employers_selected"].values()) <= 4
    assert report1["excluded_reserved_test_or_held_out"] == 2
    assert report1["selected_by_stratum"] == report1["requested_quotas"]
    assert all(row["pilot_sampling_estimates"]["caveat"] for row in sample1)


def test_review_csv_contains_full_text_and_blank_annotation_fields_and_never_overwrites(tmp_path: Path):
    sample = [_record(1, "unknown_seniority_technical", "Employer")]
    sample[0]["sampling_stratum"] = "unknown_seniority_technical"
    jsonl_path = tmp_path / "pilot_jobs.jsonl"
    csv_path = tmp_path / "pilot_review.csv"

    write_sample(sample, jsonl_path, csv_path)

    row = next(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    assert row["description_text"] == sample[0]["description_text"]
    assert row["job_id"] == sample[0]["job_id"]
    assert all(row[column] == "" for column in LABEL_COLUMNS)
    json_record = json.loads(jsonl_path.read_text(encoding="utf-8"))
    assert json_record["original"] == sample[0]["original"]
    assert json_record["sampling_stratum"] == "unknown_seniority_technical"
    assert all(json_record[column] == "" for column in LABEL_COLUMNS)

    with pytest.raises(FileExistsError):
        write_sample(sample, jsonl_path, csv_path)
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 1
