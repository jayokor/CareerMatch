import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import requests

from src.collect.greenhouse import collect


def make_response(jobs, status_code=200, headers=None):
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.json.return_value = {"jobs": jobs}
    response.raise_for_status.side_effect = (
        requests.HTTPError(f"HTTP {status_code}") if status_code >= 400 else None
    )
    return response


def test_collect_preserves_posting_fields_and_deduplicates(tmp_path: Path):
    original = {
        "id": 123,
        "title": "Engineer",
        "location": {"name": "Remote"},
        "absolute_url": "https://boards.greenhouse.io/appian/jobs/123",
        "content": "<p>Full <strong>description</strong></p>",
        "updated_at": "2026-11-20T12:00:00-05:00",
    }
    session = Mock()
    session.get.return_value = make_response([original, original, {"id": 124, "content": ""}])
    output_path = tmp_path / "raw" / "greenhouse.jsonl"

    results = collect(["appian"], output_path, session=session, sleep=Mock())

    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert results[0].postings == 2
    assert results[0].missing_descriptions == 1
    assert len(records) == 2
    assert {key: records[0][key] for key in original} == original
    assert records[0]["source"] == records[0]["provider"] == "greenhouse"
    assert records[0]["board_token"] == "appian"
    assert datetime.fromisoformat(records[0]["retrieved_at"]).utcoffset().total_seconds() == 0
    session.get.assert_called_once_with(
        "https://boards-api.greenhouse.io/v1/boards/appian/jobs",
        params={"content": "true"},
        timeout=15.0,
    )


def test_collect_retries_rate_limit_then_collects(tmp_path: Path):
    session = Mock()
    session.get.side_effect = [
        make_response([], status_code=429, headers={"Retry-After": "2"}),
        make_response([{"id": 1, "content": "<p>Job</p>"}]),
    ]
    sleep = Mock()

    results = collect(
        ["appian"],
        tmp_path / "jobs.jsonl",
        session=session,
        sleep=sleep,
    )

    assert results[0].postings == 1
    sleep.assert_called_once_with(2.0)
    assert session.get.call_count == 2


def test_collect_records_failed_board_and_continues(tmp_path: Path):
    session = Mock()
    session.get.side_effect = [
        make_response([], status_code=404),
        make_response([{"id": 2, "content": "<p>Found</p>"}]),
    ]

    results = collect(
        ["not-a-board", "appian"],
        tmp_path / "jobs.jsonl",
        session=session,
        sleep=Mock(),
    )

    assert results[0].error == "HTTP 404"
    assert results[1].postings == 1
    assert len((tmp_path / "jobs.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_collect_rejects_malformed_response_and_invalid_token(tmp_path: Path):
    session = Mock()
    session.get.return_value = make_response([{"title": "No ID"}])

    results = collect(
        ["appian", "../invalid"],
        tmp_path / "jobs.jsonl",
        session=session,
        sleep=Mock(),
    )

    assert "jobs list with an id" in results[0].error
    assert "board token" in results[1].error
    assert session.get.call_count == 1
    assert (tmp_path / "jobs.jsonl").read_text(encoding="utf-8") == ""


def test_collect_retries_timeout_and_reports_failure(tmp_path: Path):
    session = Mock()
    session.get.side_effect = requests.Timeout("request timed out")
    sleep = Mock()

    results = collect(
        ["appian"],
        tmp_path / "jobs.jsonl",
        session=session,
        sleep=sleep,
    )

    assert results[0].error == "request timed out"
    assert session.get.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1.0, 2.0]
