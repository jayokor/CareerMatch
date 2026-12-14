"""Read only development-role rows from the normalized JSONL corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def _skip_json_value(data: bytes, index: int) -> int:
    while index < len(data) and data[index] in b" \t\r\n":
        index += 1
    if index >= len(data):
        raise ValueError("unexpected end of JSON value")
    if data[index] == ord('"'):
        return _skip_json_string(data, index)
    depth = 0
    in_string = False
    escaped = False
    while index < len(data):
        value = data[index]
        if in_string:
            if escaped:
                escaped = False
            elif value == ord("\\"):
                escaped = True
            elif value == ord('"'):
                in_string = False
        elif value == ord('"'):
            in_string = True
        elif value in (ord("{"), ord("[")):
            depth += 1
        elif value in (ord("}"), ord("]")):
            if depth == 0:
                break
            depth -= 1
            if depth == 0:
                return index + 1
        elif value == ord(",") and depth == 0:
            break
        index += 1
    return index


def _skip_json_string(data: bytes, index: int) -> int:
    if data[index] != ord('"'):
        raise ValueError("expected a JSON string")
    index += 1
    escaped = False
    while index < len(data):
        value = data[index]
        if escaped:
            escaped = False
        elif value == ord("\\"):
            escaped = True
        elif value == ord('"'):
            return index + 1
        index += 1
    raise ValueError("unterminated JSON string")


def _top_level_metadata(data: bytes) -> tuple[str, list[str], bool]:
    index = 0
    while index < len(data) and data[index] in b" \t\r\n":
        index += 1
    if index >= len(data) or data[index] != ord("{"):
        raise ValueError("normalized JSONL row must be an object")
    index += 1
    metadata: dict[str, object] = {}
    while index < len(data):
        while index < len(data) and data[index] in b" \t\r\n,":
            index += 1
        if index >= len(data) or data[index] == ord("}"):
            break
        key_end = _skip_json_string(data, index)
        key = json.loads(data[index:key_end].decode("utf-8"))
        index = key_end
        while index < len(data) and data[index] in b" \t\r\n":
            index += 1
        if index >= len(data) or data[index] != ord(":"):
            raise ValueError("invalid top-level JSON object")
        value_start = index + 1
        value_end = _skip_json_value(data, value_start)
        if key in {"job_id", "dataset_roles", "reserved_test_held_out"}:
            metadata[key] = json.loads(data[value_start:value_end].decode("utf-8"))
        index = value_end
    job_id = metadata.get("job_id")
    roles = metadata.get("dataset_roles")
    if not isinstance(job_id, str) or not isinstance(roles, list):
        raise ValueError("normalized JSONL row is missing job_id or dataset_roles")
    if any(not isinstance(role, str) for role in roles):
        raise ValueError("dataset_roles must contain strings")
    held_out = metadata.get("reserved_test_held_out", False)
    if not isinstance(held_out, bool):
        raise ValueError("reserved_test_held_out must be a boolean")
    return job_id, roles, held_out


def iter_development_records(
    path: str | Path,
    *,
    job_ids: set[str] | None = None,
) -> Iterator[dict]:
    """Yield development-only rows, decoding no other posting payloads."""
    with Path(path).open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            try:
                job_id, roles, held_out = _top_level_metadata(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"invalid normalized JSONL metadata on line {line_number}"
                ) from exc
            if (
                "development" not in roles
                or "reserved_test" in roles
                or held_out
                or (job_ids is not None and job_id not in job_ids)
            ):
                continue
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid development JSONL row {job_id} on line {line_number}"
                ) from exc
            if not isinstance(record, dict) or str(record.get("job_id") or "") != job_id:
                raise ValueError(f"normalized job_id mismatch on line {line_number}")
            yield record


def read_development_records(path: str | Path) -> list[dict]:
    """Materialize normalized development-only records."""
    records = list(iter_development_records(path))
    ids = [str(record.get("job_id") or "") for record in records]
    if "" in ids or len(ids) != len(set(ids)):
        raise ValueError("development source must have unique nonempty job IDs")
    return records
