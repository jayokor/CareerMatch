"""Normalize public job-posting JSONL while retaining source records."""

from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable

from bs4 import BeautifulSoup, NavigableString, Tag

DESCRIPTION_FIELDS = ("content", "description_html", "description")
COMPANY_FIELDS = ("company_name", "company", "employer", "organization")
TITLE_FIELDS = ("title", "job_title", "name")
LOCATION_FIELDS = ("location", "offices", "locations")
URL_FIELDS = ("absolute_url", "url", "apply_url")
SOURCE_ID_FIELDS = ("id", "internal_job_id", "requisition_id")
UPDATED_AT_FIELDS = ("updated_at", "updatedAt", "last_updated")
VOLATILE_FIELDS = {"retrieved_at"}
INPUT_PROVENANCE_FIELD = "__input_provenance"
BLOCK_TAGS = {
    "address", "article", "blockquote", "dd", "div", "dl", "dt", "fieldset",
    "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5",
    "h6", "header", "hr", "li", "main", "ol", "p", "pre", "section", "table",
    "tbody", "td", "th", "thead", "tr", "ul",
}
NEAR_DUPLICATE_SIMILARITY = 0.90
MIN_DESCRIPTION_LENGTH = 100
ESCAPED_TAG_PATTERN = re.compile(
    r"&lt;/?(?:html|body|div|span|p|br|h[1-6]|ul|ol|li|strong|b|em|i|"
    r"table|thead|tbody|tr|th|td|a|blockquote|section|article)\b",
    re.IGNORECASE,
)


def _present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _first_value(record: dict, fields: tuple[str, ...]) -> object | None:
    for field in fields:
        value = record.get(field)
        if _present(value):
            return value
    return None


def _plain(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _text_from_node(node: object) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name in {"script", "style", "noscript", "template", "svg"}:
        return ""
    if node.name == "br":
        return "\n"
    content = "".join(_text_from_node(child) for child in node.children)
    if node.name == "li":
        return f"\n- {content.strip()}\n"
    if node.name in BLOCK_TAGS:
        return f"\n{content}\n"
    return content


def decode_html_markup(markup: str) -> str:
    """Decode escaped tag markup when a source has encoded the whole HTML fragment."""
    if len(ESCAPED_TAG_PATTERN.findall(markup)) >= 2:
        return html.unescape(markup)
    return markup


def html_to_text(markup: str) -> str:
    """Convert posting HTML into complete readable text with block structure."""
    soup = BeautifulSoup(decode_html_markup(markup), "html.parser")
    rendered = _text_from_node(soup)
    lines = []
    for line in rendered.splitlines():
        cleaned = re.sub(r"[^\S\n]+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
        elif lines and lines[-1] != "":
            lines.append("")
    return "\n".join(lines).strip()


def _normalized_key(value: object) -> str:
    text = unicodedata.normalize("NFKC", _plain(value)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def _description_key(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", _plain(value)).casefold().split())


def _parse_updated_at(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _location_text(value: object) -> str:
    if isinstance(value, dict):
        name = value.get("name")
        return _plain(name) if _present(name) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "; ".join(sorted(filter(None, (_location_text(item).strip() for item in value))))
    return _plain(value)


def _stable_job_id(record: dict) -> tuple[str, object | None]:
    source_id = _first_value(record, SOURCE_ID_FIELDS)
    source_parts = (
        _plain(_first_value(record, ("source",)) or "unknown"),
        _plain(_first_value(record, ("provider",)) or ""),
        _plain(_first_value(record, ("board_token",)) or ""),
        _plain(source_id)
        if source_id is not None
        else hashlib.sha256(
            json.dumps(
                {
                    key: value
                    for key, value in record.items()
                    if key not in VOLATILE_FIELDS and key != INPUT_PROVENANCE_FIELD
                },
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        ).hexdigest(),
    )
    digest = hashlib.sha256("\0".join(source_parts).encode("utf-8")).hexdigest()
    return f"job_{digest}", source_id


def normalize_record(record: dict, input_provenance: list[dict] | None = None) -> dict:
    """Add canonical fields and readable description without changing source fields."""
    original = {key: value for key, value in record.items() if key != INPUT_PROVENANCE_FIELD}
    job_id, source_id = _stable_job_id(record)
    normalized = {
        "job_id": job_id,
        "original": original,
    }
    if input_provenance:
        memberships = sorted(
            {
                (str(item.get("dataset_role", "development")), str(item.get("source_file", "")))
                for item in input_provenance
            }
        )
        normalized["input_provenance"] = [
            {"dataset_role": role, "source_file": name}
            for role, name in memberships
        ]
        normalized["dataset_roles"] = sorted({role for role, _ in memberships})
        normalized["source_files"] = sorted({name for _, name in memberships if name})
    if source_id is not None:
        normalized["source_id"] = source_id

    canonical_fields = {
        "company": _first_value(record, COMPANY_FIELDS),
        "title": _first_value(record, TITLE_FIELDS),
        "location": _first_value(record, LOCATION_FIELDS),
        "url": _first_value(record, URL_FIELDS),
    }
    normalized.update({
        key: value.strip() if isinstance(value, str) else value
        for key, value in canonical_fields.items()
        if value is not None
    })
    updated_at = _first_value(record, UPDATED_AT_FIELDS)
    if updated_at is not None:
        normalized["updated_at"] = updated_at
    location = canonical_fields["location"]
    if location is not None:
        normalized["normalized_location"] = _normalized_key(_location_text(location))

    description = _first_value(record, DESCRIPTION_FIELDS)
    if description is not None:
        html_source = _plain(description)
        normalized["description_text"] = html_to_text(html_source)

    for key in ("source", "provider", "board_token", "retrieved_at"):
        if key in record:
            normalized[key] = record[key]
    return normalized


def _exact_fingerprint(normalized: dict) -> str:
    original = normalized["original"]
    stable_source_record = {
        key: value for key, value in original.items() if key not in VOLATILE_FIELDS
    }
    serialized = json.dumps(stable_source_record, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _find_near_duplicate_groups(records: list[dict]) -> list[tuple[list[int], set[str]]]:
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    description_buckets: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        company = _normalized_key(record.get("company", ""))
        title = _normalized_key(record.get("title", ""))
        description = _normalized_key(record.get("description_text", ""))
        if company and title and len(description) >= MIN_DESCRIPTION_LENGTH:
            buckets[(company, title)].append(index)
        if description:
            description_buckets[_description_key(description)].append(index)

    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    reason_edges: list[tuple[int, int, str]] = []
    for indexes in buckets.values():
        representatives = {}
        for index in indexes:
            description = _description_key(records[index]["description_text"])
            representatives.setdefault(description, index)
        unique_indexes = list(representatives.values())
        for offset, left in enumerate(unique_indexes):
            left_text = _normalized_key(records[left]["description_text"])
            for right in unique_indexes[offset + 1 :]:
                right_text = _normalized_key(records[right]["description_text"])
                if 2 * min(len(left_text), len(right_text)) / (len(left_text) + len(right_text)) < NEAR_DUPLICATE_SIMILARITY:
                    continue
                if SequenceMatcher(None, left_text, right_text).ratio() >= NEAR_DUPLICATE_SIMILARITY:
                    union(left, right)
                    reason_edges.append((left, right, "company_title_near_duplicate"))
    for indexes in description_buckets.values():
        if len(indexes) > 1:
            for right in indexes[1:]:
                union(indexes[0], right)
                reason_edges.append((indexes[0], right, "identical_cleaned_description"))

    reasons_by_root: dict[int, set[str]] = defaultdict(set)
    for left, _, reason in reason_edges:
        reasons_by_root[find(left)].add(reason)

    groups: dict[int, list[int]] = defaultdict(list)
    for indexes in buckets.values():
        for index in indexes:
            groups[find(index)].append(index)
    for indexes in description_buckets.values():
        for index in indexes:
            groups[find(index)].append(index)
    unique_groups = []
    for indexes in groups.values():
        members = sorted(set(indexes))
        if len(members) > 1:
            roots = {find(index) for index in members}
            reasons = set().union(*(reasons_by_root.get(root, set()) for root in roots))
            if not reasons:
                reasons.add("transitive_duplicate_link")
            unique_groups.append((members, reasons))
    unique_groups.sort(
        key=lambda item: tuple(sorted(records[index]["job_id"] for index in item[0]))
    )
    return unique_groups


def normalize_records(records: Iterable[dict]) -> tuple[list[dict], dict[str, int]]:
    """Consolidate source IDs, then assign deterministic split groups and test holdouts."""
    candidates: list[dict] = []
    records_read = 0
    for record in records:
        records_read += 1
        if not isinstance(record, dict):
            raise TypeError(f"record {records_read} must be a JSON object")
        input_provenance = record.get(INPUT_PROVENANCE_FIELD, [])
        normalized = normalize_record(record, input_provenance)
        candidates.append(normalized)

    by_job_id: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates:
        by_job_id[candidate["job_id"]].append(candidate)

    normalized_records = []
    duplicate_job_id_groups = 0
    duplicate_job_id_records_consolidated = 0
    exact_duplicates_removed = 0
    for job_id, versions in sorted(by_job_id.items()):
        if len(versions) > 1:
            duplicate_job_id_groups += 1
            duplicate_job_id_records_consolidated += len(versions) - 1

        fingerprints = {_exact_fingerprint(version) for version in versions}
        exact_duplicates_removed += len(versions) - len(fingerprints)
        preferred = max(
            versions,
            key=lambda version: (
                _parse_updated_at(version.get("updated_at")) is not None,
                _parse_updated_at(version.get("updated_at")) or datetime.min.replace(tzinfo=timezone.utc),
                hashlib.sha256(
                    json.dumps(version["original"], sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
                ).hexdigest(),
            ),
        ).copy()
        all_provenance = sorted({
            (item["dataset_role"], item["source_file"])
            for version in versions
            for item in version.get("input_provenance", [])
        })
        if all_provenance:
            preferred["input_provenance"] = [
                {"dataset_role": role, "source_file": source_file}
                for role, source_file in all_provenance
            ]
            preferred["dataset_roles"] = sorted({role for role, _ in all_provenance})
            preferred["source_files"] = sorted({source_file for _, source_file in all_provenance})
        if len(versions) > 1:
            preferred["duplicate_count"] = len(versions)
        normalized_records.append(preferred)

    groups = _find_near_duplicate_groups(normalized_records)
    split_groups = {}
    for indexes, reasons in groups:
        members = sorted(normalized_records[index]["job_id"] for index in indexes)
        group_id = "near_" + hashlib.sha256("\0".join(members).encode("utf-8")).hexdigest()[:16]
        held_out = any(
            "reserved_test" in normalized_records[index].get("dataset_roles", [])
            for index in indexes
        )
        for index in indexes:
            split_groups[index] = group_id
            normalized_records[index]["duplicate_group_reasons"] = sorted(reasons)
            normalized_records[index]["review_flags"] = sorted(reasons)
            if "company_title_near_duplicate" in reasons:
                normalized_records[index]["potential_near_duplicate_group"] = group_id
            normalized_records[index]["reserved_test_held_out"] = held_out
    for index, record in enumerate(normalized_records):
        record["split_group_id"] = split_groups.get(index, record["job_id"])
        if "reserved_test" in record.get("dataset_roles", []):
            record["reserved_test_held_out"] = True

    stats = {
        "records_read": records_read,
        "exact_duplicates_removed": exact_duplicates_removed,
        "records_written": len(normalized_records),
        "duplicate_job_id_groups": duplicate_job_id_groups,
        "duplicate_job_id_records_consolidated": duplicate_job_id_records_consolidated,
        "duplicate_groups": len(groups),
        "potential_near_duplicate_groups": sum(
            "company_title_near_duplicate" in reasons for _, reasons in groups
        ),
        "identical_description_groups": sum(
            "identical_cleaned_description" in reasons for _, reasons in groups
        ),
        "duplicate_group_records": sum(len(indexes) for indexes, _ in groups),
        "reserved_test_held_out_groups": len({
            record["split_group_id"]
            for record in normalized_records
            if record.get("reserved_test_held_out")
        }),
        "reserved_test_held_out_records": sum(
            record.get("reserved_test_held_out", False) for record in normalized_records
        ),
    }
    return sorted(normalized_records, key=lambda record: record["job_id"]), stats


def load_input_paths(
    development_paths: Iterable[Path],
    reserved_test_paths: Iterable[Path] = (),
) -> list[dict]:
    records = []
    sources = [
        (path, "development") for path in development_paths
    ] + [
        (path, "reserved_test") for path in reserved_test_paths
    ]
    for path, dataset_role in sources:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON on line {line_number} of {path}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"JSON value on line {line_number} of {path} is not an object")
                record[INPUT_PROVENANCE_FIELD] = [
                    {"dataset_role": dataset_role, "source_file": path.name}
                ]
                records.append(record)
    return records


def normalize_jsonl(
    input_path: Path | Iterable[Path],
    output_path: Path,
    reserved_test_paths: Iterable[Path] = (),
) -> dict[str, int]:
    """Normalize multiple snapshots into a new JSONL output without overwriting."""
    input_paths = [input_path] if isinstance(input_path, Path) else list(input_path)
    all_paths = input_paths + list(reserved_test_paths)
    if not input_paths:
        raise ValueError("at least one development input is required")
    if any(path.resolve() == output_path.resolve() for path in all_paths):
        raise ValueError("input and output paths must be different")
    records = load_input_paths(input_paths, reserved_test_paths)
    normalized, stats = normalize_records(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        for record in normalized:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, action="append", required=True,
        help="development JSONL snapshot; repeat for additional inputs",
    )
    parser.add_argument(
        "--reserved-test-input", type=Path, action="append", default=[],
        help="reserved test JSONL snapshot; groups containing these records are held out",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/career_match_development.normalized.jsonl"),
        help="new normalized JSONL path; existing files are never overwritten",
    )
    args = parser.parse_args(argv)
    stats = normalize_jsonl(args.input, args.output, args.reserved_test_input)
    print(json.dumps({
        "development_inputs": [str(path) for path in args.input],
        "reserved_test_inputs": [str(path) for path in args.reserved_test_input],
        "output": str(args.output),
        **stats,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
