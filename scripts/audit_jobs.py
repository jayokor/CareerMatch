"""Print an aggregate, exploratory audit of a public job-posting JSONL snapshot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import statistics
from urllib.parse import urlsplit, urlunsplit

from src.processing.normalize import (
    INPUT_PROVENANCE_FIELD,
    decode_html_markup,
    html_to_text,
    load_input_paths,
    normalize_records,
)

FIELD_ALIASES = {
    "id": ("id", "internal_job_id", "requisition_id"),
    "title": ("title", "job_title", "name"),
    "employer": ("company_name", "company", "employer", "organization"),
    "location": ("location", "offices", "locations"),
    "url": ("absolute_url", "url", "apply_url"),
    "description": ("content", "description_html", "description"),
    "updated_at": ("updated_at", "updatedAt", "created_at"),
    "source": ("source", "provider", "board_token"),
}
SENIORITY_PRECEDENCE = ("internship", "new_graduate", "senior", "junior", "mid_level")
SENIORITY_TITLE_PATTERNS = {
    "internship": re.compile(r"\b(intern(?:ship)?|co[\s-]?op)\b", re.I),
    "new_graduate": re.compile(
        r"\b(new grad(?:uate)?s?|early[- ]career|recent graduates?|graduate program|"
        r"university graduates?|20\d{2} graduates?)\b",
        re.I,
    ),
    "senior": re.compile(
        r"\b(senior|sr\.?|staff|principal|lead|director|manager|head|vp|"
        r"vice president|chief|distinguished)\b",
        re.I,
    ),
    "junior": re.compile(r"\b(junior|entry[- ]level|entry level)\b", re.I),
    "mid_level": re.compile(r"\b(mid[- ]level|intermediate)\b", re.I),
}
SENIORITY_TEXT_PATTERNS = {
    "internship": re.compile(r"\b(internship program|interns? (?:will|join|work|rotate))\b", re.I),
    "new_graduate": re.compile(
        r"\b(new grad(?:uate)?s? program|early[- ]career program|recent graduates?|"
        r"university graduates?)\b",
        re.I,
    ),
    "junior": re.compile(r"\b(junior (?:role|position)|entry[- ]level (?:role|position))\b", re.I),
    "mid_level": re.compile(r"\b(mid[- ]level (?:role|position)|intermediate[- ]level)\b", re.I),
}
EARLY_CAREER_LEVELS = {"internship", "new_graduate", "junior"}
TECHNICAL_DOMAINS = {
    "software_engineering": (
        re.compile(
            r"\b(software engineer|software developer|software engineering|software development|"
            r"programmer|web developer|frontend developer|back[- ]end developer|full[- ]stack developer)\b",
            re.I,
        ),
        re.compile(r"\b(software development|software engineering|programming languages|write code)\b", re.I),
    ),
    "data_ai": (
        re.compile(
            r"\b(data scientist|data engineer|data analyst|machine learning|artificial intelligence|"
            r"analytics engineer|database engineer)\b|\bAI engineer\b",
            re.I,
        ),
        re.compile(r"\b(data science|data engineering|machine learning|analytics platform)\b", re.I),
    ),
    "cybersecurity": (
        re.compile(
            r"\b(cyber[\s-]?security|security analyst|security engineer|information security|"
            r"penetration tester|threat analyst|SOC analyst)\b",
            re.I,
        ),
        re.compile(r"\b(cyber[\s-]?security|information security|penetration testing|threat detection)\b", re.I),
    ),
    "systems_networking": (
        re.compile(
            r"\b(systems engineer|systems administrator|system administrator|network engineer|"
            r"network administrator|networking engineer|network operations)\b",
            re.I,
        ),
        re.compile(r"\b(systems administration|network engineering|network infrastructure|network protocols)\b", re.I),
    ),
    "cloud_devops": (
        re.compile(
            r"\b(cloud engineer|cloud architect|cloud operations|devops|site reliability|SRE|"
            r"platform engineer|infrastructure engineer)\b",
            re.I,
        ),
        re.compile(r"\b(cloud infrastructure|devops|site reliability|Kubernetes|Terraform)\b", re.I),
    ),
    "hardware_robotics": (
        re.compile(
            r"\b(hardware engineer|robotics engineer|electrical engineer|mechanical engineer|"
            r"embedded systems|firmware engineer)\b",
            re.I,
        ),
        re.compile(r"\b(embedded systems|firmware|robotics|hardware engineering)\b", re.I),
    ),
    "technical_support": (
        re.compile(r"\b(IT support|technical support|help desk|desktop support|service desk)\b", re.I),
        re.compile(r"\b(IT support|technical support|help desk|desktop support|service desk)\b", re.I),
    ),
}
TITLE_FAMILIES = {
    "security": re.compile(r"\b(security|cyber|threat)\b", re.I),
    "data": re.compile(r"\b(data|analytics|machine learning|AI)\b", re.I),
    "software": re.compile(r"\b(software|developer|programmer|engineer)\b", re.I),
    "sales": re.compile(r"\b(sales|account executive|business development)\b", re.I),
    "product": re.compile(r"\b(product|design|ux|user experience)\b", re.I),
    "support": re.compile(r"\b(support|customer success|help desk)\b", re.I),
    "operations": re.compile(r"\b(operations|coordinator|logistics|facilities)\b", re.I),
    "finance": re.compile(r"\b(finance|accountant|accounting|treasury)\b", re.I),
    "people": re.compile(r"\b(recruiter|human resources|people operations)\b", re.I),
}


class _TagCounter(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tags: Counter[str] = Counter()
        self.entities = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1

    def handle_entityref(self, name: str) -> None:
        self.entities += 1

    def handle_charref(self, name: str) -> None:
        self.entities += 1


def _present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _value(record: dict, aliases: tuple[str, ...]) -> object | None:
    return next((record[key] for key in aliases if key in record and _present(record[key])), None)


def _location_name(value: object | None) -> str:
    if isinstance(value, dict):
        name = value.get("name")
        return str(name).strip() if _present(name) else json.dumps(value, sort_keys=True)
    if isinstance(value, list):
        return "; ".join(filter(None, (_location_name(item) for item in value)))
    return str(value).strip() if _present(value) else ""


def _canonical_url(value: object | None) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    parts = urlsplit(value.strip())
    if not parts.scheme or not parts.netloc:
        return value.strip()
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, ""))


def _duplicate_summary(values: list[str]) -> dict[str, int]:
    counts = Counter(value for value in values if value)
    groups = [count for count in counts.values() if count > 1]
    return {
        "duplicate_groups": len(groups),
        "records_in_duplicate_groups": sum(groups),
        "extra_records_beyond_one_per_group": sum(count - 1 for count in groups),
    }


def _distribution(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
        "max": ordered[-1],
    }


def _title_family(title: str) -> str:
    return next((family for family, pattern in TITLE_FAMILIES.items() if pattern.search(title)), "other")


def _seniority_category(title: str, description: str) -> str:
    for level in SENIORITY_PRECEDENCE:
        if SENIORITY_TITLE_PATTERNS[level].search(title):
            return level
    for level in SENIORITY_PRECEDENCE:
        text_pattern = SENIORITY_TEXT_PATTERNS.get(level)
        if text_pattern and text_pattern.search(description):
            return level
    return "unknown"


def _technical_domains(title: str, description: str) -> list[str]:
    matches = [
        domain
        for domain, (title_pattern, text_pattern) in TECHNICAL_DOMAINS.items()
        if title_pattern.search(title) or text_pattern.search(description)
    ]
    return matches or ["unrelated"]


def estimate_role(title: str, description: str) -> tuple[str, list[str]]:
    """Return exploratory seniority/domain estimates, not annotation labels."""
    return _seniority_category(title, description), _technical_domains(title, description)


def _role_estimate_counts(records: list[dict]) -> dict:
    seniority = Counter()
    domains = Counter()
    unknown_technical = 0
    early_technical = 0
    multiple_domains = 0
    for record in records:
        title = str(_value(record, FIELD_ALIASES["title"]) or "")
        description = str(record.get("description_text") or "")
        if not description:
            description_value = _value(record, FIELD_ALIASES["description"])
            description = html_to_text(str(description_value)) if description_value is not None else ""
        level, matched_domains = estimate_role(title, description)
        seniority[level] += 1
        domains.update(matched_domains)
        technical = matched_domains != ["unrelated"]
        if level == "unknown" and technical:
            unknown_technical += 1
        if level in EARLY_CAREER_LEVELS and technical:
            early_technical += 1
        if len(matched_domains) > 1:
            multiple_domains += 1
    return {
        "seniority_counts": {level: seniority[level] for level in (*SENIORITY_PRECEDENCE, "unknown")},
        "technical_domain_counts": {
            **{domain: domains[domain] for domain in TECHNICAL_DOMAINS},
            "unrelated": domains["unrelated"],
        },
        "records_with_multiple_technical_domains": multiple_domains,
        "unknown_seniority_technical_count": unknown_technical,
        "early_career_technical_count": early_technical,
    }


def _source_membership(records: list[dict]) -> dict:
    role_counts = Counter()
    file_counts = Counter()
    for record in records:
        memberships = record.get(INPUT_PROVENANCE_FIELD, [])
        for item in memberships:
            role_counts[item.get("dataset_role", "unknown")] += 1
            file_counts[(item.get("dataset_role", "unknown"), item.get("source_file", ""))] += 1
    return {
        "dataset_role_counts": dict(sorted(role_counts.items())),
        "source_file_counts": [
            {"dataset_role": role, "source_file": source_file, "records": count}
            for (role, source_file), count in sorted(file_counts.items())
        ],
    }


def _diverse_titles(records: list[dict]) -> list[dict[str, str]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        title = str(_value(record, FIELD_ALIASES["title"]) or "").strip()
        if title:
            buckets[_title_family(title)].append(record)
    selected = []
    seen_titles: set[str] = set()
    seen_employers: set[str] = set()
    family_order = list(TITLE_FAMILIES) + ["other"]
    while len(selected) < 10 and any(buckets.values()):
        changed = False
        for family in family_order:
            candidates = sorted(
                buckets[family],
                key=lambda row: (
                    str(_value(row, FIELD_ALIASES["employer"]) or "").casefold()
                    in seen_employers,
                    str(_value(row, FIELD_ALIASES["employer"]) or "").casefold(),
                    str(_value(row, FIELD_ALIASES["title"]) or "").casefold(),
                ),
            )
            while candidates:
                record = candidates.pop(0)
                title = str(_value(record, FIELD_ALIASES["title"]) or "").strip()
                if title.casefold() in seen_titles:
                    continue
                employer = str(_value(record, FIELD_ALIASES["employer"]) or "").strip()
                seen_titles.add(title.casefold())
                if employer:
                    seen_employers.add(employer.casefold())
                selected.append({
                    "title": title,
                    "employer": employer,
                    "location": _location_name(_value(record, FIELD_ALIASES["location"])),
                })
                buckets[family].remove(record)
                changed = True
                break
            if len(selected) == 10:
                break
        if not changed:
            break
    return selected


def audit_records(records: list[dict], normalized_records: list[dict] | None = None) -> dict:
    """Summarize field quality, duplication, content, roles, locations, and examples."""
    total = len(records)
    raw_field_availability = {}
    for field in sorted({key for record in records for key in record if key != INPUT_PROVENANCE_FIELD}):
        present = sum(_present(record.get(field)) for record in records)
        raw_field_availability[field] = {
            "present": present,
            "missing_or_empty": total - present,
            "missing_percent": round(100 * (total - present) / total, 2) if total else 0.0,
        }
    missingness = {}
    for field, aliases in FIELD_ALIASES.items():
        present = sum(_value(record, aliases) is not None for record in records)
        missingness[field] = {
            "present": present,
            "missing": total - present,
            "missing_percent": round(100 * (total - present) / total, 2) if total else 0.0,
        }

    employer_counts = Counter(
        str(_value(record, FIELD_ALIASES["employer"])).strip()
        for record in records
        if _value(record, FIELD_ALIASES["employer"]) is not None
    )
    locations = Counter(
        _location_name(_value(record, FIELD_ALIASES["location"])) or "(missing)"
        for record in records
    )
    description_lengths = []
    html_lengths = []
    html_records = 0
    all_tags: Counter[str] = Counter()
    totals = Counter()
    id_values, urls, description_digests = [], [], []
    description_digest_counts = Counter()
    for record in records:
        description_value = _value(record, FIELD_ALIASES["description"])
        if description_value is not None and str(description_value):
            digest = hashlib.sha256(str(description_value).encode("utf-8")).hexdigest()
            description_digest_counts[digest] += 1
    family_counts = Counter()
    unusual = []

    for record in records:
        title_value = _value(record, FIELD_ALIASES["title"])
        title = str(title_value or "").strip()
        company_value = _value(record, FIELD_ALIASES["employer"])
        location_value = _value(record, FIELD_ALIASES["location"])
        url_value = _value(record, FIELD_ALIASES["url"])
        description_value = _value(record, FIELD_ALIASES["description"])
        raw_description = str(description_value) if description_value is not None else ""
        text = html_to_text(raw_description)
        if description_value is not None:
            html_lengths.append(len(raw_description))
            description_lengths.append(len(text))
            parser = _TagCounter()
            parser.feed(raw_description)
            parser.close()
            markup_parser = _TagCounter()
            markup_parser.feed(decode_html_markup(raw_description))
            markup_parser.close()
            all_tags.update(markup_parser.tags)
            totals["html_records"] += bool(markup_parser.tags)
            totals["escaped_markup_records"] += bool(
                decode_html_markup(raw_description) != raw_description
            )
            totals["entity_references"] += parser.entities
            totals["heading_tags"] += sum(
                count for tag, count in markup_parser.tags.items() if re.fullmatch(r"h[1-6]", tag)
            )
            totals["list_tags"] += markup_parser.tags.get("ul", 0) + markup_parser.tags.get("ol", 0)
            totals["paragraph_tags"] += markup_parser.tags.get("p", 0)

        id_value = _value(record, FIELD_ALIASES["id"])
        id_values.append(str(id_value) if id_value is not None else "")
        urls.append(_canonical_url(url_value))
        description_digests.append(
            hashlib.sha256(raw_description.encode("utf-8")).hexdigest()
            if description_value is not None and raw_description
            else ""
        )

        seniority_category = _seniority_category(title, text)
        family = _title_family(title) if title else "missing"
        family_counts[family] += 1
        matched_domains = _technical_domains(title, text)

        flags = []
        if not title:
            flags.append("missing_title")
        elif isinstance(title_value, str) and title_value != title_value.strip():
            flags.append("title_surrounding_whitespace")
        if company_value is None:
            flags.append("missing_employer")
        elif isinstance(company_value, str) and company_value != company_value.strip():
            flags.append("employer_surrounding_whitespace")
        if location_value is None:
            flags.append("missing_location")
        if description_value is None:
            flags.append("missing_description")
        elif len(text) < 100:
            flags.append("very_short_description")
        elif len(text) > 40_000:
            flags.append("unusually_long_description")
        duplicate_description_count = description_digest_counts[description_digests[-1]]
        if description_digests[-1] and duplicate_description_count > 1:
            flags.append("identical_description_on_multiple_postings")
        if url_value is not None and not _canonical_url(url_value).startswith(("http://", "https://")):
            flags.append("non_http_url")
        if flags and len(unusual) < 12:
            unusual.append({
                "id": str(id_value) if id_value is not None else "",
                "title": title,
                "employer": str(company_value or "").strip(),
                "flags": flags,
                "identical_description_group_size": (
                    duplicate_description_count
                    if "identical_description_on_multiple_postings" in flags
                    else None
                ),
            })

    role_estimates = _role_estimate_counts(records)
    early_technical = role_estimates["early_career_technical_count"]
    early_share = early_technical / total if total else 0.0
    largest_employer_share = max(employer_counts.values(), default=0) / total if total else 0.0
    report = {
        "records": total,
        "employers": {
            "distinct": len(employer_counts),
            "counts": dict(sorted(employer_counts.items(), key=lambda item: (-item[1], item[0].casefold()))),
            "top": [{"name": name, "count": count} for name, count in employer_counts.most_common(20)],
        },
        "raw_field_availability": raw_field_availability,
        "field_availability": missingness,
        "descriptions": {
            "nonempty_records": len(description_lengths),
            "html_records": int(totals["html_records"]),
            "escaped_markup_records": int(totals["escaped_markup_records"]),
            "raw_html_characters": _distribution(html_lengths),
            "readable_text_characters": _distribution(description_lengths),
            "html_tag_counts": dict(all_tags.most_common(20)),
            "heading_tags": totals["heading_tags"],
            "paragraph_tags": totals["paragraph_tags"],
            "list_tags": totals["list_tags"],
            "entity_references": totals["entity_references"],
        },
        "duplicates": {
            "ids": _duplicate_summary(id_values),
            "urls": _duplicate_summary(urls),
            "identical_raw_description_sha256": _duplicate_summary(description_digests),
        },
        "exploratory_role_estimates": {
            "caveat": (
                "Conservative title/explicit-description keyword estimates only. Seniority is mutually exclusive "
                "using internship > new graduate > senior > junior > mid-level > unknown precedence; description "
                "phrases may be contextual. Domain counts can overlap; unrelated means no configured domain keyword "
                "matched, not proof that a role is nontechnical. These are not labels or eligibility decisions."
            ),
            **role_estimates,
            "title_family_counts": dict(family_counts),
            "early_career_and_technical_count": early_technical,
            "early_career_and_technical_share": round(early_share, 4),
            "largest_employer_share": round(largest_employer_share, 4),
            "recommendation": (
                "Consider adding a small number of boards with verified entry-level technical roles to balance the employer sample; avoid broad collection."
                if early_technical < 20 or early_share < 0.01 or largest_employer_share >= 0.80
                else "Current snapshot has a reasonable exploratory early-career technical sample; no broader collection is indicated."
            ),
        },
        "locations": {
            "distinct": len(locations),
            "counts": dict(sorted(locations.items(), key=lambda item: (-item[1], item[0].casefold()))),
            "top": [{"name": name, "count": count} for name, count in locations.most_common(25)],
        },
        "diverse_title_examples": _diverse_titles(records),
        "unusual_or_inconsistent_examples": unusual,
        "source_membership": _source_membership(records),
    }
    if normalized_records is not None:
        roles = sorted({
            role
            for record in normalized_records
            for role in record.get("dataset_roles", [])
        })
        report["role_estimates_by_dataset"] = {}
        for role in roles:
            role_records = [
                record for record in records
                if any(item.get("dataset_role") == role for item in record.get(INPUT_PROVENANCE_FIELD, []))
            ]
            report["role_estimates_by_dataset"][role] = {
                "records": len(role_records),
                **_role_estimate_counts(role_records),
            }
        test_rows = [
            record for record in normalized_records
            if "reserved_test" in record.get("dataset_roles", [])
        ]
        held_out_group_ids = {
            record["split_group_id"] for record in normalized_records
            if record.get("reserved_test_held_out")
        }
        dev_rows = [
            record for record in normalized_records
            if "development" in record.get("dataset_roles", [])
        ]
        report["reserved_test_summary"] = {
            "reserved_test_unique_jobs": len(test_rows),
            "reserved_test_source_counts": {
                source_file: sum(source_file in row.get("source_files", []) for row in test_rows)
                for source_file in sorted({
                    source_file for row in test_rows for source_file in row.get("source_files", [])
                })
            },
            "reserved_test_held_out_split_groups": len(held_out_group_ids),
            "development_jobs_held_out_by_shared_group": sum(
                record.get("reserved_test_held_out", False)
                and "development" in record.get("dataset_roles", [])
                for record in dev_rows
            ),
        }
    return report


def load_jsonl(path: Path) -> list[dict]:
    return load_input_paths([path])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, action="append", required=True,
        help="development JSONL snapshot; repeat for additional inputs",
    )
    parser.add_argument(
        "--reserved-test-input", type=Path, action="append", default=[],
        help="reserved test JSONL snapshot to audit without sampling or training",
    )
    args = parser.parse_args(argv)
    records = load_input_paths(args.input, args.reserved_test_input)
    normalized, normalization_stats = normalize_records(records)
    report = audit_records(records, normalized)
    report["normalization"] = normalization_stats
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
