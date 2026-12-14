import json
from pathlib import Path

import pytest

from src.processing.normalize import html_to_text, normalize_jsonl, normalize_record, normalize_records


def make_record(**updates):
    record = {
        "id": 101,
        "source": "greenhouse",
        "provider": "greenhouse",
        "board_token": "example",
        "company_name": "Example Co",
        "title": "Junior Software Engineer",
        "location": {"name": "Remote"},
        "absolute_url": "https://example.test/jobs/101",
        "content": (
            "<h2>Role</h2><p>Build tools &amp; services. "
            + "Work with engineers to design, test, and maintain reliable software. " * 4
            + "</p><ul><li>Python</li><li>Testing</li></ul>"
        ),
        "retrieved_at": "2026-12-01T12:00:00Z",
    }
    record.update(updates)
    return record


def test_html_to_text_preserves_structure_decodes_entities_and_does_not_truncate():
    long_text = "A" * 25_000
    text = html_to_text(
        "<h2>Responsibilities</h2><p>Build &amp; maintain</p>"
        "<ul><li>First</li><li>Second</li></ul><script>hidden()</script>"
        f"<p>{long_text}</p>"
    )

    assert "Responsibilities\n\nBuild & maintain" in text
    assert "- First" in text and "- Second" in text
    assert "hidden()" not in text
    assert long_text in text


def test_html_to_text_decodes_escaped_html_from_source():
    text = html_to_text("&lt;h2&gt;Role&lt;/h2&gt;&lt;p&gt;Build &amp; test&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;")

    assert "Role" in text
    assert "Build & test" in text
    assert "- Python" in text
    assert "&lt;p&gt;" not in text


def test_normalized_record_retains_full_source_and_omits_missing_canonical_fields():
    record = make_record()
    normalized = normalize_record(record)
    assert normalized["original"] == record
    assert normalized["original"]["content"] == record["content"]
    assert normalized["company"] == "Example Co"
    assert normalized["source_id"] == 101
    assert "description_text" in normalized

    sparse = normalize_record({"source": "greenhouse", "content": ""})
    assert "company" not in sparse
    assert "title" not in sparse
    assert "description_text" not in sparse

    padded = normalize_record(make_record(company_name=" Example Co ", title=" Junior Engineer "))
    assert padded["company"] == "Example Co"
    assert padded["title"] == "Junior Engineer"
    assert padded["original"]["company_name"] == " Example Co "


def test_ids_are_stable_and_source_aware():
    record = make_record()
    assert normalize_record(record)["job_id"] == normalize_record(record)["job_id"]
    other_source = make_record(source="lever", provider="lever", board_token="example")
    assert normalize_record(record)["job_id"] != normalize_record(other_source)["job_id"]
    no_source_id = {"source": "greenhouse", "title": "Engineer", "retrieved_at": "first"}
    later_retrieval = {**no_source_id, "retrieved_at": "later"}
    assert normalize_record(no_source_id)["job_id"] == normalize_record(later_retrieval)["job_id"]


def test_exact_duplicates_are_removed_but_distinct_same_title_jobs_are_retained_and_flagged():
    base = make_record()
    repeated = {**base, "retrieved_at": "2026-12-02T12:00:00Z"}
    similar = make_record(
        id=102,
        absolute_url="https://example.test/jobs/102",
        content=base["content"] + "<p>Additional team context.</p>",
    )
    distinct = make_record(
        id=103,
        absolute_url="https://example.test/jobs/103",
        content="<p>" + ("Different responsibilities and requirements. " * 15) + "</p>",
    )
    normalized, stats = normalize_records([base, repeated, similar, distinct])

    assert stats["records_read"] == 4
    assert stats["exact_duplicates_removed"] == 1
    assert stats["records_written"] == 3
    assert stats["duplicate_job_id_groups"] == 1
    assert stats["duplicate_job_id_records_consolidated"] == 1
    assert stats["potential_near_duplicate_groups"] == 1
    assert len({record["job_id"] for record in normalized}) == 3
    flagged = [record for record in normalized if record.get("review_flags")]
    assert len(flagged) == 2
    assert flagged[0]["split_group_id"] == flagged[1]["split_group_id"]
    unflagged = next(record for record in normalized if not record.get("review_flags"))
    assert unflagged["split_group_id"] == unflagged["job_id"]


def test_duplicate_job_ids_keep_latest_valid_version_and_merge_reserved_membership():
    older = make_record(updated_at="2026-12-01T10:00:00Z", title="Old title")
    newer = make_record(updated_at="2026-12-03T10:00:00Z", title="New title")
    older["__input_provenance"] = [{"dataset_role": "reserved_test", "source_file": "heldout.jsonl"}]
    newer["__input_provenance"] = [{"dataset_role": "development", "source_file": "dev.jsonl"}]

    normalized, stats = normalize_records([older, newer])

    assert len(normalized) == 1
    assert normalized[0]["title"] == "New title"
    assert normalized[0]["duplicate_count"] == 2
    assert normalized[0]["dataset_roles"] == ["development", "reserved_test"]
    assert normalized[0]["reserved_test_held_out"] is True
    assert set(normalized[0]["source_files"]) == {"dev.jsonl", "heldout.jsonl"}
    assert stats["duplicate_job_id_records_consolidated"] == 1


def test_identical_cleaned_descriptions_link_different_titles_and_hold_out_shared_group():
    first = make_record(title="Junior Software Engineer")
    second = make_record(
        id=202,
        title="Account Executive",
        absolute_url="https://example.test/jobs/202",
    )
    second["__input_provenance"] = [{"dataset_role": "reserved_test", "source_file": "test.jsonl"}]

    normalized, stats = normalize_records([first, second])

    assert stats["identical_description_groups"] == 1
    assert normalized[0]["split_group_id"] == normalized[1]["split_group_id"]
    assert all(record["reserved_test_held_out"] for record in normalized)
    assert all("identical_cleaned_description" in record["review_flags"] for record in normalized)


def test_near_duplicate_links_merge_transitively_with_identical_description_links():
    first = make_record(content="<p>" + ("Shared platform responsibilities and qualifications. " * 12) + "</p>")
    second_content = first["content"] + "<p>Small team-specific detail.</p>"
    second = make_record(id=303, content=second_content, absolute_url="https://example.test/jobs/303")
    third = make_record(
        id=304,
        title="Platform Developer",
        content=second_content,
        absolute_url="https://example.test/jobs/304",
    )

    normalized, stats = normalize_records([first, second, third])

    assert stats["duplicate_groups"] == 1
    assert len({record["split_group_id"] for record in normalized}) == 1
    assert all("company_title_near_duplicate" in record["review_flags"] for record in normalized)
    assert all("identical_cleaned_description" in record["review_flags"] for record in normalized)


def test_normalization_group_ids_and_winners_are_independent_of_input_order():
    first = make_record(updated_at="2026-12-01T00:00:00Z")
    second = make_record(id=405, updated_at="2026-12-02T00:00:00Z", content=first["content"] + "<p>New team detail.</p>")
    forward, _ = normalize_records([first, second])
    reverse, _ = normalize_records([second, first])

    assert forward == reverse


def test_jsonl_normalizer_never_overwrites_existing_output(tmp_path: Path):
    source = tmp_path / "input.jsonl"
    destination = tmp_path / "existing.jsonl"
    source.write_text(json.dumps(make_record()) + "\n", encoding="utf-8")
    destination.write_text("existing snapshot\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        normalize_jsonl(source, destination)

    assert destination.read_text(encoding="utf-8") == "existing snapshot\n"


def test_normalizer_accepts_multiple_development_and_reserved_inputs(tmp_path: Path):
    dev_one = tmp_path / "dev-one.jsonl"
    dev_two = tmp_path / "dev-two.jsonl"
    test_input = tmp_path / "reserved.jsonl"
    output = tmp_path / "normalized.jsonl"
    dev_one.write_text(json.dumps(make_record(id=501)) + "\n", encoding="utf-8")
    dev_two.write_text(json.dumps(make_record(id=502, title="Data Analyst")) + "\n", encoding="utf-8")
    test_input.write_text(json.dumps(make_record(id=503, title="Security Analyst")) + "\n", encoding="utf-8")

    stats = normalize_jsonl([dev_one, dev_two], output, [test_input])
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert stats["records_read"] == 3
    assert len(rows) == 3
    reserved_row = next(row for row in rows if row["dataset_roles"] == ["reserved_test"])
    assert reserved_row["reserved_test_held_out"] is True
    assert reserved_row["source_files"] == ["reserved.jsonl"]
    assert all(row["normalized_location"] == "remote" for row in rows)
