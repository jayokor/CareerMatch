from scripts.audit_jobs import audit_records


def test_audit_reports_weak_role_estimates_duplicates_and_examples():
    records = [
        {
            "id": 1,
            "title": "Entry-Level Security Engineer",
            "company_name": "Example",
            "location": {"name": "Remote"},
            "absolute_url": "https://example.test/jobs/1",
            "content": "<h2>About</h2><p>Build secure systems.</p>",
        },
        {
            "id": 1,
            "title": "Entry-Level Security Engineer",
            "company_name": "Example",
            "location": {"name": "Remote"},
            "absolute_url": "https://example.test/jobs/1",
            "content": "<h2>About</h2><p>Build secure systems.</p>",
        },
        {"title": "", "content": ""},
    ]

    report = audit_records(records)

    assert report["records"] == 3
    assert report["descriptions"]["readable_text_characters"]["min"] is not None
    assert report["raw_field_availability"]["id"]["present"] == 2
    assert report["raw_field_availability"]["content"]["missing_or_empty"] == 1
    assert report["duplicates"]["ids"]["duplicate_groups"] == 1
    assert report["duplicates"]["urls"]["duplicate_groups"] == 1
    assert report["exploratory_role_estimates"]["early_career_and_technical_count"] == 2
    assert "not labels or eligibility decisions" in report["exploratory_role_estimates"]["caveat"]
    missing_record = next(
        example for example in report["unusual_or_inconsistent_examples"] if example["id"] == ""
    )
    assert missing_record["flags"] == [
        "missing_title",
        "missing_employer",
        "missing_location",
        "missing_description",
    ]


def test_audit_breaks_seniority_out_with_precedence_and_reports_unrelated_domain():
    titles = [
        "Data Science Intern",
        "Associate Application Engineer (2027 Graduates)",
        "Senior Junior Engineer",
        "Junior Software Engineer",
        "Mid-Level Network Administrator",
        "Software Engineer",
        "Cloud Security Engineer",
        "Account Executive",
    ]
    records = [
        {
            "id": index,
            "title": title,
            "content": "Kubernetes and threat detection" if title == "Cloud Security Engineer" else "",
        }
        for index, title in enumerate(titles)
    ]

    estimates = audit_records(records)["exploratory_role_estimates"]

    assert estimates["seniority_counts"] == {
        "internship": 1,
        "new_graduate": 1,
        "senior": 1,
        "junior": 1,
        "mid_level": 1,
        "unknown": 3,
    }
    assert estimates["technical_domain_counts"]["systems_networking"] == 1
    assert estimates["technical_domain_counts"]["cloud_devops"] == 1
    assert estimates["technical_domain_counts"]["cybersecurity"] == 1
    assert estimates["technical_domain_counts"]["unrelated"] == 4
    assert estimates["records_with_multiple_technical_domains"] == 1


def test_explicit_title_level_wins_over_generic_description_mentions():
    from scripts.audit_jobs import estimate_role

    level, domains = estimate_role(
        "Senior Software Engineer",
        "This team includes interns, junior engineers, and new graduates.",
    )

    assert level == "senior"
    assert "software_engineering" in domains


def test_reserved_test_membership_is_reported_and_shared_group_is_held_out():
    from src.processing.normalize import normalize_records
    from src.processing.normalize import INPUT_PROVENANCE_FIELD

    development = {
        "id": 11,
        "source": "greenhouse",
        "provider": "greenhouse",
        "board_token": "sample",
        "title": "Engineer",
        "company_name": "Example",
        "content": "<p>" + ("Shared description for a role. " * 8) + "</p>",
        INPUT_PROVENANCE_FIELD: [{"dataset_role": "development", "source_file": "dev.jsonl"}],
    }
    test = {
        **development,
        "id": 12,
        "title": "Developer",
        INPUT_PROVENANCE_FIELD: [{"dataset_role": "reserved_test", "source_file": "test.jsonl"}],
    }
    records = [development, test]
    normalized, _ = normalize_records(records)
    report = audit_records(records, normalized)

    assert report["source_membership"]["dataset_role_counts"] == {
        "development": 1,
        "reserved_test": 1,
    }
    assert report["reserved_test_summary"]["reserved_test_unique_jobs"] == 1
    assert report["reserved_test_summary"]["reserved_test_held_out_split_groups"] == 1
    assert report["reserved_test_summary"]["development_jobs_held_out_by_shared_group"] == 1
