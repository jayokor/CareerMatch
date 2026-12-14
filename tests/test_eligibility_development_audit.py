from scripts.audit_eligibility_development import _summarize


def test_eligibility_audit_uses_only_separately_approved_development_rows():
    rows = [
        {
            "job_id": "approved-eligible",
            "eligibility_approved": True,
            "eligibility_human_approved": True,
            "eligibility_status": "eligible",
            "title": "Engineer",
            "description_text": "Must be currently enrolled.",
        },
        {
            "job_id": "approved-ineligible",
            "eligibility_approved": True,
            "eligibility_human_approved": True,
            "eligibility_status": "ineligible",
            "title": "Engineer",
            "description_text": "Must be currently enrolled.",
        },
        {
            "job_id": "ai-reassessed-only",
            "eligibility_approved": False,
            "eligibility_human_approved": False,
            "eligibility_review_status": "reassessed_after_profile_update",
            "eligibility_status": "eligible",
            "title": "Engineer",
            "description_text": "Must be currently enrolled.",
        },
    ]
    profile = {"eligibility_attributes": {"current_enrollment": True}}

    report = _summarize(rows, profile)

    assert report["approved_count"] == 2
    assert report["gold_counts"] == {
        "eligible": 1,
        "uncertain": 0,
        "ineligible": 1,
    }
    assert report["predicted_counts"] == {
        "eligible": 2,
        "uncertain": 0,
        "ineligible": 0,
    }
    assert report["requirement_detection"]["rows_with_any_supported_check"] == 2
