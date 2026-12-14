"""Load candidate features from a local profile without exposing its contents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def load_candidate_profile(path: str | Path) -> dict:
    """Load a local profile and validate its top-level structure."""
    with Path(path).open(encoding="utf-8") as stream:
        profile = json.load(stream)
    if not isinstance(profile, dict) or not isinstance(profile.get("schema_version"), int):
        raise ValueError("candidate profile must be a versioned JSON object")
    return profile


def _unique(values: list[object]) -> tuple[str, ...]:
    result: dict[str, str] = {}
    for value in values:
        text = str(value or "").strip()
        if text:
            result.setdefault(text.casefold(), text)
    return tuple(result.values())


def profile_terms(profile: Mapping) -> dict[str, tuple[str, ...]]:
    """Return user-supplied skills and career interests for transparent matching."""
    goals = profile.get("career_goals") or {}
    skills = [
        item.get("name", "")
        for item in profile.get("skills", [])
        if isinstance(item, Mapping)
    ]
    interests = list(goals.get("special_interests") or [])
    interests.extend(goals.get("target_job_types") or [])
    interests.extend(
        item.get("area", "")
        for item in goals.get("interest_priority_order") or []
        if isinstance(item, Mapping)
    )
    return {"skills": _unique(skills), "career_interests": _unique(interests)}


def profile_background_text(profile: Mapping) -> str:
    """Build local-only semantic background text from skills, education, and experience."""
    sections: list[str] = []
    terms = profile_terms(profile)
    if terms["skills"]:
        sections.append("Skills: " + "; ".join(terms["skills"]))
    goals = profile.get("career_goals") or {}
    interests = list(goals.get("special_interests") or [])
    interests.extend(
        item.get("area", "")
        for item in goals.get("interest_priority_order") or []
        if isinstance(item, Mapping)
    )
    if interests:
        sections.append("Career interests: " + "; ".join(_unique(interests)))
    education = [
        " ".join(
            str(item.get(key) or "").strip()
            for key in ("degree", "field")
            if item.get(key)
        )
        for item in profile.get("education", [])
        if isinstance(item, Mapping)
    ]
    if education:
        sections.append("Education: " + "; ".join(education))
    experience = [
        " ".join(
            str(item.get(key) or "").strip()
            for key in ("role", "summary")
            if item.get(key)
        )
        for item in profile.get("professional_experience", [])
        if isinstance(item, Mapping)
    ]
    if experience:
        sections.append("Experience: " + "; ".join(experience))
    projects = []
    for item in profile.get("projects", []):
        if not isinstance(item, Mapping):
            continue
        parts = [
            str(item.get(key) or "").strip()
            for key in ("name", "description")
            if item.get(key)
        ]
        parts.extend(str(value).strip() for value in item.get("technologies") or [] if value)
        if parts:
            projects.append(" ".join(parts))
    if projects:
        sections.append("Projects: " + "; ".join(projects))
    return "\n\n".join(sections)
