"""Conservative, evidence-backed eligibility checks separate from relevance ranking."""

from __future__ import annotations

import re
from collections.abc import Mapping


_DEGREE_LEVELS = (
    (4, re.compile(r"\b(?:ph\.?d\.?|doctoral)\b", re.I)),
    (3, re.compile(r"\b(?:master'?s?|graduate)\b", re.I)),
    (2, re.compile(r"\b(?:bachelor'?s?|undergraduate)\b", re.I)),
    (1, re.compile(r"\bassociate(?:'s)?\b", re.I)),
)
_DEGREE_TERM = r"(?:bachelor'?s?|master'?s?|doctoral|ph\.?d\.?|associate(?:'s)?)"
_EXPERIENCE = re.compile(
    r"\b(?:at least|minimum(?: of)?|a minimum of)\s+"
    r"(?P<minimum>\d+(?:\.\d+)?)\s*(?:\+|[-–—]\s*\d+(?:\.\d+)?|\bto\s+\d+(?:\.\d+)?)?"
    r"\s+years?(?:\s+of)?\s+(?:(?:professional|industry|work|relevant|related)\s+)?experience\b"
    r"|\b(?P<bare_minimum>\d+(?:\.\d+)?)\s*"
    r"(?:\+|[-–—]\s*\d+(?:\.\d+)?|\bto\s+\d+(?:\.\d+)?)?"
    r"\s+years?\s+(?:of\s+)?(?:(?:professional|industry|work|relevant|related)\s+)?experience\b",
    re.I,
)
_GRADUATION_YEAR = re.compile(
    r"\b(?:class of|graduat(?:e|ing|ion)[^\d]{0,30})\s*"
    r"(?P<start>20\d{2})(?:\s*(?:-|–|—|to|through|and)\s*(?P<end>20\d{2}))?\b",
    re.I,
)
_US_CITIZEN = re.compile(
    r"\b(?:must be|requires?|only)(?: a)?\s+u\.?s\.?\s+citizen\b"
    r"|\bu\.?s\.?\s+citizenship required\b",
    re.I,
)
_COUNTRY_PATTERN = (
    r"(?:United States of America|United States|U\.?S\.?A\.?|USA|US|Canada|"
    r"United Kingdom|UK|Ireland|Australia|Germany|France|India|Singapore|Japan|"
    r"Netherlands|Spain|Italy|Switzerland|Poland|Mexico|Brazil|New Zealand|"
    r"Israel|South Africa)"
)
_WORK_AUTHORIZATION = re.compile(
    r"\b(?:must be|required to be|requires? applicants? to be)\b[^.\n]{0,70}"
    r"\b(?:legally )?(?:authorized|eligible|permitted) to work\b"
    r"(?:\s+(?:in|within)\s+(?:the\s+)?(?P<country>" + _COUNTRY_PATTERN + r")(?=\b|[^A-Za-z0-9]))?"
    r"|\b(?:authorized|eligible|permitted) to work\s+(?:in|within)\s+(?:the\s+)?"
    r"(?P<country2>" + _COUNTRY_PATTERN + r")(?=\b|[^A-Za-z0-9])",
    re.I,
)
_ACTIVE_CLEARANCE = re.compile(
    r"\b(?:must have|requires?|require)\s+(?:an?\s+)?(?:active|current)\b[^.\n]{0,60}\bclearance\b"
    r"|\bactive clearance required\b",
    re.I,
)
_OBTAIN_CLEARANCE = re.compile(
    r"\b(?:able|eligible|willing|required)\b[^.\n]{0,50}\b(?:obtain|obtainable|get)\b"
    r"[^.\n]{0,50}\bclearance\b|\bclearance eligibility required\b",
    re.I,
)
_NO_SPONSORSHIP = re.compile(
    r"\b(?:will not|unable to|cannot|does not)\s+sponsor\b"
    r"|\bno (?:visa )?sponsorship\b|\bwithout (?:future )?sponsorship\b",
    re.I,
)
_ENROLLMENT = re.compile(
    r"\b(?:must be|currently)\s+(?:actively )?enrolled\b"
    r"|\bmust be a current student\b|\bcurrent enrollment required\b"
    r"|\b(?:must|required to|requires? applicants? to)\s+remain enrolled\b"
    r"|\bmust be enrolled (?:throughout|during|for the duration of)\b"
    r"|\band remain enrolled (?:throughout|during|for the duration of)\b",
    re.I,
)
_UNPAID = re.compile(r"\b(?:unpaid|uncompensated|volunteer position)\b", re.I)
_PAID = re.compile(
    r"\b(?:paid (?:internship|intern|position|role|opportunity|program)|"
    r"salary|hourly wage|annual wage|stipend|compensation)\b",
    re.I,
)
_PREFERRED = re.compile(r"\b(?:preferred|preferably|nice to have|a plus|bonus|desired)\b", re.I)
_YEAR = re.compile(r"\b20\d{2}\b")
_HARD_TIMING = re.compile(
    r"\b(?:must be available|availability required|internship runs|program dates|"
    r"start date is|must start by|must be able to start)\b",
    re.I,
)
_SEASONAL_INTERNSHIP = re.compile(
    r"\b(?:internship|intern|co-?op)\b[^.\n]{0,80}\b(?:summer|fall|spring|winter|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b(?:summer|fall|spring|winter)\b[^.\n]{0,80}\b(?:internship|intern|co-?op)\b",
    re.I,
)
_UNCLASSIFIED_MANDATORY_CUE = re.compile(
    r"\b(?:must|mandatory|requirements?|requires?|only applicants)\b",
    re.I,
)
_DEGREE_REQUIRED = re.compile(
    r"\b" + _DEGREE_TERM + r"(?:\s*(?:,|or|and)\s*(?:a\s+)?" + _DEGREE_TERM + r")*"
    r"\s+(?:degree\s+)?(?:is\s+)?required\b|\bmust have\b[^.\n]{0,60}\bdegree\b",
    re.I,
)
_SUPPORTED_MANDATORY_PATTERNS = (
    _DEGREE_REQUIRED,
    _ENROLLMENT,
    _GRADUATION_YEAR,
    _EXPERIENCE,
    _US_CITIZEN,
    _WORK_AUTHORIZATION,
    _ACTIVE_CLEARANCE,
    _OBTAIN_CLEARANCE,
    _NO_SPONSORSHIP,
    _HARD_TIMING,
    _SEASONAL_INTERNSHIP,
    _UNPAID,
    _PAID,
)


def _posting_text(record: Mapping) -> str:
    return "\n".join(
        str(value or "")
        for value in (record.get("title"), record.get("description_text"))
    )


def _evidence(text: str, match: re.Match) -> str:
    start = max(0, match.start() - 70)
    end = min(len(text), match.end() + 70)
    return " ".join(text[start:end].split())


def _is_preferred(text: str, match: re.Match) -> bool:
    separators = (".", ";", "\n")
    starts = [text.rfind(separator, 0, match.start()) for separator in separators]
    start = max(starts) + 1
    ends = [
        position
        for separator in separators
        if (position := text.find(separator, match.end())) >= 0
    ]
    end = min(ends) if ends else len(text)
    return bool(_PREFERRED.search(text[start:end]))


def _degree_level(value: object) -> int | None:
    text = str(value or "")
    return next((level for level, pattern in _DEGREE_LEVELS if pattern.search(text)), None)


def _degree_requirement_level(value: object) -> int | None:
    text = str(value or "")
    levels = [level for level, pattern in _DEGREE_LEVELS if pattern.search(text)]
    return min(levels) if levels else None


def _country_key(value: object) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    aliases = {
        "us": "united states",
        "u s": "united states",
        "usa": "united states",
        "u s a": "united states",
        "united states of america": "united states",
        "uk": "united kingdom",
        "nz": "new zealand",
    }
    return aliases.get(key, key)


def _authorization_for_country(attributes: Mapping, country: str | None) -> bool | None:
    authorization_by_country = attributes.get("work_authorization_by_country")
    target = _country_key(country) if country else None
    if isinstance(authorization_by_country, Mapping):
        for key, value in authorization_by_country.items():
            if target and _country_key(key) != target:
                continue
            if isinstance(value, bool):
                return value

    status_text = str(attributes.get("work_authorization") or "").casefold()
    normalized_status = re.sub(r"[^a-z0-9]+", " ", status_text).strip()
    if target:
        country_names = {
            "united states": ("united states", "united states of america", "u s", "usa"),
            "united kingdom": ("united kingdom", "uk"),
            "new zealand": ("new zealand", "nz"),
        }.get(target, (target,))
        if not any(name in normalized_status for name in country_names):
            return True if target == "united states" and attributes.get("us_citizenship") is True else None
    positive = bool(re.search(r"\b(?:authorized|eligible|permitted)\b", normalized_status))
    negative = bool(re.search(r"\b(?:not|no|unknown|unverified|unauthorized)\b", normalized_status))
    if positive and not negative:
        return True
    if negative:
        return False
    if target == "united states" and attributes.get("us_citizenship") is True:
        return True
    return None


def _profile_years(profile: Mapping) -> set[int]:
    goals = profile.get("career_goals") or {}
    note = str(goals.get("graduation_eligibility_note") or "")
    years = {int(year) for year in _YEAR.findall(note)}
    for item in profile.get("education", []):
        if isinstance(item, Mapping):
            years.update(int(year) for year in _YEAR.findall(str(item.get("awarded") or "")))
    return years


def assess_eligibility(record: Mapping, profile: Mapping) -> dict:
    """Assess explicit mandatory conflicts; missing profile facts remain uncertain."""
    text = _posting_text(record)
    attributes = profile.get("eligibility_attributes") or {}
    goals = profile.get("career_goals") or {}
    conflicts: list[str] = []
    uncertainties: list[str] = []
    evidence: list[str] = []
    checks: list[str] = []

    degree_match = _DEGREE_REQUIRED.search(text)
    if degree_match and not _is_preferred(text, degree_match):
        checks.append("degree")
        requirement = _degree_requirement_level(degree_match.group(0))
        candidate = _degree_level(attributes.get("degree_requirement_highest_awarded"))
        if candidate is None:
            awarded = [
                level
                for item in profile.get("education", [])
                if isinstance(item, Mapping)
                and re.search(
                    r"\b(?:awarded|completed|graduated|yes|true)\b",
                    str(item.get("awarded") or ""),
                    re.I,
                )
                and not re.search(
                    r"\b(?:not|expected|in progress|pending)\b",
                    str(item.get("awarded") or ""),
                    re.I,
                )
                for level in [_degree_level(item.get("degree"))]
                if level is not None
            ]
            candidate = max(awarded, default=None)
        if requirement is None or candidate is None:
            uncertainties.append("A mandatory degree requirement cannot be resolved from verified profile metadata.")
        elif candidate < requirement:
            conflicts.append("A mandatory degree level exceeds the profile's verified awarded degree.")
        evidence.append(_evidence(text, degree_match))

    enrollment = _ENROLLMENT.search(text)
    if enrollment:
        checks.append("enrollment")
        current = attributes.get("current_enrollment")
        if current is False:
            conflicts.append("The posting requires current enrollment, which conflicts with the profile.")
        elif current is not True:
            uncertainties.append("Current enrollment is required but its profile status is unknown.")
        evidence.append(_evidence(text, enrollment))

    graduation_matches = list(_GRADUATION_YEAR.finditer(text))
    if graduation_matches:
        checks.append("graduation_timing")
        allowed_years = _profile_years(profile)
        posted_years = set()
        for match in graduation_matches:
            start_year = int(match.group("start"))
            end_year = int(match.group("end") or start_year)
            if start_year > end_year:
                start_year, end_year = end_year, start_year
            posted_years.update(range(start_year, end_year + 1))
        if not allowed_years:
            uncertainties.append("A graduation-year condition is present but no profile year is available.")
        elif not (allowed_years & posted_years):
            conflicts.append("The required graduation year does not match the profile's available graduation years.")
        evidence.extend(_evidence(text, match) for match in graduation_matches)

    experience_matches = list(_EXPERIENCE.finditer(text))
    for match in experience_matches:
        if _is_preferred(text, match):
            continue
        checks.append("experience")
        required = float(match.group("minimum") or match.group("bare_minimum"))
        actual = attributes.get("current_fulltime_professional_experience_years")
        if actual is None:
            actual = attributes.get("professional_years_for_matching")
        if actual is None:
            uncertainties.append("A minimum experience requirement is present but profile experience is unverified.")
        else:
            try:
                years = float(actual)
            except (TypeError, ValueError):
                uncertainties.append("A minimum experience requirement is present but profile experience is unverified.")
            else:
                if years < required:
                    conflicts.append("The mandatory experience minimum exceeds verified matching experience.")
        evidence.append(_evidence(text, match))

    citizen = _US_CITIZEN.search(text)
    if citizen:
        checks.append("citizenship")
        status = attributes.get("us_citizenship")
        if status is False:
            conflicts.append("The posting requires U.S. citizenship, which conflicts with the profile.")
        elif status is not True:
            uncertainties.append("U.S. citizenship is required but its profile status is unknown.")
        evidence.append(_evidence(text, citizen))

    no_sponsor = _NO_SPONSORSHIP.search(text)
    if no_sponsor:
        checks.append("sponsorship")
        status = attributes.get("sponsorship_needed")
        if status is True:
            conflicts.append("The posting does not offer sponsorship but the profile indicates sponsorship is needed.")
        elif status is not False:
            uncertainties.append("Sponsorship is unavailable but the profile's sponsorship status is unknown.")
        evidence.append(_evidence(text, no_sponsor))

    work_authorization = _WORK_AUTHORIZATION.search(text)
    if work_authorization and not _is_preferred(text, work_authorization):
        checks.append("work_authorization")
        country = work_authorization.group("country") or work_authorization.group("country2")
        status = _authorization_for_country(attributes, country)
        if status is False:
            conflicts.append("The posting requires work authorization that the profile does not confirm.")
        elif status is True:
            pass
        else:
            location = f" in {_country_key(country)}" if country else ""
            uncertainties.append(
                f"Work authorization{location} is mandatory but the profile does not establish a verified match."
            )
        evidence.append(_evidence(text, work_authorization))

    active_clearance = _ACTIVE_CLEARANCE.search(text)
    if active_clearance:
        checks.append("active_clearance")
        clearance = (attributes.get("clearance_status") or {}).get("verified_current_status")
        normalized = str(clearance or "").casefold()
        if not clearance:
            uncertainties.append("An active clearance is mandatory but no verified current clearance is recorded.")
        elif (
            "active" not in normalized
            or re.search(r"\b(?:not|no|inactive|expired|without|pending)\b", normalized)
        ):
            conflicts.append("The posting requires an active clearance not confirmed by verified profile status.")
        evidence.append(_evidence(text, active_clearance))

    obtain_clearance = _OBTAIN_CLEARANCE.search(text)
    if obtain_clearance and not active_clearance:
        checks.append("clearance_eligibility")
        verified = (attributes.get("clearance_status") or {}).get("verified_current_status")
        if verified:
            normalized = str(verified).casefold()
            if any(word in normalized for word in ("not eligible", "cannot obtain", "ineligible")):
                conflicts.append("The posting requires clearance eligibility that the verified profile does not establish.")
            else:
                uncertainties.append("Clearance eligibility is required but is not confirmed by the available profile status.")
        else:
            uncertainties.append("The ability to obtain a clearance is required but is not verified in the profile.")
        evidence.append(_evidence(text, obtain_clearance))

    if attributes.get("location_required"):
        location_rule = str(attributes["location_required"]).casefold()
        job_location = str(record.get("normalized_location") or "").casefold()
        hard_location = any(marker in location_rule for marker in ("only", "must", "required"))
        accepted_locations = [
            str(value or "").casefold()
            for value in goals.get("acceptable_locations") or []
            if value
        ]
        location_compact = re.sub(r"[^a-z0-9]+", " ", job_location).strip()
        accepted_match = (
            "remote only" in location_rule
            and any(marker in job_location for marker in ("remote", "work from home"))
        ) or any(
            re.sub(r"[^a-z0-9]+", " ", value).strip() in location_compact
            for value in accepted_locations
            if re.sub(r"[^a-z0-9]+", " ", value).strip()
        )
        remote_conflict = "remote only" in location_rule and job_location and not any(
            marker in job_location for marker in ("remote", "work from home")
        )
        us_only_conflict = (
            hard_location
            and any(marker in location_rule for marker in ("u.s.", "united states", "usa"))
            and job_location
            and not any(marker in job_location for marker in ("u.s.", "united states", "usa", "remote"))
            and any(marker in job_location for marker in ("canada", "india", "uk", "united kingdom"))
        )
        if hard_location:
            checks.append("location")
        if remote_conflict or us_only_conflict:
            conflicts.append("The posting's location conflicts with an explicit profile location requirement.")
            evidence.append(str(record.get("normalized_location") or ""))
        elif hard_location and not job_location:
            uncertainties.append("A mandatory location condition is present but the posting location is unavailable.")
        elif hard_location and job_location and not accepted_match:
            relocation = attributes.get("role_open_to_relocation")
            if relocation is False and "remote" not in job_location:
                uncertainties.append("The posting location does not match an explicit profile requirement; relocation is not confirmed.")
            elif relocation is not True:
                uncertainties.append("The posting location may conflict with an explicit profile requirement.")
            evidence.append(str(record.get("normalized_location") or ""))

    timing_match = _HARD_TIMING.search(text)
    seasonal_match = _SEASONAL_INTERNSHIP.search(text)
    if timing_match or seasonal_match:
        checks.append("timing")
        timing = (profile.get("career_goals") or {}).get("timing_availability") or {}
        role_text = (str(record.get("title") or "") + " " + text).casefold()
        relevant = []
        for season, key in (
            ("summer", "summer_internships"),
            ("co-op", "coops"),
            ("coop", "coops"),
            ("full-time", "full_time_while_enrolled"),
        ):
            if season in role_text:
                relevant.append(str(timing.get(key) or "").casefold())
        availability = " ".join(relevant)
        if re.search(r"\b(?:unavailable|not available|cannot|unable to)\b", availability):
            conflicts.append("The posting's mandatory timing conflicts with the profile's stated availability.")
        elif not re.search(r"\b(?:available|can work|able to)\b", availability):
            uncertainties.append("The posting has a mandatory timing condition but profile availability is not confirmed.")
        evidence.append(_evidence(text, timing_match or seasonal_match))

    hard_excludes = (profile.get("career_goals") or {}).get("role_preferences", {}).get("hard_exclude") or []
    for phrase in hard_excludes:
        clean_phrase = str(phrase or "").strip()
        if clean_phrase and re.search(rf"(?<!\w){re.escape(clean_phrase)}(?!\w)", text, re.I):
            checks.append("hard_exclusion")
            conflicts.append("The posting matches an explicit hard-exclusion condition in the profile.")
            match = re.search(rf"(?<!\w){re.escape(clean_phrase)}(?!\w)", text, re.I)
            if match:
                evidence.append(_evidence(text, match))

    if goals.get("paid_opportunity_required") is True:
        checks.append("compensation")
        unpaid = _UNPAID.search(text)
        if unpaid:
            conflicts.append("The profile requires paid opportunities but the posting explicitly identifies this role as unpaid.")
            evidence.append(_evidence(text, unpaid))
        else:
            paid = _PAID.search(text)
            if paid:
                evidence.append(_evidence(text, paid))
            else:
                uncertainties.append(
                    "The profile requires a paid opportunity but compensation is not established by the posting."
                )

    sentences = re.split(r"(?<=[.!?;\n])", text)
    for sentence in sentences:
        clauses = re.split(
            r"\b(?:and|or)\b(?=\s*(?:must|mandatory|requires?|required)\b)",
            sentence,
            flags=re.I,
        )
        for clause in clauses:
            if (
                _UNCLASSIFIED_MANDATORY_CUE.search(clause)
                and not _PREFERRED.search(clause)
                and not any(pattern.search(clause) for pattern in _SUPPORTED_MANDATORY_PATTERNS)
            ):
                checks.append("unclassified_mandatory")
                uncertainties.append(
                    "A mandatory condition is present but is not covered by a supported eligibility rule."
                )
                evidence.append(" ".join(clause.split())[:180])

    if not checks and not conflicts and not uncertainties:
        uncertainties.append(
            "No applicable mandatory requirement was identified and resolved from the available posting and profile."
        )

    status = "ineligible" if conflicts else "uncertain" if uncertainties else "eligible"
    return {
        "status": status,
        "reasons": conflicts + uncertainties,
        "evidence": list(dict.fromkeys(item for item in evidence if item)),
        "warnings": uncertainties,
        "checks_performed": sorted(set(checks)),
        "policy": "mandatory-conflicts-only-v3",
    }


def retain_eligible_candidates(records: list[dict], profile: Mapping) -> tuple[list[dict], dict]:
    """Drop only predicted-ineligible rows and retain uncertain rows with warnings."""
    retained: list[dict] = []
    statuses = {"eligible": 0, "uncertain": 0, "ineligible": 0}
    for record in records:
        assessment = assess_eligibility(record, profile)
        statuses[assessment["status"]] += 1
        if assessment["status"] != "ineligible":
            retained.append({**record, "eligibility_prediction": assessment})
    return retained, {
        "input_count": len(records),
        "retained_count": len(retained),
        "excluded_ineligible": statuses["ineligible"],
        "uncertain_retained": statuses["uncertain"],
        "eligible_retained": statuses["eligible"],
        "statuses": statuses,
    }
