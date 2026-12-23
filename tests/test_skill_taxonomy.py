"""Tests for the canonical skill taxonomy and its matching integration."""

from __future__ import annotations

from ml_project.matching_signals import normalize_skill, skill_coverage
from ml_project.skill_taxonomy import (
    SKILL_TAXONOMY_VERSION,
    canonical_skill,
    explain_relation,
    related_group,
    resolve_skill,
)


def test_medical_terminology_synonyms_are_equivalent():
    assert canonical_skill("Healthcare Terminology") == "medical terminology"

    relation = explain_relation("Medical Terminology", "Healthcare Terminology")

    assert relation["status"] == "matched"
    assert relation["required_canonical"] == relation["candidate_canonical"]
    assert "Synonym" in relation["reason"]


def test_related_skill_is_reported_but_never_matched():
    relation = explain_relation("Medical Terminology", "Medical Interpretation")

    assert relation["status"] == "related"
    assert related_group("medical terminology", "medical interpretation") is not None


def test_lookalike_skills_stay_distinct():
    # Similar strings, different skills: no taxonomy entry may merge these.
    assert explain_relation("SQL", "SQLAlchemy")["status"] == "missing"
    assert explain_relation("React", "React Native")["status"] == "missing"
    assert explain_relation("Java", "JavaScript")["status"] == "missing"


def test_existing_aliases_are_preserved():
    assert normalize_skill("JS") == "javascript"
    assert normalize_skill("  React.js ") == "react"
    assert normalize_skill("ASP NET") == "asp.net"
    assert normalize_skill("py") == "python"


def test_unknown_skill_is_normalized_not_invented():
    resolution = resolve_skill("  Quantum   Cooking ")

    assert resolution.normalized == "quantum cooking"
    assert resolution.canonical == "quantum cooking"
    assert resolution.alias_applied is False


def test_skill_coverage_reports_related_separately():
    result = skill_coverage(
        "Medical Terminology; Confidentiality",
        "Healthcare Terminology; HIPAA",
    )

    assert result["matched_skills"] == ["Medical Terminology"]
    assert result["related_skills"] == ["Confidentiality"]
    assert result["missing_skills"] == []
    # Only the equivalent match counts: 1 of 2 required skills.
    assert result["skill_coverage_percent"] == 50.0


def test_skill_coverage_details_cover_every_required_skill():
    result = skill_coverage(
        "Medical Terminology; Confidentiality",
        "Healthcare Terminology; HIPAA",
    )

    assert [detail["status"] for detail in result["skill_match_details"]] == [
        "matched",
        "related",
    ]


def test_skill_coverage_is_empty_safe():
    result = skill_coverage("", "Python")

    assert result["skill_coverage_percent"] == 0.0
    assert result["matched_skills"] == []
    assert result["related_skills"] == []
    assert result["missing_skills"] == []


def test_taxonomy_version_is_recorded():
    assert SKILL_TAXONOMY_VERSION
    relation = explain_relation("Python", "py")
    assert relation["taxonomy_version"] == SKILL_TAXONOMY_VERSION
