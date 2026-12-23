"""Canonical skill taxonomy for explainable skill matching.

Recruitment skills are free text: "Healthcare Terminology", "Medical
Terminology", "JS" and "JavaScript" can describe the same idea while
"SQL" and "SQLAlchemy" look similar but are different skills. Comparing
raw strings therefore reports false "missing skill" results.

This module is the single, deterministic knowledge layer used by
:func:`ml_project.matching_signals.skill_coverage`:

* **Equivalent aliases** -- ``SKILL_CONCEPTS`` maps a canonical skill to
  every known alias. Two values with the same canonical skill are a real
  match (e.g. ``Healthcare Terminology`` -> ``medical terminology``).
* **Related skills** -- ``RELATED_SKILL_GROUPS`` records skills that belong
  to the same family but are not interchangeable (e.g. medical terminology
  vs medical interpretation). They are reported separately and never counted
  as matched.
* **No fuzzy guessing** -- unknown values stay distinct, so ``React`` never
  matches ``React Native`` and ``SQL`` never matches ``SQLAlchemy``.

Everything is normalized the same way as the matching code has always done
(case-folded, whitespace-collapsed, punctuation preserved). The catalog is
versioned so a change can be recorded alongside model metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

#: Bump when aliases or related groups change in a way that can change scores.
SKILL_TAXONOMY_VERSION = "1.0"

#: Canonical skill -> known aliases (canonical name is implicit).
#:
#: Keep entries lowercase and punctuation-preserving. An alias may appear in
#: only one concept; ``_ALIAS_TO_CANONICAL`` fails loudly on conflicts.
SKILL_CONCEPTS: dict[str, tuple[str, ...]] = {
    # -- Software / data -------------------------------------------------
    "javascript": ("js", "java script"),
    "typescript": ("ts",),
    "react": ("react.js", "reactjs"),
    "react native": ("react-native",),
    "node.js": ("nodejs", "node js"),
    "python": ("py",),
    "sql": ("structured query language",),
    "sqlalchemy": (),
    "postgresql": ("postgres", "psql", "postgres sql"),
    "c++": ("cpp", "c plus plus"),
    "c#": ("csharp", "c sharp"),
    "machine learning": ("ml",),
    "natural language processing": ("nlp",),
    "asp.net": ("asp net", "aspnet"),
    "docker": (),
    "kubernetes": ("k8s",),
    "amazon web services": ("aws",),
    "google cloud platform": ("gcp",),
    "microsoft azure": ("azure",),
    "excel": ("microsoft excel", "ms excel"),
    "power bi": ("powerbi",),
    "git": (),
    "github": (),
    # -- Healthcare / medical --------------------------------------------
    "medical terminology": (
        "healthcare terminology",
        "clinical terminology",
        "medical terms",
        "healthcare terms",
        "clinical terms",
        "medical vocabulary",
        "healthcare vocabulary",
        "clinical vocabulary",
    ),
    "medical interpretation": (
        "medical interpreter",
        "healthcare interpretation",
        "clinical interpretation",
        "medical interpreting",
        "healthcare interpreting",
        "medical interpreter services",
    ),
    "medical transcription": (
        "healthcare transcription",
        "clinical transcription",
    ),
    "medical coding": ("healthcare coding", "clinical coding"),
    "electronic health records": (
        "ehr",
        "emr",
        "electronic medical records",
        "electronic health record",
    ),
    "icd-10": ("icd 10", "icd10", "icd-10 coding", "icd 10 coding"),
    "cpt coding": ("cpt", "current procedural terminology", "cpt-4"),
    "hipaa": (
        "hipaa compliance",
        "health insurance portability and accountability act",
    ),
    "confidentiality": ("data confidentiality", "patient confidentiality"),
    "anatomy": ("human anatomy",),
    "physiology": (),
    "pharmacology": (),
    "patient care": ("patient support", "direct patient care"),
    "healthcare administration": ("health administration", "healthcare management"),
}

#: Skills that are related but NOT interchangeable. Each group is a family;
#: membership only produces a "related" explanation, never a match.
RELATED_SKILL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "medical terminology",
            "medical interpretation",
            "medical transcription",
            "medical coding",
        }
    ),
    frozenset({"medical terminology", "anatomy", "physiology", "pharmacology"}),
    frozenset({"confidentiality", "hipaa"}),
    frozenset({"electronic health records", "icd-10", "cpt coding", "medical coding"}),
    frozenset({"postgresql", "sql"}),
    frozenset({"docker", "kubernetes"}),
    frozenset({"react", "javascript", "typescript", "node.js"}),
    frozenset({"machine learning", "natural language processing"}),
    frozenset({"excel", "power bi"}),
    frozenset({"amazon web services", "google cloud platform", "microsoft azure"}),
)


def normalize_skill_text(value: object) -> str:
    """Normalize a skill value exactly like the matching code always has.

    Case-folds and collapses whitespace while preserving punctuation, so
    ``C++``, ``C#`` and ``ASP.NET`` stay distinct. ``None`` and NaN become an
    empty string.
    """
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return " ".join(str(value).casefold().split())


def _build_alias_map() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for canonical, values in SKILL_CONCEPTS.items():
        for alias in (canonical, *values):
            normalized = normalize_skill_text(alias)
            if not normalized:
                raise RuntimeError("Skill taxonomy contains an empty alias.")
            existing = aliases.get(normalized)
            if existing is not None and existing != canonical:
                raise RuntimeError(
                    f"Skill alias {normalized!r} maps to both {existing!r} and "
                    f"{canonical!r}."
                )
            aliases[normalized] = canonical
    return aliases


_ALIAS_TO_CANONICAL: dict[str, str] = _build_alias_map()


def _build_related_pairs() -> dict[frozenset[str], frozenset[str]]:
    pairs: dict[frozenset[str], frozenset[str]] = {}
    for group in RELATED_SKILL_GROUPS:
        unknown = sorted(skill for skill in group if skill not in SKILL_CONCEPTS)
        if unknown:
            raise RuntimeError(
                f"Related skill group references unknown concepts: {unknown}."
            )
        for left in group:
            for right in group:
                if left != right:
                    pairs[frozenset((left, right))] = group
    return pairs


_RELATED_PAIRS: dict[frozenset[str], frozenset[str]] = _build_related_pairs()


@dataclass(frozen=True)
class SkillResolution:
    """One skill value resolved against the taxonomy."""

    original: str
    normalized: str
    canonical: str
    alias_applied: bool


def resolve_skill(value: object) -> SkillResolution:
    """Resolve a raw skill to its normalized and canonical form."""
    normalized = normalize_skill_text(value)
    canonical = _ALIAS_TO_CANONICAL.get(normalized, normalized)
    return SkillResolution(
        original="" if value is None else str(value),
        normalized=normalized,
        canonical=canonical,
        alias_applied=bool(normalized) and canonical != normalized,
    )


def canonical_skill(value: object) -> str:
    """Return the canonical skill name (or the normalized value if unknown)."""
    return resolve_skill(value).canonical


def related_group(left: str, right: str) -> frozenset[str] | None:
    """Return the related family for two canonical skills, if any."""
    return _RELATED_PAIRS.get(frozenset((left, right)))


def explain_relation(required: object, candidate: object) -> dict[str, Any]:
    """Explain how one required skill relates to one candidate skill.

    ``status`` is ``matched`` (equivalent), ``related`` (same family, not
    interchangeable) or ``missing``. The reason is written for a recruiter,
    not for a model, and never claims more than the taxonomy knows.
    """
    required_resolution = resolve_skill(required)
    candidate_resolution = resolve_skill(candidate)

    if not required_resolution.normalized or not candidate_resolution.normalized:
        status = "missing"
        reason = "Empty skill value."
    elif required_resolution.canonical == candidate_resolution.canonical:
        status = "matched"
        if required_resolution.normalized == candidate_resolution.normalized:
            reason = "Exact skill match."
        else:
            reason = (
                f"Synonym: {candidate_resolution.original!r} maps to "
                f"{required_resolution.canonical!r}."
            )
    else:
        group = related_group(
            required_resolution.canonical, candidate_resolution.canonical
        )
        if group is not None:
            status = "related"
            reason = (
                "Related skill family (not interchangeable): "
                + ", ".join(sorted(group))
                + "."
            )
        else:
            status = "missing"
            reason = "No equivalent or related skill mapping."

    return {
        "required": required_resolution.original,
        "candidate": candidate_resolution.original,
        "required_normalized": required_resolution.normalized,
        "candidate_normalized": candidate_resolution.normalized,
        "required_canonical": required_resolution.canonical,
        "candidate_canonical": candidate_resolution.canonical,
        "status": status,
        "reason": reason,
        "taxonomy_version": SKILL_TAXONOMY_VERSION,
    }
