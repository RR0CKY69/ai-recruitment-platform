"""Verification of ML readiness thresholds and the dataset/training UI contract.

Covers the reported inconsistencies:

- the suitability training threshold confusion (``MIN_TRAINABLE_JOBS = 30`` is
  the time-to-hire requirement, *not* the suitability gate),
- the ranking readiness figures (15-job minimum, 0/5 folds, 6 job groups),
- the retraining readiness response versus the gate the training code actually
  enforces,
- the exact payload the frontend ``DatasetTrainingPanel`` renders.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities import ranking, suitability, time_to_hire
from ml_project.capabilities.catalog import _dataset_availability, build_catalog
from ml_project.capabilities.retraining import (
    MIN_RELEVANCE_LEVELS,
    MIN_TRAINING_JOB_GROUPS,
    MIN_TRAINING_PAIRS,
    RetrainingNotEligible,
    retrain_suitability,
    training_eligibility,
)
from ml_project.feature_extraction import build_training_dataset
from ml_project.models import Base
from tests.test_ml_training_status import (
    _add_eligible_job,
    _make_workspace,
    _seeded_workspace,
)

#: Suitability must never become harder than its documented execution floors;
#: these are pinned here so a future "fix" cannot silently move the gate.
DOCUMENTED_SUITABILITY_GATE = {"pairs": 10, "job_groups": 2, "relevance_levels": 2}

#: The ranking gate is a separate, frozen contract (3 graded jobs x 5 folds).
DOCUMENTED_RANKING_GATE = {
    "min_jobs_per_fold": 3,
    "min_graded_pairs_per_job": 3,
    "min_graded_levels_per_job": 2,
    "minimum_total_job_groups": 15,
}


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# Thresholds: definitions, owners, and separation
# ---------------------------------------------------------------------------


def test_min_trainable_jobs_constant_is_unchanged_and_time_to_hire_only():
    """The 30-job minimum still exists, unchanged, and gates time-to-hire."""
    assert time_to_hire.MIN_TRAINABLE_JOBS == 30

    source = Path(time_to_hire.__file__).read_text(encoding="utf-8")
    # The constant is used by the time-to-hire readiness check.
    readiness_source = source[source.index("def readiness") : source.index("def _utc")]
    assert "MIN_TRAINABLE_JOBS" in readiness_source

    # ...and nowhere in the suitability gate or the ranking gate.
    retraining_source = Path(
        "src/ml_project/capabilities/retraining.py"
    ).read_text(encoding="utf-8")
    ranking_source = Path("src/ml_project/capabilities/ranking.py").read_text(encoding="utf-8")
    assert "MIN_TRAINABLE_JOBS" not in retraining_source
    assert "MIN_TRAINABLE_JOBS" not in ranking_source


def test_suitability_gate_values_are_the_documented_floors():
    assert MIN_TRAINING_PAIRS == DOCUMENTED_SUITABILITY_GATE["pairs"]
    assert MIN_TRAINING_JOB_GROUPS == DOCUMENTED_SUITABILITY_GATE["job_groups"]
    assert MIN_RELEVANCE_LEVELS == DOCUMENTED_SUITABILITY_GATE["relevance_levels"]


def test_ranking_gate_values_are_the_documented_contract():
    assert ranking.MIN_JOBS_PER_FOLD == DOCUMENTED_RANKING_GATE["min_jobs_per_fold"]
    assert (
        ranking.MIN_GRADED_PAIRS_PER_JOB
        == DOCUMENTED_RANKING_GATE["min_graded_pairs_per_job"]
    )
    assert (
        ranking.MIN_GRADED_LEVELS_PER_JOB
        == DOCUMENTED_RANKING_GATE["min_graded_levels_per_job"]
    )
    assert ranking.MIN_TOTAL_JOB_GROUPS == DOCUMENTED_RANKING_GATE["minimum_total_job_groups"]
    # Derived, not separate: 3 jobs per fold x 5 folds.
    assert ranking.MIN_TOTAL_JOB_GROUPS == ranking.MIN_JOBS_PER_FOLD * 5


def test_three_gates_are_independent(db):
    """A dataset can pass suitability while the ranking gate is still closed."""
    _reviewer, workspace = _seeded_workspace(db, jobs=2)
    dataset = build_training_dataset(db, workspace_id=workspace.id)

    suitability_gate = training_eligibility(dataset)
    readiness = ranking.ranking_readiness(db, workspace_id=workspace.id)

    assert suitability_gate["eligible"] is True
    assert suitability_gate["minimums"] == DOCUMENTED_SUITABILITY_GATE
    assert readiness["feasible_now"] is False
    assert readiness["minimum_total_job_groups"] == 15
    assert readiness["jobs_needed"] == 13


# ---------------------------------------------------------------------------
# Suitability: the reported availability is whether *training can start*
# ---------------------------------------------------------------------------


def test_training_availability_reports_missing_durable_execution_below_30_jobs(db, tmp_path):
    """Data can satisfy suitability while durable training remains unavailable."""
    _reviewer, workspace = _seeded_workspace(db, jobs=9)
    dataset = build_training_dataset(db, workspace_id=workspace.id)
    eligibility = training_eligibility(dataset)
    info = _dataset_availability(db, workspace.id, tmp_path / "registry")

    assert eligibility["job_groups"] == 9
    assert eligibility["job_groups"] < time_to_hire.MIN_TRAINABLE_JOBS
    assert eligibility["eligible"] is True
    assert eligibility["blockers"] == []
    assert info["retraining"]["available"] is False
    assert info["retraining"]["training_supported"] is False
    assert any("background worker" in blocker for blocker in info["retraining"]["blockers"])
    assert info["retraining"]["is_automatic"] is False

    # The legacy synchronous operation still uses the model-specific data gate.
    result = retrain_suitability(
        db, workspace_id=workspace.id, registry_root=tmp_path / "registry"
    )
    assert result["eligibility"]["job_groups"] == 9
    assert result["eligibility"]["eligible"] is True


def test_training_availability_reports_both_data_and_infrastructure_blockers(db, tmp_path):
    reviewer, workspace = _make_workspace(db, "one-job")
    _add_eligible_job(db, workspace, reviewer, index=0)
    db.commit()

    dataset = build_training_dataset(db, workspace_id=workspace.id)
    eligibility = training_eligibility(dataset)
    info = _dataset_availability(db, workspace.id, tmp_path / "registry")

    assert eligibility["eligible"] is False
    assert info["retraining"]["available"] is False
    assert all(blocker in info["retraining"]["blockers"] for blocker in eligibility["blockers"])
    assert any("background worker" in blocker for blocker in info["retraining"]["blockers"])
    with pytest.raises(RetrainingNotEligible):
        retrain_suitability(
            db, workspace_id=workspace.id, registry_root=tmp_path / "registry"
        )


def test_catalog_suitability_status_does_not_claim_a_30_job_requirement(db, tmp_path):
    """No suitability payload may present the time-to-hire minimum as its gate."""
    _reviewer, workspace = _seeded_workspace(db, jobs=9)
    catalog = build_catalog(db, workspace.id, registry_root=tmp_path / "registry")
    suit = next(c for c in catalog["capabilities"] if c["key"] == "suitability")
    dataset = catalog["dataset"]

    assert dataset["retraining"]["available"] is False
    assert dataset["retraining"]["training_supported"] is False
    assert any("background worker" in blocker for blocker in dataset["retraining"]["blockers"])
    assert dataset["eligibility"]["minimums"] == DOCUMENTED_SUITABILITY_GATE
    haystack = " ".join(
        [suit["method"], suit["integration"], *suit["limitations"]]
        + [dataset["eligibility"]["minimums"].__str__()]
        + dataset["eligibility"]["blockers"]
    )
    assert "30 job" not in haystack
    assert time_to_hire.MIN_TRAINABLE_JOBS == 30


# ---------------------------------------------------------------------------
# Ranking readiness: the reported numbers match the implementation
# ---------------------------------------------------------------------------


def test_ranking_reports_15_job_minimum_and_group_deficit(db):
    _reviewer, workspace = _seeded_workspace(db, jobs=9)
    readiness = ranking.ranking_readiness(db, workspace_id=workspace.id)

    assert readiness["state"] == "not_trained"
    assert readiness["feasible_now"] is False
    assert readiness["minimum_total_job_groups"] == 15
    assert readiness["dataset"]["jobs"] == 9
    assert readiness["jobs_needed"] == 6
    assert readiness["folds_required"] == 5
    assert readiness["folds_passing"] == 0
    assert len(readiness["folds"]) == 5
    assert all(fold["meets_gate"] is False for fold in readiness["folds"])
    # 9 jobs / 5 folds -> 1-2 validation jobs per fold, below the 3-job floor.
    assert all(fold["validation_jobs"] < ranking.MIN_JOBS_PER_FOLD for fold in readiness["folds"])
    assert "6 additional job group(s) are needed for the 15-job minimum" in readiness["reason"]


def test_ranking_reports_per_job_label_coverage_gaps(db):
    reviewer, workspace = _make_workspace(db, "sparse-labels")
    ready_job = _add_eligible_job(db, workspace, reviewer, index=0)  # 6 pairs, 3 levels
    job = _add_eligible_job(db, workspace, reviewer, index=1, per_label=1)
    # per_label=1 gives one pair per relevance level: 3 pairs, which meets the
    # 3-pair floor, so remove the level-0 pair to drop the job to 2 pairs.
    from ml_project.models import EvaluationLabel, JobCandidate

    pair = (
        db.query(JobCandidate)
        .join(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
        .filter(JobCandidate.job_id == job.id, EvaluationLabel.relevance_label == 0)
        .one()
    )
    for label in list(pair.evaluation_labels):
        db.delete(label)
    db.flush()
    db.delete(pair)
    db.commit()

    readiness = ranking.ranking_readiness(db, workspace_id=workspace.id)
    sparse = readiness["jobs"][str(job.id)]
    assert sparse["ready"] is False
    assert "needs 1 more fully labeled pair(s)" in sparse["gaps"]
    assert readiness["jobs"][str(ready_job.id)]["ready"] is True


def test_ranking_figures_come_from_the_live_dataset_not_a_constant(db):
    """`jobs_needed` moves when the dataset grows; nothing is hardcoded."""
    reviewer, workspace = _seeded_workspace(db, jobs=9)
    before = ranking.ranking_readiness(db, workspace_id=workspace.id)
    _add_eligible_job(db, workspace, reviewer, index=100)
    db.commit()
    after = ranking.ranking_readiness(db, workspace_id=workspace.id)

    assert after["dataset"]["jobs"] == before["dataset"]["jobs"] + 1
    assert after["jobs_needed"] == before["jobs_needed"] - 1
    assert after["dataset"]["fingerprint"] != before["dataset"]["fingerprint"]


# ---------------------------------------------------------------------------
# Frontend/backend response consistency (the panel's exact contract)
# ---------------------------------------------------------------------------


PANEL_KEYS = {
    "comparison": {
        "available_jobs",
        "eligible_training_jobs",
        "last_training_jobs",
        "available_pairs",
        "eligible_training_pairs",
        "last_training_pairs",
        "note",
    },
    "current": {
        "stored_jobs",
        "stored_pairs",
        "active_pairs",
        "removed_pairs",
        "reviewed_active_pairs",
        "eligible_jobs",
        "eligible_pairs",
        "ineligible_active_pairs",
        "dataset_fingerprint",
    },
    "eligibility": {"eligible", "pairs", "job_groups", "relevance_levels", "minimums", "blockers"},
    "retraining": {"available", "is_automatic", "command", "note", "blockers"},
}


def test_dataset_payload_matches_the_frontend_panel_contract(db, tmp_path):
    _reviewer, workspace = _seeded_workspace(db, jobs=9)
    info = _dataset_availability(db, workspace.id, tmp_path / "registry")

    for section, keys in PANEL_KEYS.items():
        assert keys <= set(info[section]), f"{section} missing {keys - set(info[section])}"
    # Top-level fields the panel and its badge rely on.
    assert {
        "has_successful_training",
        "pairs_pending_next_training",
        "dataset_changed_since_last_training",
        "last_successful_training",
    } <= set(info)

    # With no successful run registered the comparison must be honest.
    assert info["has_successful_training"] is False
    assert info["last_successful_training"] is None
    assert info["comparison"]["last_training_pairs"] is None
    assert info["comparison"]["last_training_jobs"] is None
    assert info["comparison"]["eligible_training_jobs"] == 9
    assert info["comparison"]["available_jobs"] == 9


def test_api_schema_exposes_dataset_section():
    from ml_project.api.schemas import CapabilityCatalogResponse

    assert "dataset" in CapabilityCatalogResponse.model_fields
    # It is required-with-a-default so an older backend cannot silently drop it.
    field = CapabilityCatalogResponse.model_fields["dataset"]
    assert field.default is not None


def test_catalog_endpoint_payload_contains_dataset_for_a_member(db, tmp_path):
    """build_catalog (what /matching/capabilities returns) carries the dataset."""
    import ml_project.model_registry as registry_module

    _reviewer, workspace = _seeded_workspace(db, jobs=9)
    original = registry_module.REGISTRY_DIR
    registry_module.REGISTRY_DIR = tmp_path / "registry"
    try:
        payload = build_catalog(db, workspace.id)
    finally:
        registry_module.REGISTRY_DIR = original

    assert "dataset" in payload
    assert payload["dataset"]["comparison"]["eligible_training_jobs"] == 9
    assert payload["registry"]["dataset"]["eligible_jobs"] == 9
    assert payload["capabilities"][0]["key"] == suitability.CAPABILITY_KEY
