"""Regression tests: suitability readiness reports the dataset fingerprint.

Root cause these tests lock down: ``_readiness_for_model_type`` used to return
no ``dataset_fingerprint`` for suitability, so every submitted job stored an
empty fingerprint. The worker then computed the real fingerprint, saw the
dataset had not changed since the previous successful run, raised
``RetrainingNotEligible``, and burned retry attempts for a deterministic
condition.

The tests drive the real ``/training`` endpoints through the PostgreSQL test
database and a real filesystem registry (``ML_MODEL_REGISTRY_DIR``), so the
pre-submission check is compared against exactly what the worker evaluates.
"""

from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import func, select

from ml_project.capabilities import suitability
from ml_project.capabilities.retraining import (
    RETRAIN_COMMAND,
    SUITABILITY_FINGERPRINT_UNCHANGED,
    RetrainingNotEligible,
    retrain_suitability,
)
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    create_experimental_snapshot,
)
from ml_project.models import (
    Candidate,
    CandidateSkill,
    EvaluationLabel,
    Job,
    JobCandidate,
    JobRequirement,
    TrainingJob,
    TrainingOutbox,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.security import hash_password
from ml_project.training_harness import dataset_fingerprint

TEST_PASSWORD = "suitability-fingerprint-test-password"
DURABLE_ENV = "ML_DURABLE_TRAINING_ENABLED"
REGISTRY_ENV = "ML_MODEL_REGISTRY_DIR"


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def _add_user(factory, email):
    with factory.begin() as session:
        user = User(
            email=email,
            password_hash=hash_password(TEST_PASSWORD),
            full_name=f"{email.split('@')[0]} User",
            is_active=True,
        )
        session.add(user)
        session.flush()
        return user


def _seed_workspace(factory, user, slug, jobs=2):
    """Create ``jobs`` jobs with 6 reviewed pairs each (2 per relevance level).

    Two jobs = 12 pairs / 2 groups / 3 levels, which passes the suitability
    gate. One job = 6 pairs / 1 group, which fails it.
    """
    with factory.begin() as session:
        workspace = Workspace(name=slug, slug=slug)
        session.add(workspace)
        session.flush()
        session.add(
            WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="ADMIN")
        )
        for index in range(jobs):
            _add_job_with_pairs(session, workspace, user, index=index)
        session.commit()
        return workspace


def _add_job_with_pairs(session, workspace, reviewer, *, index, per_label=2):
    job = Job(
        workspace_id=workspace.id,
        legacy_job_id=f"J-{workspace.slug}-{index}",
        title=f"Job {index}",
        description="Build python platforms with data pipelines",
        status="OPEN",
        minimum_experience_years=index % 4,
    )
    session.add(job)
    session.flush()
    session.add(
        JobRequirement(job_id=job.id, requirement_type="REQUIRED_SKILL", description="python")
    )
    for label in (0, 1, 2):
        for variant in range(per_label):
            candidate = Candidate(
                workspace_id=workspace.id,
                legacy_candidate_id=f"C-{workspace.slug}-{index}-{label}-{variant}",
                full_name=f"Candidate {index}-{label}-{variant}",
                current_title=f"Engineer Level {label}",
                summary="Profile with python data pipelines",
                experience_years=label + variant + 2,
                location="Remote",
            )
            session.add(candidate)
            session.flush()
            session.add(
                CandidateSkill(
                    candidate_id=candidate.id, name="python", normalized_name="python"
                )
            )
            association = JobCandidate(
                workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id
            )
            session.add(association)
            session.flush()
            session.add(
                EvaluationLabel(
                    job_candidate_id=association.id,
                    reviewer_id=reviewer.id,
                    relevance_label=label,
                    review_status="REVIEWED",
                )
            )
    session.flush()
    return job


def _add_eligible_job(factory, workspace, reviewer, *, index):
    with factory.begin() as session:
        _add_job_with_pairs(session, workspace, reviewer, index=index)
        session.commit()


def _token(client, email):
    response = client.post(
        "/auth/login", json={"email": email, "password": TEST_PASSWORD}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _headers(token):
    return {"Authorization": f"Bearer {token}"}


def _detail(response):
    return response.json().get("detail", response.json())


def _auth(factory, client, email):
    user = _add_user(factory, email)
    return user, _token(client, user.email)


# ---------------------------------------------------------------------------
# Fingerprints and snapshots
# ---------------------------------------------------------------------------


def _current_fingerprint(factory, workspace_id) -> str:
    with factory() as session:
        dataset = build_training_dataset(session, workspace_id=workspace_id)
        return dataset_fingerprint(dataset, workspace_id=workspace_id)


def _write_snapshot(factory, registry_root, workspace_id, *, legacy=False):
    """Register a real, artifact-backed successful suitability snapshot."""
    with factory() as session:
        dataset = build_training_dataset(session, workspace_id=workspace_id)
        create_experimental_snapshot(
            ModelRegistry(registry_root),
            ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION),
            dataset,
            algorithm="random_forest",
            seed=42,
            experiment_id="regression_snapshot",
            # A legacy snapshot predates workspace scoping: no workspace id,
            # which makes its stored fingerprint the workspace-less variant.
            workspace_id=None if legacy else str(workspace_id),
            hyperparameters={"n_estimators": 10, "n_jobs": 1},
            macro_f1=0.5,
            balanced_accuracy=0.5,
        )
        session.rollback()


def _counts(factory, workspace_id):
    with factory() as session:
        jobs = session.scalar(
            select(func.count())
            .select_from(TrainingJob)
            .where(TrainingJob.workspace_id == workspace_id)
        )
        # The outbox has no workspace column; scope it through its job.
        outbox = session.scalar(
            select(func.count())
            .select_from(TrainingOutbox)
            .join(TrainingJob, TrainingJob.id == TrainingOutbox.aggregate_id)
            .where(TrainingJob.workspace_id == workspace_id)
        )
        return jobs, outbox


@pytest.fixture
def registry_root(tmp_path, monkeypatch):
    """Point every registry consumer (API readiness *and* worker) at a temp dir."""
    root = tmp_path / "registry"
    monkeypatch.setenv(REGISTRY_ENV, str(root))
    return root


def _readiness(client, token, workspace_id):
    response = client.get(
        "/training/readiness",
        params={"workspace_id": str(workspace_id)},
        headers=_headers(token),
    )
    assert response.status_code == 200, response.text
    return {
        item["model_type"]: item for item in response.json()["models"]
    }["suitability"]


def _submit(client, token, workspace_id, model_type="suitability"):
    return client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace_id), "model_type": model_type},
        headers=_headers(token),
    )


# ---------------------------------------------------------------------------
# 1. Unchanged fingerprint -> 409, no job, no outbox
# ---------------------------------------------------------------------------


def test_readiness_reports_fingerprint_even_without_snapshot(
    postgres_client, monkeypatch
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-report@example.test")
    workspace = _seed_workspace(factory, user, "fp-report-ws")

    readiness = _readiness(client, token, workspace.id)
    assert readiness["eligible"] is True
    assert readiness["can_train_now"] is True
    # The regression: readiness used to return null here.
    assert readiness["dataset_fingerprint"] == _current_fingerprint(factory, workspace.id)


def test_unchanged_fingerprint_is_rejected_without_side_effects(
    postgres_client, monkeypatch, registry_root
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-unchanged@example.test")
    workspace = _seed_workspace(factory, user, "fp-unchanged-ws")
    _write_snapshot(factory, registry_root, workspace.id)

    readiness = _readiness(client, token, workspace.id)
    assert readiness["eligible"] is False
    assert readiness["can_train_now"] is False
    assert SUITABILITY_FINGERPRINT_UNCHANGED in readiness["blockers"]
    assert readiness["dataset_fingerprint"] == _current_fingerprint(factory, workspace.id)

    response = _submit(client, token, workspace.id)
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert detail["can_train_now"] is False
    assert SUITABILITY_FINGERPRINT_UNCHANGED in detail["blockers"]
    # Actionable, not just a status code.
    assert "add or re-review" in detail["reason"]

    assert _counts(factory, workspace.id) == (0, 0)


# ---------------------------------------------------------------------------
# 2. Changed fingerprint -> submission succeeds and stores the fingerprint
# ---------------------------------------------------------------------------


def test_changed_fingerprint_is_accepted_and_fingerprint_is_stored(
    postgres_client, monkeypatch, registry_root
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-changed@example.test")
    workspace = _seed_workspace(factory, user, "fp-changed-ws")
    _write_snapshot(factory, registry_root, workspace.id)
    trained_fingerprint = _current_fingerprint(factory, workspace.id)

    # New reviewed data after the last successful run.
    _add_eligible_job(factory, workspace, user, index=7)
    changed_fingerprint = _current_fingerprint(factory, workspace.id)
    assert changed_fingerprint != trained_fingerprint

    response = _submit(client, token, workspace.id)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    with factory() as session:
        job = session.get(TrainingJob, uuid.UUID(job_id))
        assert job is not None
        # The regression: this used to be "".
        assert job.dataset_fingerprint == changed_fingerprint
    jobs, outbox = _counts(factory, workspace.id)
    assert (jobs, outbox) == (1, 1)


def test_unchanged_fingerprint_is_exactly_what_the_worker_rejects(
    postgres_client, monkeypatch, registry_root
):
    """The API gate predicts the worker's outcome instead of letting it retry."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-parity@example.test")
    workspace = _seed_workspace(factory, user, "fp-parity-ws")
    _write_snapshot(factory, registry_root, workspace.id)

    assert _submit(client, token, workspace.id).status_code == 409

    with factory() as session:
        with pytest.raises(RetrainingNotEligible) as error:
            retrain_suitability(
                session, workspace_id=workspace.id, registry_root=registry_root
            )
        session.rollback()
    assert error.value.blockers == [SUITABILITY_FINGERPRINT_UNCHANGED]


# ---------------------------------------------------------------------------
# 3. No previous successful snapshot -> eligible submission
# ---------------------------------------------------------------------------


def test_no_previous_snapshot_can_be_submitted(
    postgres_client, monkeypatch, registry_root
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-nosnapshot@example.test")
    workspace = _seed_workspace(factory, user, "fp-nosnapshot-ws")

    assert ModelRegistry(registry_root).list_models() == []
    response = _submit(client, token, workspace.id)
    assert response.status_code == 202, response.text
    assert _counts(factory, workspace.id) == (1, 1)


def test_duplicate_in_flight_submission_is_rejected(postgres_client, monkeypatch):
    """No snapshot yet, so the unchanged check cannot help: an active job must."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-duplicate@example.test")
    workspace = _seed_workspace(factory, user, "fp-duplicate-ws")

    first = _submit(client, token, workspace.id)
    assert first.status_code == 202, first.text

    second = _submit(client, token, workspace.id)
    assert second.status_code == 409, second.text
    assert "already" in _detail(second)["reason"]
    assert _counts(factory, workspace.id) == (1, 1)


# ---------------------------------------------------------------------------
# 4. Workspace isolation
# ---------------------------------------------------------------------------


def test_another_workspace_snapshot_does_not_block_submission(
    postgres_client, monkeypatch, registry_root
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user_a, token_a = _auth(factory, client, "fp-iso-a@example.test")
    user_b, token_b = _auth(factory, client, "fp-iso-b@example.test")
    workspace_a = _seed_workspace(factory, user_a, "fp-iso-a-ws")
    workspace_b = _seed_workspace(factory, user_b, "fp-iso-b-ws")

    # Workspace A trains on exactly the data Workspace B still has.
    _write_snapshot(factory, registry_root, workspace_a.id)

    assert _submit(client, token_a, workspace_a.id).status_code == 409
    response = _submit(client, token_b, workspace_b.id)
    assert response.status_code == 202, response.text
    assert _counts(factory, workspace_b.id) == (1, 1)


# ---------------------------------------------------------------------------
# 5. Legacy fingerprint compatibility
# ---------------------------------------------------------------------------


def test_legacy_snapshot_fingerprint_is_recognized(
    postgres_client, monkeypatch, registry_root
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-legacy@example.test")
    workspace = _seed_workspace(factory, user, "fp-legacy-ws")
    _write_snapshot(factory, registry_root, workspace.id, legacy=True)

    with factory() as session:
        dataset = build_training_dataset(session, workspace_id=workspace.id)
        legacy_fingerprint = dataset_fingerprint(dataset)
        scoped_fingerprint = dataset_fingerprint(dataset, workspace_id=workspace.id)
        session.rollback()
    # A genuine legacy snapshot stores the workspace-less fingerprint.
    assert legacy_fingerprint != scoped_fingerprint
    snapshot = ModelRegistry(registry_root).list_models()[0]
    assert snapshot["dataset_fingerprint"] == legacy_fingerprint
    # ...but no workspace id, so it is only visible to an unscoped lookup.
    assert (snapshot.get("extra") or {}).get("workspace_id") is None

    assert _submit(client, token, workspace.id).status_code == 202
    assert _counts(factory, workspace.id) == (1, 1)


def test_legacy_fingerprint_with_workspace_scope_is_still_compared(
    postgres_client, monkeypatch, registry_root
):
    """A workspace-scoped snapshot recorded with the legacy value also matches."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-legacy-scoped@example.test")
    workspace = _seed_workspace(factory, user, "fp-legacy-scoped-ws")
    _write_snapshot(factory, registry_root, workspace.id)

    registry = ModelRegistry(registry_root)
    metadata_path = registry.metadata_path(
        ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    )
    with factory() as session:
        dataset = build_training_dataset(session, workspace_id=workspace.id)
        legacy_fingerprint = dataset_fingerprint(dataset)
        session.rollback()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["dataset_fingerprint"] = legacy_fingerprint
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    assert _submit(client, token, workspace.id).status_code == 409
    assert _counts(factory, workspace.id) == (0, 0)


# ---------------------------------------------------------------------------
# 6. Other blockers keep their existing behaviour
# ---------------------------------------------------------------------------


def test_insufficient_data_blocker_is_unchanged(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-insufficient@example.test")
    workspace = _seed_workspace(factory, user, "fp-insufficient-ws", jobs=1)

    readiness = _readiness(client, token, workspace.id)
    assert readiness["can_train_now"] is False
    assert SUITABILITY_FINGERPRINT_UNCHANGED not in readiness["blockers"]
    assert any("eligible pairs" in blocker for blocker in readiness["blockers"])
    # The fingerprint is still reported for observability.
    assert readiness["dataset_fingerprint"]

    response = _submit(client, token, workspace.id)
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert SUITABILITY_FINGERPRINT_UNCHANGED not in detail["blockers"]
    assert any("eligible pairs" in blocker for blocker in detail["blockers"])
    assert _counts(factory, workspace.id) == (0, 0)


def test_disabled_durable_training_blocker_is_unchanged(
    postgres_client,
):
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-disabled@example.test")
    workspace = _seed_workspace(factory, user, "fp-disabled-ws")

    response = _submit(client, token, workspace.id)
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert detail["can_train_now"] is False
    assert detail["blockers"] == []
    assert _counts(factory, workspace.id) == (0, 0)


def test_ranking_submission_is_unaffected(postgres_client, monkeypatch):
    """Ranking readiness behaviour is unchanged by the suitability fix."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user, token = _auth(factory, client, "fp-ranking@example.test")
    workspace = _seed_workspace(factory, user, "fp-ranking-ws")

    response = _submit(client, token, workspace.id, model_type="ranking")
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert detail["model_type"] == "ranking"
    # Ranking keeps its own readiness blockers; the fingerprint blocker is
    # suitability-only.
    assert SUITABILITY_FINGERPRINT_UNCHANGED not in detail["blockers"]
    assert detail["reason"]
    assert _counts(factory, workspace.id) == (0, 0)


#: The manual operator command is unchanged by this fix.
def test_manual_retrain_command_is_unchanged():
    assert RETRAIN_COMMAND.startswith("python scripts/retrain_suitability.py")
