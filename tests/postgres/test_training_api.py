"""PostgreSQL integration tests for the durable training-job API.

Exercises the /training endpoints against the dedicated PostgreSQL test
database via the postgres_client fixture. Workspace isolation and auth are
enforced on the backend.
"""

from __future__ import annotations

from sqlalchemy import func, select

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
from ml_project.training.outbox import LocalOutboxPublisher

TEST_PASSWORD = "workspace-training-test-password"
DURABLE_ENV = "ML_DURABLE_TRAINING_ENABLED"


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
    """Create `jobs` jobs with 6 reviewed pairs each.

    With 2 jobs that is 12 pairs / 2 groups / 3 levels: eligible for
    suitability. With 1 job it is 6 pairs / 1 group: ineligible.
    """
    with factory.begin() as session:
        workspace = Workspace(name=slug, slug=slug)
        session.add(workspace)
        session.flush()
        session.add(
            WorkspaceMember(
                workspace_id=workspace.id,
                user_id=user.id,
                role="ADMIN",
            )
        )
        for index in range(jobs):
            job = Job(
                workspace_id=workspace.id,
                legacy_job_id=f"J-{slug}-{index}",
                title=f"Job {index}",
                description="Build python platforms with data pipelines",
                status="OPEN",
                minimum_experience_years=index % 4,
            )
            session.add(job)
            session.flush()
            session.add(
                JobRequirement(
                    job_id=job.id,
                    requirement_type="REQUIRED_SKILL",
                    description="python",
                )
            )
            for label in (0, 1, 2):
                for variant in range(2):
                    candidate = Candidate(
                        workspace_id=workspace.id,
                        legacy_candidate_id=f"C-{slug}-{index}-{label}-{variant}",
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
                            candidate_id=candidate.id,
                            name="python",
                            normalized_name="python",
                        )
                    )
                    association = JobCandidate(
                        workspace_id=workspace.id,
                        job_id=job.id,
                        candidate_id=candidate.id,
                    )
                    session.add(association)
                    session.flush()
                    session.add(
                        EvaluationLabel(
                            job_candidate_id=association.id,
                            reviewer_id=user.id,
                            relevance_label=label,
                            review_status="REVIEWED",
                        )
                    )
        session.commit()
        return workspace


def _token(client, email):
    response = client.post(
        "/auth/login",
        json={"email": email, "password": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _detail(response):
    return response.json().get("detail", response.json())


def test_submit_individual_training_returns_job_id_immediately(
    postgres_client, monkeypatch
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "trainer@example.test")
    workspace = _seed_workspace(factory, user, "trainer-ws")
    token = _token(client, user.email)

    response = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "suitability"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert "job_id" in body
    assert body["status"] == "queued"

    # The job is durably stored and readable back.
    get_response = client.get(
        f"/training/jobs/{body['job_id']}",
        params={"workspace_id": str(workspace.id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert get_response.status_code == 200, get_response.text
    assert get_response.json()["id"] == body["job_id"]
    assert get_response.json()["model_type"] == "suitability"


def test_train_all_eligible_models(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "trainall@example.test")
    workspace = _seed_workspace(factory, user, "trainall-ws")
    token = _token(client, user.email)

    response = client.post(
        "/training/jobs/train-all",
        json={"workspace_id": str(workspace.id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body, list)
    assert len(body) >= 1
    assert all(item["status"] == "queued" for item in body)
    assert all(item["job_id"] for item in body)


def test_readiness_reports_durable_training_available(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "ready@example.test")
    workspace = _seed_workspace(factory, user, "ready-ws")
    token = _token(client, user.email)

    response = client.get(
        "/training/readiness",
        params={"workspace_id": str(workspace.id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["durable_training_available"] is True
    by_type = {item["model_type"]: item for item in body["models"]}
    assert by_type["suitability"]["can_train_now"] is True
    assert by_type["suitability"]["eligible"] is True


def test_submit_rejected_when_not_eligible(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "notenough@example.test")
    # One job = 6 pairs / 1 group: below the suitability gate (10 pairs / 2 groups).
    workspace = _seed_workspace(factory, user, "notenough-ws", jobs=1)
    token = _token(client, user.email)

    response = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "suitability"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert detail["can_train_now"] is False
    assert len(detail["blockers"]) > 0


def test_submit_rejected_when_durable_training_not_enabled(postgres_client):
    client, factory = postgres_client
    user = _add_user(factory, "disabled@example.test")
    workspace = _seed_workspace(factory, user, "disabled-ws")
    token = _token(client, user.email)

    response = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "suitability"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 409, response.text
    detail = _detail(response)
    assert detail["can_train_now"] is False


def test_workspace_isolation_on_training_endpoints(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user_a = _add_user(factory, "iso-a@example.test")
    user_b = _add_user(factory, "iso-b@example.test")
    workspace_a = _seed_workspace(factory, user_a, "iso-a-ws")
    workspace_b = _seed_workspace(factory, user_b, "iso-b-ws")
    token_a = _token(client, user_a.email)
    token_b = _token(client, user_b.email)

    # User A submits a job.
    response = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace_a.id), "model_type": "suitability"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    # User B cannot see user A's job in user B's workspace scope.
    get_response = client.get(
        f"/training/jobs/{job_id}",
        params={"workspace_id": str(workspace_b.id)},
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert get_response.status_code == 404, get_response.text


def test_training_history_list(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "history@example.test")
    workspace = _seed_workspace(factory, user, "history-ws")
    token = _token(client, user.email)

    client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "suitability"},
        headers={"Authorization": f"Bearer {token}"},
    )
    client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "ranking"},
        headers={"Authorization": f"Bearer {token}"},
    )

    response = client.get(
        "/training/jobs",
        params={"workspace_id": str(workspace.id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["jobs"]) >= 1
    assert all(job["workspace_id"] == str(workspace.id) for job in body["jobs"])


def test_clear_training_history_archives_only_failed_and_queued_attempts(postgres_client):
    client, factory = postgres_client
    user = _add_user(factory, "archive-training@example.test")
    workspace = _seed_workspace(factory, user, "archive-training-ws")
    token = _token(client, user.email)
    created = {}

    with factory.begin() as session:
        for state in ("queued", "failed", "running", "succeeded"):
            job = TrainingJob(
                workspace_id=workspace.id,
                requested_by_id=user.id,
                model_type="suitability",
                dataset_fingerprint=f"fingerprint-{state}",
                training_config={"model_type": "suitability"},
                status=state,
                metrics={"macro_f1": 0.8} if state == "succeeded" else {},
                artifact_reference="successful-artifact" if state == "succeeded" else None,
                retry_count=1 if state == "failed" else 0,
            )
            session.add(job)
            session.flush()
            created[state] = job.id
            session.add(
                TrainingOutbox(
                    aggregate_type="training_job",
                    aggregate_id=job.id,
                    event_type="job_submitted",
                    topic="training-jobs",
                    payload={"job_id": str(job.id)},
                    idempotency_key=f"archive-test:{job.id}",
                    status="pending",
                )
            )

    with factory() as session:
        before_candidates = session.scalar(
            select(func.count())
            .select_from(Candidate)
            .where(Candidate.workspace_id == workspace.id)
        )
        before_labels = session.scalar(
            select(func.count())
            .select_from(EvaluationLabel)
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(JobCandidate.workspace_id == workspace.id)
        )

    response = client.post(
        "/training/jobs/clear-history",
        json={"workspace_id": str(workspace.id), "confirmed": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "archived_queued_jobs": 1,
        "archived_failed_jobs": 1,
        "cancelled_outbox_events": 2,
    }

    history = client.get(
        "/training/jobs",
        params={"workspace_id": str(workspace.id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert {job["id"] for job in history.json()["jobs"]} == {
        str(created["running"]),
        str(created["succeeded"]),
    }
    archived = client.get(
        "/training/jobs",
        params={"workspace_id": str(workspace.id), "include_archived": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    archived_by_id = {job["id"]: job for job in archived.json()["jobs"]}
    assert archived_by_id[str(created["queued"])]["status"] == "cancelled"
    assert archived_by_id[str(created["queued"])]["archived_from_status"] == "queued"
    assert archived_by_id[str(created["failed"])]["status"] == "failed"
    assert archived_by_id[str(created["failed"])]["archived_from_status"] == "failed"
    assert archived_by_id[str(created["running"])]["archived_at"] is None
    assert archived_by_id[str(created["succeeded"])]["artifact_reference"] == "successful-artifact"

    with factory() as session:
        outbox_statuses = {
            str(entry.aggregate_id): entry.status
            for entry in session.scalars(
                select(TrainingOutbox).where(
                    TrainingOutbox.aggregate_id.in_(list(created.values()))
                )
            )
        }
    assert outbox_statuses[str(created["queued"])] == "cancelled"
    assert outbox_statuses[str(created["failed"])] == "cancelled"
    assert outbox_statuses[str(created["running"])] == "pending"
    assert outbox_statuses[str(created["succeeded"])] == "pending"
    with factory() as session:
        assert session.scalar(
            select(func.count())
            .select_from(Candidate)
            .where(Candidate.workspace_id == workspace.id)
        ) == before_candidates
        assert session.scalar(
            select(func.count())
            .select_from(EvaluationLabel)
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(JobCandidate.workspace_id == workspace.id)
        ) == before_labels

    repeated = client.post(
        "/training/jobs/clear-history",
        json={"workspace_id": str(workspace.id), "confirmed": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert repeated.status_code == 200, repeated.text
    assert repeated.json() == {
        "archived_queued_jobs": 0,
        "archived_failed_jobs": 0,
        "cancelled_outbox_events": 0,
    }


def test_readiness_recovers_after_archive_and_allows_a_fresh_local_submission(
    postgres_client, monkeypatch
):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "readiness-archive@example.test")
    workspace = _seed_workspace(factory, user, "readiness-archive-ws")
    token = _token(client, user.email)
    headers = {"Authorization": f"Bearer {token}"}

    before = client.get(
        "/training/readiness",
        params={"workspace_id": str(workspace.id)},
        headers=headers,
    )
    assert before.status_code == 200, before.text
    suitability = next(
        item for item in before.json()["models"] if item["model_type"] == "suitability"
    )
    assert suitability["can_train_now"] is True
    fingerprint = suitability["dataset_fingerprint"]

    with factory.begin() as session:
        queued = TrainingJob(
            workspace_id=workspace.id,
            requested_by_id=user.id,
            model_type="suitability",
            dataset_fingerprint=fingerprint,
            training_config={"model_type": "suitability"},
            status="queued",
        )
        session.add(queued)
        session.flush()
        queued_id = queued.id
        session.add(
            TrainingOutbox(
                aggregate_type="training_job",
                aggregate_id=queued.id,
                event_type="job_submitted",
                topic="training-jobs",
                payload={"job_id": str(queued.id), "workspace_id": str(workspace.id)},
                idempotency_key=f"readiness-archive:{queued.id}",
                status="pending",
            )
        )

    blocked = client.get(
        "/training/readiness",
        params={"workspace_id": str(workspace.id)},
        headers=headers,
    )
    blocked_suitability = next(
        item for item in blocked.json()["models"] if item["model_type"] == "suitability"
    )
    assert blocked_suitability["can_train_now"] is False
    assert str(queued_id) in blocked_suitability["reason"]

    cleared = client.post(
        "/training/jobs/clear-history",
        json={"workspace_id": str(workspace.id), "confirmed": True},
        headers=headers,
    )
    assert cleared.status_code == 200, cleared.text
    after = client.get(
        "/training/readiness",
        params={"workspace_id": str(workspace.id)},
        headers=headers,
    )
    after_suitability = next(
        item for item in after.json()["models"] if item["model_type"] == "suitability"
    )
    assert after_suitability["can_train_now"] is True
    assert after_suitability["dataset_fingerprint"] == fingerprint

    from ml_project.api.routers import training as training_router

    monkeypatch.setattr(
        training_router.outbox,
        "get_outbox_publisher",
        lambda: LocalOutboxPublisher(),
    )
    submitted = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "suitability"},
        headers=headers,
    )
    assert submitted.status_code == 202, submitted.text
    assert submitted.json()["job_id"] != str(queued_id)


def test_unknown_model_type_rejected(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    user = _add_user(factory, "badexample@example.test")
    workspace = _seed_workspace(factory, user, "bad-ws")
    token = _token(client, user.email)

    response = client.post(
        "/training/jobs",
        json={"workspace_id": str(workspace.id), "model_type": "not-a-model"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 422, response.text
