"""PostgreSQL integration coverage for the three import workflows.

The shared ``postgres_client`` fixture is transaction-isolated and accepts only
approved local databases.  The existing independent-connection concurrency
fixture is intentionally not used here: it only permits ``recruitment_test_db``
and does not provide deterministic coordination for this import flow.  No
concurrency test is added until the fixture can safely target the approved
``apex_recruit_test`` database.
"""

from __future__ import annotations

from sqlalchemy import select

from ml_project.models import AuditLog, Candidate, JobCandidate
from tests.postgres.test_jobs_candidates import _seed_records, _token


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _csv(*rows: str) -> str:
    return "full_name,email,summary,experience_years,skills\n" + "\n".join(rows) + "\n"


def test_workspace_candidate_preview_and_execution_persist_audit(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])
    content = _csv("Imported Candidate,imported@example.test,Builds services,4,Python;SQL")

    preview = client.post(
        "/candidates/import/preview",
        data={"workspace_id": str(records["workspace_a"])},
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert preview.status_code == 200
    assert preview.json()["summary"]["valid_rows"] == 1

    execution = client.post(
        "/candidates/import/execute",
        data={"workspace_id": str(records["workspace_a"])},
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert execution.status_code == 200
    assert execution.json()["summary"]["created_candidates"] == 1

    with factory() as session:
        candidate = session.scalar(
            select(Candidate).where(Candidate.workspace_id == records["workspace_a"], Candidate.email == "imported@example.test")
        )
        audit = session.scalar(
            select(AuditLog)
            .where(
                AuditLog.workspace_id == records["workspace_a"],
                AuditLog.action == "import.candidates_completed",
            )
            .order_by(AuditLog.created_at.desc())
        )
        assert candidate is not None
        assert audit is not None
        assert audit.actor_id == records["user_id"]
        assert audit.details["created"] == 1
        assert audit.details["assigned"] == 0


def test_job_specific_preview_execution_and_repeated_import_are_idempotent(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])
    content = _csv("Job Candidate,job-candidate@example.test,Ready for review,5,Python")
    data = {"workspace_id": str(records["workspace_a"]), "job_id": str(records["job_a"])}

    preview = client.post(
        "/candidates/import/preview",
        data=data,
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert preview.status_code == 200
    assert preview.json()["summary"]["new_assignments"] == 1

    first = client.post(
        "/candidates/import/execute",
        data=data,
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    second = client.post(
        "/candidates/import/execute",
        data=data,
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert first.status_code == second.status_code == 200
    assert first.json()["summary"]["new_assignments"] == 1
    assert second.json()["summary"]["existing_candidates"] == 1
    assert second.json()["summary"]["already_assigned"] == 1

    with factory() as session:
        assert session.scalar(
            select(Candidate).where(Candidate.workspace_id == records["workspace_a"], Candidate.email == "job-candidate@example.test")
        ) is not None
        assert len(session.scalars(select(JobCandidate).where(JobCandidate.job_id == records["job_a"])).all()) == 1


def test_case_differentiated_emails_are_duplicate_rows_and_existing_profiles_are_reused(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])
    content = _csv(
        "First,CASE-DUP@example.test,First summary,2,Python",
        "Second,case-dup@example.test,Second summary,3,SQL",
    )

    preview = client.post(
        "/candidates/import/preview",
        data={"workspace_id": str(records["workspace_a"])},
        files={"file": ("candidates.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert preview.status_code == 200
    payload = preview.json()
    assert payload["summary"]["duplicate_rows"] == 1
    assert payload["rows"][1]["errors"] == ["Duplicate email in this CSV."]

    existing_content = _csv("Updated Name,PRIVATE-A@EXAMPLE.TEST,Ignored summary,9,Go")
    execution = client.post(
        "/candidates/import/execute",
        data={"workspace_id": str(records["workspace_a"])},
        files={"file": ("existing.csv", existing_content, "text/csv")},
        headers=_headers(token),
    )
    assert execution.status_code == 200
    assert execution.json()["summary"]["created_candidates"] == 0
    assert execution.json()["summary"]["existing_candidates"] == 1

    with factory() as session:
        candidate = session.get(Candidate, records["candidate_a"])
        assert candidate is not None
        assert candidate.full_name == "Candidate A"
        assert candidate.experience_years == 5


def test_cross_workspace_job_is_rejected_during_execution(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])

    response = client.post(
        "/candidates/import/execute",
        data={"workspace_id": str(records["workspace_a"]), "job_id": str(records["job_b"])},
        files={"file": ("candidates.csv", _csv("Wrong Job,wrong-job@example.test,Should not import"), "text/csv")},
        headers=_headers(token),
    )
    assert response.status_code == 404

    with factory() as session:
        assert session.scalar(select(Candidate).where(Candidate.email == "wrong-job@example.test")) is None


def test_failed_import_rolls_back_rows_created_earlier_in_the_transaction(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])
    oversized_name = "x" * 201
    content = _csv(
        "Should Roll Back,rollback-first@example.test,First valid row",
        f"{oversized_name},rollback-second@example.test,Second row violates candidate name length",
    )

    response = client.post(
        "/candidates/import/execute",
        data={"workspace_id": str(records["workspace_a"])},
        files={"file": ("rollback.csv", content, "text/csv")},
        headers=_headers(token),
    )
    assert response.status_code == 500

    with factory() as session:
        assert session.scalar(select(Candidate).where(Candidate.email == "rollback-first@example.test")) is None
