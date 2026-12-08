"""SQLAlchemy ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)


def uuid4():
    return uuid.uuid4()


class User(TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (
        Index(
            "uq_users_email_ci",
            text("lower(email)"),
            unique=True,
            postgresql_where=text("email IS NOT NULL"),
            sqlite_where=text("email IS NOT NULL"),
        ),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    memberships: Mapped[list[WorkspaceMember]] = relationship(back_populates="user")
    refresh_sessions: Mapped[list[RefreshSession]] = relationship(back_populates="user")


class Workspace(TimestampMixin, Base):
    __tablename__ = "workspaces"
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    members: Mapped[list[WorkspaceMember]] = relationship(back_populates="workspace")
    jobs: Mapped[list[Job]] = relationship(back_populates="workspace")
    candidates: Mapped[list[Candidate]] = relationship(back_populates="workspace")
    job_candidates: Mapped[list[JobCandidate]] = relationship(back_populates="workspace")


class WorkspaceMember(TimestampMixin, Base):
    __tablename__ = "workspace_members"
    __table_args__ = (
        CheckConstraint("role IN ('ADMIN', 'RECRUITER')", name="ck_workspace_members_role_valid"),
        UniqueConstraint("workspace_id", "user_id", name="uq_workspace_members_workspace_user"),
        Index("ix_workspace_members_workspace_id", "workspace_id"),
        Index("ix_workspace_members_user_id", "user_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    workspace: Mapped[Workspace] = relationship(back_populates="members")
    user: Mapped[User] = relationship(back_populates="memberships")


class Job(TimestampMixin, Base):
    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('DRAFT', 'OPEN', 'ON_HOLD', 'CLOSED')",
            name="ck_jobs_status_valid",
        ),
        UniqueConstraint("workspace_id", "id", name="uq_jobs_workspace_id_id"),
        UniqueConstraint("workspace_id", "legacy_job_id", name="uq_jobs_workspace_legacy_job_id"),
        Index("ix_jobs_workspace_id", "workspace_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    legacy_job_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    title: Mapped[str] = mapped_column(String(250), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    employment_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    location: Mapped[str | None] = mapped_column(String(250), nullable=True)
    minimum_experience_years: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="OPEN")
    workspace: Mapped[Workspace] = relationship(back_populates="jobs")
    requirements: Mapped[list[JobRequirement]] = relationship(back_populates="job")
    job_candidates: Mapped[list[JobCandidate]] = relationship(
        back_populates="job",
        foreign_keys="JobCandidate.job_id",
    )


class JobRequirement(TimestampMixin, Base):
    __tablename__ = "job_requirements"
    __table_args__ = (
        Index("ix_job_requirements_job_id", "job_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    requirement_type: Mapped[str] = mapped_column(String(30), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    normalized_value: Mapped[str | None] = mapped_column(String(300), nullable=True)
    job: Mapped[Job] = relationship(back_populates="requirements")


class Candidate(TimestampMixin, Base):
    __tablename__ = "candidates"
    __table_args__ = (
        UniqueConstraint("workspace_id", "email", name="uq_candidates_workspace_email"),
        UniqueConstraint("workspace_id", "id", name="uq_candidates_workspace_id_id"),
        UniqueConstraint("workspace_id", "legacy_candidate_id", name="uq_candidates_workspace_legacy_candidate_id"),
        Index(
            "uq_candidates_workspace_email_ci",
            "workspace_id",
            text("lower(email)"),
            unique=True,
            postgresql_where=text("email IS NOT NULL"),
            sqlite_where=text("email IS NOT NULL"),
        ),
        Index("ix_candidates_workspace_id", "workspace_id"),
        Index("ix_candidates_workspace_name", "workspace_id", "full_name"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    legacy_candidate_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    current_title: Mapped[str | None] = mapped_column(String(250), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    experience_years: Mapped[int | None] = mapped_column(Integer, nullable=True)
    location: Mapped[str | None] = mapped_column(String(250), nullable=True)
    workspace: Mapped[Workspace] = relationship(back_populates="candidates")
    skills: Mapped[list[CandidateSkill]] = relationship(back_populates="candidate")
    sources: Mapped[list[CandidateSource]] = relationship(back_populates="candidate")
    job_candidates: Mapped[list[JobCandidate]] = relationship(
        back_populates="candidate",
        foreign_keys="JobCandidate.candidate_id",
    )


class CandidateSkill(TimestampMixin, Base):
    __tablename__ = "candidate_skills"
    __table_args__ = (
        UniqueConstraint("candidate_id", "normalized_name", name="uq_candidate_skills_candidate_name"),
        Index("ix_candidate_skills_candidate_id", "candidate_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(200), nullable=False)
    years_experience: Mapped[int | None] = mapped_column(Integer, nullable=True)
    candidate: Mapped[Candidate] = relationship(back_populates="skills")


class CandidateSource(TimestampMixin, Base):
    __tablename__ = "candidate_sources"
    __table_args__ = (
        UniqueConstraint("candidate_id", "provider", "source_record_id", name="uq_candidate_sources_record"),
        Index("ix_candidate_sources_candidate_id", "candidate_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    provider: Mapped[str] = mapped_column(String(150), nullable=False)
    source_record_id: Mapped[str | None] = mapped_column(String(300), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    authorized_basis: Mapped[str | None] = mapped_column(String(300), nullable=True)
    source_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    candidate: Mapped[Candidate] = relationship(back_populates="sources")


class SearchQuery(TimestampMixin, Base):
    __tablename__ = "search_queries"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_search_queries_workspace_job",
            ondelete="CASCADE",
        ),
        Index("ix_search_queries_job_id", "job_id"),
        Index("ix_search_queries_workspace_id", "workspace_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    name: Mapped[str | None] = mapped_column(String(200), nullable=False)
    query_text: Mapped[str | None] = mapped_column(Text, nullable=False)
    query_type: Mapped[str] = mapped_column(String(40), nullable=False, default="BOOLEAN")


class SourcingTask(TimestampMixin, Base):
    __tablename__ = "sourcing_tasks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_sourcing_tasks_workspace_job",
            ondelete="CASCADE",
        ),
        Index("ix_sourcing_tasks_job_id", "job_id"),
        Index("ix_sourcing_tasks_workspace_id", "workspace_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True)
    requested_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    source_provider: Mapped[str] = mapped_column(String(150), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="QUEUED")
    progress_percent: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_summary: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class JobCandidate(TimestampMixin, Base):
    __tablename__ = "job_candidates"
    __table_args__ = (
        CheckConstraint(
            "stage IN ('SOURCED', 'REVIEWING', 'SHORTLISTED', 'REJECTED', 'HIRED')",
            name="ck_job_candidates_stage_valid",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "candidate_id"],
            ["candidates.workspace_id", "candidates.id"],
            name="fk_job_candidates_workspace_candidate",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_job_candidates_workspace_job",
            ondelete="CASCADE",
        ),
        UniqueConstraint("job_id", "candidate_id", name="uq_job_candidates_job_candidate"),
        Index("ix_job_candidates_workspace_id", "workspace_id"),
        Index("ix_job_candidates_job_id", "job_id"),
        Index("ix_job_candidates_candidate_id", "candidate_id"),
        Index(
            "ix_job_candidates_workspace_job_active",
            "workspace_id",
            "job_id",
            "removed_at",
        ),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    job_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    candidate_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    stage: Mapped[str] = mapped_column(String(20), nullable=False, default="SOURCED")
    removed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    removed_by_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    workspace: Mapped[Workspace] = relationship(back_populates="job_candidates", foreign_keys=[workspace_id])
    job: Mapped[Job] = relationship(
        back_populates="job_candidates",
        foreign_keys=[job_id],
    )
    candidate: Mapped[Candidate] = relationship(
        back_populates="job_candidates",
        foreign_keys=[candidate_id],
    )
    match_results: Mapped[list[MatchResult]] = relationship(back_populates="job_candidate")
    shortlist_entries: Mapped[list[Shortlist]] = relationship(back_populates="job_candidate")
    evaluation_labels: Mapped[list[EvaluationLabel]] = relationship(back_populates="job_candidate")


class JobLifecycleEvent(Base):
    __tablename__ = "job_lifecycle_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('OPENED', 'ON_HOLD', 'CLOSED', 'REOPENED', 'FILLED')",
            name="ck_job_lifecycle_events_type_valid",
        ),
        CheckConstraint(
            "source IN ('live', 'import')",
            name="ck_job_lifecycle_events_source_valid",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_job_lifecycle_events_workspace_job",
            ondelete="CASCADE",
        ),
        Index("ix_job_lifecycle_events_workspace_occurred", "workspace_id", "occurred_at"),
        Index("ix_job_lifecycle_events_job_occurred", "job_id", "occurred_at"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    job_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    event_type: Mapped[str] = mapped_column(String(20), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    actor_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="live")
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class JobCandidateStageEvent(Base):
    __tablename__ = "job_candidate_stage_events"
    __table_args__ = (
        CheckConstraint(
            "from_stage IS NULL OR from_stage IN "
            "('SOURCED', 'REVIEWING', 'SHORTLISTED', 'REJECTED', 'HIRED')",
            name="ck_job_candidate_stage_events_from_valid",
        ),
        CheckConstraint(
            "to_stage IN ('SOURCED', 'REVIEWING', 'SHORTLISTED', 'REJECTED', 'HIRED')",
            name="ck_job_candidate_stage_events_to_valid",
        ),
        CheckConstraint(
            "source IN ('live', 'import')",
            name="ck_job_candidate_stage_events_source_valid",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_job_candidate_stage_events_workspace_job",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "candidate_id"],
            ["candidates.workspace_id", "candidates.id"],
            name="fk_job_candidate_stage_events_workspace_candidate",
            ondelete="CASCADE",
        ),
        Index("ix_job_candidate_stage_events_workspace_occurred", "workspace_id", "occurred_at"),
        Index("ix_job_candidate_stage_events_job_candidate_occurred", "job_id", "candidate_id", "occurred_at"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    job_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    candidate_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    from_stage: Mapped[str | None] = mapped_column(String(20), nullable=True)
    to_stage: Mapped[str] = mapped_column(String(20), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    actor_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="live")
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class MatchResult(TimestampMixin, Base):
    __tablename__ = "match_results"
    __table_args__ = (UniqueConstraint("job_candidate_id", "model_name", "model_version", name="uq_match_results_model_version"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_candidates.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    tfidf_similarity: Mapped[float | None] = mapped_column(nullable=True)
    skill_coverage: Mapped[float | None] = mapped_column(nullable=True)
    experience_compatibility: Mapped[str | None] = mapped_column(String(40), nullable=True)
    location_compatibility: Mapped[str | None] = mapped_column(String(40), nullable=True)
    semantic_similarity: Mapped[float | None] = mapped_column(nullable=True)
    hybrid_score: Mapped[float | None] = mapped_column(nullable=True)
    explanation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    job_candidate: Mapped[JobCandidate] = relationship(back_populates="match_results")


class Shortlist(TimestampMixin, Base):
    __tablename__ = "shortlists"
    __table_args__ = (
        CheckConstraint("status IN ('ACTIVE', 'REMOVED', 'HIRED')", name="ck_shortlists_status_valid"),
        UniqueConstraint("job_candidate_id", name="uq_shortlists_job_candidate"),
        Index("ix_shortlists_job_candidate_id", "job_candidate_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_candidates.id", ondelete="CASCADE"), nullable=False)
    added_by_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="ACTIVE")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    job_candidate: Mapped[JobCandidate] = relationship(back_populates="shortlist_entries")


class EvaluationLabel(TimestampMixin, Base):
    __tablename__ = "evaluation_labels"
    __table_args__ = (
        CheckConstraint("relevance_label IN (0, 1, 2)", name="ck_evaluation_labels_label_valid"),
        UniqueConstraint(
            "job_candidate_id",
            "reviewer_id",
            name="uq_evaluation_labels_pair_reviewer",
        ),
        Index("ix_evaluation_labels_job_candidate_id", "job_candidate_id"),
        Index("ix_evaluation_labels_reviewer_id", "reviewer_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_candidates.id", ondelete="CASCADE"), nullable=False)
    reviewer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), nullable=False)
    relevance_label: Mapped[int | None] = mapped_column(Integer, nullable=False)
    review_status: Mapped[str] = mapped_column(String(20), nullable=False, default="needs_human_review")
    job_candidate: Mapped[JobCandidate] = relationship(back_populates="evaluation_labels")
    notes: Mapped[list[EvaluationNote]] = relationship(back_populates="evaluation_label")


class EvaluationNote(TimestampMixin, Base):
    __tablename__ = "evaluation_notes"
    __table_args__ = (
        Index("ix_evaluation_notes_author_id", "author_id"),
        Index("ix_evaluation_notes_evaluation_label_id", "evaluation_label_id"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    evaluation_label_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_labels.id", ondelete="CASCADE"), nullable=False)
    author_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_label: Mapped[EvaluationLabel] = relationship(back_populates="notes")


class AuditLog(TimestampMixin, Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_workspace_created", "workspace_id", "created_at"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    actor_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action: Mapped[str] = mapped_column(String(150), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)


class RefreshSession(TimestampMixin, Base):
    __tablename__ = "refresh_sessions"
    __table_args__ = (
        Index("ix_refresh_sessions_user_id", "user_id"),
        Index("ix_refresh_sessions_family_id", "family_id"),
        Index("ix_refresh_sessions_expires_at", "expires_at"),
        Index("uq_refresh_sessions_token_hash", "token_hash", unique=True),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    token_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    family_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    user: Mapped[User] = relationship(back_populates="refresh_sessions")


class TrainingJob(TimestampMixin, Base):
    """Durable, PostgreSQL-backed training job.

    One row per requested model training. Status is driven by the background
    worker (atomic claiming) and never by the API request, so training never
    runs synchronously inside an API response. Workspace isolation is enforced
    on ``workspace_id`` for every query.
    """

    __tablename__ = "training_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="ck_training_jobs_status_valid",
        ),
        CheckConstraint(
            "queue_recovery_status IN ('waiting', 'recovering', 'healthy', 'exhausted')",
            name="ck_training_jobs_queue_recovery_status_valid",
        ),
        ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_training_jobs_workspace",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["requested_by_id"],
            ["users.id"],
            name="fk_training_jobs_requested_by_user",
            ondelete="CASCADE",
        ),
        Index("ix_training_jobs_workspace_id", "workspace_id"),
        Index("ix_training_jobs_status", "status"),
        Index("ix_training_jobs_workspace_status", "workspace_id", "status"),
        Index("ix_training_jobs_model_type", "model_type"),
        Index("ix_training_jobs_created_at", "created_at"),
        Index(
            "ix_training_jobs_queue_recovery",
            "status",
            "queue_recovery_status",
            "last_queue_recovery_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    requested_by_id: Mapped[uuid.UUID] = mapped_column(nullable=False)
    model_type: Mapped[str] = mapped_column(String(50), nullable=False)
    dataset_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    training_config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    lease_duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    active_attempt_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    active_model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    artifact_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    archived_from_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    queue_recovery_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    queue_recovery_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="waiting"
    )
    queue_recovery_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_queue_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_queue_recovery_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    workspace: Mapped[Workspace] = relationship()
    requested_by: Mapped[User] = relationship()


class TrainingAttempt(TimestampMixin, Base):
    """One fenced worker attempt for a durable training job."""

    __tablename__ = "training_attempts"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'succeeded', 'failed', 'lease_expired')",
            name="ck_training_attempts_status_valid",
        ),
        UniqueConstraint("job_id", "attempt_number", name="uq_training_attempts_number"),
        Index("ix_training_attempts_job_started", "job_id", "started_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("training_jobs.id", ondelete="CASCADE"), nullable=False
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_type: Mapped[str | None] = mapped_column(String(200), nullable=True)


class TrainingOutbox(TimestampMixin, Base):
    """Transactional outbox for training-job queue publication.

    A training job and its outbox entry are inserted in the same database
    transaction, so a job is never visible without a corresponding pending
    outbox record. A publisher durably records queue publication by marking
    entries ``published``; unrecovered entries are republished on startup.
    """

    __tablename__ = "training_outbox"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'published', 'failed', 'cancelled')",
            name="ck_training_outbox_status_valid",
        ),
        Index("ix_training_outbox_status_created", "status", "created_at"),
        Index("ix_training_outbox_status_next_attempt", "status", "next_attempt_at"),
        Index("ix_training_outbox_aggregate", "aggregate_type", "aggregate_id"),
        Index(
            "uq_training_outbox_idempotency_key",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    aggregate_type: Mapped[str] = mapped_column(String(50), nullable=False)
    aggregate_id: Mapped[uuid.UUID] = mapped_column(nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    topic: Mapped[str] = mapped_column(String(200), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_error_type: Mapped[str | None] = mapped_column(String(200), nullable=True)
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    publication_lease_token: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True
    )
    publication_lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    message_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    delivery_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class RegisteredModel(TimestampMixin, Base):
    """Shared model metadata; artifact bytes remain in immutable object storage."""

    __tablename__ = "registered_models"
    __table_args__ = (
        CheckConstraint(
            "registration_status IN ('pending', 'registered', 'failed')",
            name="ck_registered_models_registration_status_valid",
        ),
        CheckConstraint(
            "lifecycle_status IN ('experimental', 'candidate', 'approved', 'rejected')",
            name="ck_registered_models_lifecycle_status_valid",
        ),
        UniqueConstraint(
            "workspace_id",
            "model_name",
            "version",
            name="uq_registered_models_workspace_name_version",
        ),
        Index(
            "uq_registered_models_active_inference",
            "workspace_id",
            "model_name",
            unique=True,
            postgresql_where=text("is_active_inference = true"),
            sqlite_where=text("is_active_inference = 1"),
        ),
        Index(
            "ix_registered_models_workspace_model_status",
            "workspace_id",
            "model_name",
            "registration_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    training_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("training_jobs.id", ondelete="SET NULL"), nullable=True
    )
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    version: Mapped[str] = mapped_column(String(100), nullable=False)
    algorithm: Mapped[str | None] = mapped_column(String(120), nullable=True)
    registration_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending"
    )
    lifecycle_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="experimental"
    )
    is_active_inference: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    artifact_key: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    registered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error_type: Mapped[str | None] = mapped_column(String(200), nullable=True)


class TrainingWorkerStatus(TimestampMixin, Base):
    """Latest non-secret operational state for each worker process."""

    __tablename__ = "training_worker_status"

    worker_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    deployment_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    region: Mapped[str] = mapped_column(String(100), nullable=False)
    topic: Mapped[str] = mapped_column(String(200), nullable=False)
    consumer_group: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    last_heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_poll_success_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_message_received_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_claim_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_job_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    poll_error_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error_type: Mapped[str | None] = mapped_column(String(200), nullable=True)
    last_error_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
