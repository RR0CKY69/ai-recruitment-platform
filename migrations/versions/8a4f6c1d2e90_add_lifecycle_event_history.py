"""add immutable job and candidate lifecycle event history

Revision ID: 8a4f6c1d2e90
Revises: 75d22e4b57a5
Create Date: 2026-11-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "8a4f6c1d2e90"
down_revision: str | None = "75d22e4b57a5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "job_lifecycle_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("event_type", sa.String(length=20), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor_id", sa.Uuid(), nullable=True),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "event_type IN ('OPENED', 'ON_HOLD', 'CLOSED', 'REOPENED', 'FILLED')",
            name="ck_job_lifecycle_events_type_valid",
        ),
        sa.CheckConstraint(
            "source IN ('live', 'import')",
            name="ck_job_lifecycle_events_source_valid",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_job_lifecycle_events_workspace_id_workspaces",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_job_lifecycle_events_workspace_job",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["actor_id"],
            ["users.id"],
            name="fk_job_lifecycle_events_actor_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_lifecycle_events")),
    )
    op.create_index(
        "ix_job_lifecycle_events_workspace_occurred",
        "job_lifecycle_events",
        ["workspace_id", "occurred_at"],
    )
    op.create_index(
        "ix_job_lifecycle_events_job_occurred",
        "job_lifecycle_events",
        ["job_id", "occurred_at"],
    )

    op.create_table(
        "job_candidate_stage_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("candidate_id", sa.Uuid(), nullable=False),
        sa.Column("from_stage", sa.String(length=20), nullable=True),
        sa.Column("to_stage", sa.String(length=20), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor_id", sa.Uuid(), nullable=True),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "from_stage IS NULL OR from_stage IN "
            "('SOURCED', 'REVIEWING', 'SHORTLISTED', 'REJECTED', 'HIRED')",
            name="ck_job_candidate_stage_events_from_valid",
        ),
        sa.CheckConstraint(
            "to_stage IN ('SOURCED', 'REVIEWING', 'SHORTLISTED', 'REJECTED', 'HIRED')",
            name="ck_job_candidate_stage_events_to_valid",
        ),
        sa.CheckConstraint(
            "source IN ('live', 'import')",
            name="ck_job_candidate_stage_events_source_valid",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_job_candidate_stage_events_workspace_id_workspaces",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "job_id"],
            ["jobs.workspace_id", "jobs.id"],
            name="fk_job_candidate_stage_events_workspace_job",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "candidate_id"],
            ["candidates.workspace_id", "candidates.id"],
            name="fk_job_candidate_stage_events_workspace_candidate",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["actor_id"],
            ["users.id"],
            name="fk_job_candidate_stage_events_actor_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_candidate_stage_events")),
    )
    op.create_index(
        "ix_job_candidate_stage_events_workspace_occurred",
        "job_candidate_stage_events",
        ["workspace_id", "occurred_at"],
    )
    op.create_index(
        "ix_job_candidate_stage_events_job_candidate_occurred",
        "job_candidate_stage_events",
        ["job_id", "candidate_id", "occurred_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_job_candidate_stage_events_job_candidate_occurred",
        table_name="job_candidate_stage_events",
    )
    op.drop_index(
        "ix_job_candidate_stage_events_workspace_occurred",
        table_name="job_candidate_stage_events",
    )
    op.drop_table("job_candidate_stage_events")
    op.drop_index("ix_job_lifecycle_events_job_occurred", table_name="job_lifecycle_events")
    op.drop_index(
        "ix_job_lifecycle_events_workspace_occurred",
        table_name="job_lifecycle_events",
    )
    op.drop_table("job_lifecycle_events")
