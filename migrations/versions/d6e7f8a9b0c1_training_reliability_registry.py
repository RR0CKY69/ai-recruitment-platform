"""Add fenced worker attempts, shared model metadata, and worker status.

Revision ID: d6e7f8a9b0c1
Revises: c4d5e6f7a8b9
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d6e7f8a9b0c1"
down_revision: str | None = "c4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _sqlite() -> bool:
    """SQLite cannot ALTER TABLE to add a CHECK constraint (or add many columns
    safely); the migration uses Alembic batch mode there. PostgreSQL keeps the
    plain additive DDL."""
    return op.get_bind().dialect.name == "sqlite"


def upgrade() -> None:
    _add_training_job_columns()
    _create_training_attempts()
    _add_training_outbox_columns()
    _create_registered_models()
    _create_training_worker_status()


def _add_training_job_columns() -> None:
    with op.batch_alter_table("training_jobs") as batch:
        batch.add_column(sa.Column("active_attempt_id", sa.Uuid(), nullable=True))
        batch.add_column(sa.Column("active_model_version", sa.String(length=100), nullable=True))
        batch.add_column(
            sa.Column(
                "queue_recovery_attempts",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch.add_column(
            sa.Column(
                "queue_recovery_status",
                sa.String(length=20),
                nullable=False,
                server_default="waiting",
            )
        )
        batch.add_column(sa.Column("queue_recovery_reason", sa.Text(), nullable=True))
        batch.add_column(
            sa.Column("last_queue_message_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch.add_column(
            sa.Column("last_queue_recovery_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch.create_check_constraint(
            "ck_training_jobs_queue_recovery_status_valid",
            "queue_recovery_status IN ('waiting', 'recovering', 'healthy', 'exhausted')",
        )
    op.create_index(
        "ix_training_jobs_queue_recovery",
        "training_jobs",
        ["status", "queue_recovery_status", "last_queue_recovery_at"],
    )


def _create_training_attempts() -> None:
    op.create_table(
        "training_attempts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_type", sa.String(length=200), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('running', 'succeeded', 'failed', 'lease_expired')",
            name="ck_training_attempts_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"], ["training_jobs.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "attempt_number", name="uq_training_attempts_number"),
    )
    op.create_index(
        "ix_training_attempts_job_started",
        "training_attempts",
        ["job_id", "started_at"],
    )


def _add_training_outbox_columns() -> None:
    with op.batch_alter_table("training_outbox") as batch:
        batch.add_column(sa.Column("last_error_type", sa.String(length=200), nullable=True))
        batch.add_column(
            sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch.add_column(sa.Column("publication_lease_token", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column(
                "publication_lease_expires_at", sa.DateTime(timezone=True), nullable=True
            )
        )
        batch.add_column(sa.Column("message_id", sa.String(length=255), nullable=True))
        batch.add_column(
            sa.Column(
                "delivery_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch.add_column(
            sa.Column("last_delivered_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch.add_column(
            sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True)
        )
    op.create_index(
        "ix_training_outbox_status_next_attempt",
        "training_outbox",
        ["status", "next_attempt_at"],
    )


def _create_registered_models() -> None:
    op.create_table(
        "registered_models",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("training_job_id", sa.Uuid(), nullable=True),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("version", sa.String(length=100), nullable=False),
        sa.Column("algorithm", sa.String(length=120), nullable=True),
        sa.Column("registration_status", sa.String(length=20), nullable=False),
        sa.Column("lifecycle_status", sa.String(length=20), nullable=False),
        sa.Column(
            "is_active_inference",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("artifact_key", sa.String(length=1000), nullable=True),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=True),
        sa.Column("registered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_type", sa.String(length=200), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "registration_status IN ('pending', 'registered', 'failed')",
            name="ck_registered_models_registration_status_valid",
        ),
        sa.CheckConstraint(
            "lifecycle_status IN ('experimental', 'candidate', 'approved', 'rejected')",
            name="ck_registered_models_lifecycle_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"], ["workspaces.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["training_job_id"], ["training_jobs.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "workspace_id",
            "model_name",
            "version",
            name="uq_registered_models_workspace_name_version",
        ),
    )
    op.create_index(
        "ix_registered_models_workspace_model_status",
        "registered_models",
        ["workspace_id", "model_name", "registration_status"],
    )
    op.create_index(
        "uq_registered_models_active_inference",
        "registered_models",
        ["workspace_id", "model_name"],
        unique=True,
        postgresql_where=sa.text("is_active_inference = true"),
        sqlite_where=sa.text("is_active_inference = 1"),
    )


def _create_training_worker_status() -> None:
    op.create_table(
        "training_worker_status",
        sa.Column("worker_id", sa.String(length=255), nullable=False),
        sa.Column("deployment_id", sa.String(length=255), nullable=True),
        sa.Column("region", sa.String(length=100), nullable=False),
        sa.Column("topic", sa.String(length=200), nullable=False),
        sa.Column("consumer_group", sa.String(length=200), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_poll_success_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_message_received_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_claim_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_job_completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("poll_error_count", sa.Integer(), nullable=False),
        sa.Column("last_error_type", sa.String(length=200), nullable=True),
        sa.Column("last_error_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("worker_id"),
    )
    op.create_index(
        "ix_training_worker_status_heartbeat",
        "training_worker_status",
        ["last_heartbeat_at"],
    )


def downgrade() -> None:
    """Structural rollback only (schema teardown, e.g. an isolated test DB).

    This does NOT recover data. Production rollback is intentionally out of
    scope: dropping these tables discards training attempts and shared registry
    metadata, and model artifacts in Tigris are never removed here. Never run
    ``alembic downgrade`` against production; restore from a backup instead.
    """
    op.drop_index("ix_training_worker_status_heartbeat", table_name="training_worker_status")
    op.drop_table("training_worker_status")

    op.drop_index("uq_registered_models_active_inference", table_name="registered_models")
    op.drop_index(
        "ix_registered_models_workspace_model_status", table_name="registered_models"
    )
    op.drop_table("registered_models")

    op.drop_index("ix_training_outbox_status_next_attempt", table_name="training_outbox")
    with op.batch_alter_table("training_outbox") as batch:
        batch.drop_column("acknowledged_at")
        batch.drop_column("last_delivered_at")
        batch.drop_column("delivery_count")
        batch.drop_column("message_id")
        batch.drop_column("publication_lease_expires_at")
        batch.drop_column("publication_lease_token")
        batch.drop_column("next_attempt_at")
        batch.drop_column("last_error_type")

    op.drop_index("ix_training_attempts_job_started", table_name="training_attempts")
    op.drop_table("training_attempts")

    op.drop_index("ix_training_jobs_queue_recovery", table_name="training_jobs")
    with op.batch_alter_table("training_jobs") as batch:
        batch.drop_constraint(
            "ck_training_jobs_queue_recovery_status_valid", type_="check"
        )
        batch.drop_column("last_queue_recovery_at")
        batch.drop_column("last_queue_message_at")
        batch.drop_column("queue_recovery_reason")
        batch.drop_column("queue_recovery_status")
        batch.drop_column("queue_recovery_attempts")
        batch.drop_column("active_model_version")
        batch.drop_column("active_attempt_id")
