"""Archive retryable training attempts without deleting their records.

Revision ID: c4d5e6f7a8b9
Revises: b2c3d4e5f6a7
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4d5e6f7a8b9"
down_revision: str | None = "b2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "training_jobs",
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "training_jobs",
        sa.Column("archived_from_status", sa.String(length=20), nullable=True),
    )
    with op.batch_alter_table("training_outbox") as batch:
        batch.drop_constraint("ck_training_outbox_status_valid", type_="check")
        batch.create_check_constraint(
            "ck_training_outbox_status_valid",
            "status IN ('pending', 'published', 'failed', 'cancelled')",
        )


def downgrade() -> None:
    op.execute(
        "UPDATE training_outbox SET status = 'failed' WHERE status = 'cancelled'"
    )
    with op.batch_alter_table("training_outbox") as batch:
        batch.drop_constraint("ck_training_outbox_status_valid", type_="check")
        batch.create_check_constraint(
            "ck_training_outbox_status_valid",
            "status IN ('pending', 'published', 'failed')",
        )
    op.drop_column("training_jobs", "archived_from_status")
    op.drop_column("training_jobs", "archived_at")
