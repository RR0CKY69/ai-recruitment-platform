"""add soft-removal state to job candidate assignments

Revision ID: c3d7a1f9b204
Revises: 8a4f6c1d2e90
Create Date: 2026-11-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c3d7a1f9b204"
down_revision: str | None = "8a4f6c1d2e90"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("job_candidates") as batch_op:
        batch_op.add_column(sa.Column("removed_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("removed_by_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(
            "fk_job_candidates_removed_by_id_users",
            "users",
            ["removed_by_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            "ix_job_candidates_workspace_job_active",
            ["workspace_id", "job_id", "removed_at"],
        )


def downgrade() -> None:
    with op.batch_alter_table("job_candidates") as batch_op:
        batch_op.drop_index("ix_job_candidates_workspace_job_active")
        batch_op.drop_constraint(
            "fk_job_candidates_removed_by_id_users", type_="foreignkey"
        )
        batch_op.drop_column("removed_by_id")
        batch_op.drop_column("removed_at")
