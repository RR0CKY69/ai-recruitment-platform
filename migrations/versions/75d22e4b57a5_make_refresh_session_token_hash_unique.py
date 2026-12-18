"""make refresh session token_hash unique

Revision ID: 75d22e4b57a5
Revises: ebf570f17769
Create Date: 2026-11-01 18:17:20.958997
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import inspect

revision: str = '75d22e4b57a5'
down_revision: str | None = 'ebf570f17769'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _index_names() -> set[str]:
    """Return the index names currently defined on ``refresh_sessions``.

    Inspecting the live schema is explicit and idempotent: a missing index is
    skipped instead of being hidden by a broad ``except Exception``.
    """
    return {
        str(index["name"])
        for index in inspect(op.get_bind()).get_indexes("refresh_sessions")
        if index.get("name")
    }


def upgrade() -> None:
    op.execute(
        """
        DELETE FROM refresh_sessions
        WHERE id IN (
            SELECT id FROM (
                SELECT id, ROW_NUMBER() OVER (PARTITION BY token_hash ORDER BY created_at) as rn
                FROM refresh_sessions
            ) t WHERE t.rn > 1
        )
        """
    )
    if "ix_refresh_sessions_token_hash" in _index_names():
        op.drop_index("ix_refresh_sessions_token_hash", table_name="refresh_sessions")
    op.create_index("uq_refresh_sessions_token_hash", "refresh_sessions", ["token_hash"], unique=True)


def downgrade() -> None:
    if "uq_refresh_sessions_token_hash" in _index_names():
        op.drop_index("uq_refresh_sessions_token_hash", table_name="refresh_sessions")
    op.create_index("ix_refresh_sessions_token_hash", "refresh_sessions", ["token_hash"])
