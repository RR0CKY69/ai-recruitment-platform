"""Model experiment metadata endpoint (workspace-scoped, read-only)."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.api.dependencies import (
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.ml_experiments import get_model_experiments
from ml_project.models import User, Workspace

router = APIRouter(tags=["model experiments"])


@router.get("/model-experiments")
def list_model_experiments(
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return verified ML experiment metadata for a member workspace.

    Authorization is enforced via workspace membership. Only the workspace that
    actually produced the experiments (Kinetic Hire) receives results; every
    other workspace gets an explicit ``available: false`` payload. No model is
    loaded or trained and no database rows are written.
    """
    require_workspace_membership(session, user, workspace_id)
    workspace = session.scalar(select(Workspace).where(Workspace.id == workspace_id))
    if workspace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workspace not found.",
        )
    payload = get_model_experiments(workspace.slug)
    payload["workspace_id"] = str(workspace_id)
    payload["workspace_name"] = workspace.name
    return payload
