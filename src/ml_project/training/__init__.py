"""Durable ML training infrastructure.

Provides a PostgreSQL-backed training-job store, a transactional outbox for
queue publication, and a background worker that trains models asynchronously.
Training jobs are never executed synchronously inside an API request.
"""

from __future__ import annotations

from ml_project.training.repository import (
    TrainingJobNotFound,
    claim_training_job,
    complete_training_job,
    create_training_job_and_outbox,
    fail_training_job,
    get_training_job,
    is_lease_expired,
    list_pending_outbox,
    list_training_jobs,
    mark_outbox_published,
    recover_expired_lease_jobs,
    refresh_heartbeat,
    reset_training_job_to_queued,
)

__all__ = [
    "TrainingJobNotFound",
    "claim_training_job",
    "complete_training_job",
    "create_training_job_and_outbox",
    "fail_training_job",
    "get_training_job",
    "is_lease_expired",
    "list_pending_outbox",
    "list_training_jobs",
    "mark_outbox_published",
    "recover_expired_lease_jobs",
    "refresh_heartbeat",
    "reset_training_job_to_queued",
]
