"""Entry point for the Vercel Daemon that runs the ML training worker.

The daemon process:
1. Recovers interrupted (stale ``running``) jobs and unpublished outbox entries.
2. Polls the Vercel Queues ``training-jobs`` topic in manual poll mode.
3. Atomically claims each job (``queued`` -> ``running``), runs training, and
   durably records the result before acknowledging the queue message.

It is started by the daemon's Dockerfile CMD. Graceful shutdown is handled by
the worker loop on SIGTERM.
"""

from __future__ import annotations

from ml_project.training.worker import main

if __name__ == "__main__":
    main()
