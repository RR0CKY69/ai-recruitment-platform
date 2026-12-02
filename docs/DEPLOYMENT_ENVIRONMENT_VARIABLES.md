# Durable Training — Deployment Environment Variables

This page lists the environment variable **names** required to deploy durable ML
training. It contains **no secret values**. Set real values only through the
Vercel dashboard (Project → Settings → Environment Variables) or your secret
manager — never commit them.

## Two Vercel projects

The repository is split across two Vercel projects:

| Project | Root directory | What it serves | Project link file |
|---|---|---|---|
| API (backend) | repository root | FastAPI app (`api/index.py`), training endpoints, and the training worker daemon | **none tracked** — created by `vercel link` |
| Frontend | `frontend/` | React SPA | not tracked either; the local link is `frontend/.vercel/project.json` |

> `.vercel/` is git-ignored. The local root `.vercel/project.json` on a
> developer machine points at the **frontend** project, so never run
> `vercel --prod` from the repository root expecting to deploy the backend —
> link the backend explicitly first (`vercel link`) and confirm the project id.

### `vercel.json` locations

- `vercel.json` at the repository root configures the **backend** project
  (Python runtime, `api/index.py`, train endpoint limits, the training worker
  daemon). This is correct for a project whose Root Directory is the repository
  root.
- `frontend/vercel.json` configures the **frontend** project (Vite build, SPA
  rewrite). It is correct for a project whose Root Directory is `frontend`.

Do not move either file: each must sit in its own project's root directory.

## Variables required by the **backend** project

### Core (already required by the existing API)

| Name | Purpose | Notes |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string for the API and worker | Psycopg URL. Production uses the managed database. |
| `JWT_SECRET_KEY` | Access-token signing key | ≥ 32 UTF-8 bytes |
| `JWT_ISSUER` | Access-token issuer claim | |
| `JWT_AUDIENCE` | Access-token audience claim | |
| `REFRESH_TOKEN_HASH_SECRET` | Refresh-token hashing secret | ≥ 32 UTF-8 bytes; **required in production** |
| `CORS_ALLOWED_ORIGINS` | Allowed browser origins | Explicit list; wildcards are rejected |
| `ENV` | Runtime environment | Set to `production` on production deployments |

### Durable training and artifacts (this feature)

| Name | Purpose | Notes |
|---|---|---|
| `ML_DURABLE_TRAINING_ENABLED` | Turns on durable (asynchronous) training | `true` to enable. When unset, submissions are rejected with a 409 and the synchronous behaviour is unchanged. |
| `ML_ARTIFACT_STORAGE_BACKEND` | Artifact backend for the API and worker | `local` or `tigris`. **Set `tigris` for production** so artifacts survive the ephemeral function filesystem. |
| `ML_ARTIFACT_BUCKET` | Tigris bucket name | Required when backend is `tigris` |
| `ML_ARTIFACT_ENDPOINT_URL` | Tigris S3-compatible endpoint | e.g. the Tigris storage endpoint |
| `ML_ARTIFACT_REGION` | Tigris region | `auto` for Tigris |
| `ML_ARTIFACT_WRITE_ACCESS_KEY_ID` | **ReadWrite** key id used by the worker to upload artifacts | Worker/backend only |
| `ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY` | **ReadWrite** secret used by the worker to upload artifacts | Worker/backend only |
| `ML_ARTIFACT_READ_ACCESS_KEY_ID` | **ReadOnly** key id used for inference downloads | API |
| `ML_ARTIFACT_READ_SECRET_ACCESS_KEY` | **ReadOnly** secret used for inference downloads | API |
| `ML_ARTIFACT_CONNECT_TIMEOUT_SECONDS` | S3 connect timeout | Optional; default `15`. Raise on slow links. |
| `ML_ARTIFACT_READ_TIMEOUT_SECONDS` | S3 read/write timeout | Optional; default `120`. Large artifacts need this to be generous. |
| `ML_ARTIFACT_MAX_ATTEMPTS` | S3 retry attempts (`standard` mode) | Optional; default `3`. |
| `VERCEL_QUEUE_TOKEN` | Token used by the Vercel Queues SDK | Optional on Vercel: the SDK falls back to a Vercel OIDC token. Set only if OIDC is unavailable. |
| `VERCEL_DEPLOYMENT_ID` | Deployment to pin queue reads/writes to | Normally injected automatically on Vercel. |

### Model registry path

| Name | Purpose | Notes |
|---|---|---|
| `ML_MODEL_REGISTRY_DIR` | Filesystem root for the local registry during a training run | Optional. The worker trains into the function's temporary filesystem and uploads the artifact to Tigris. |

## Variables required by the **frontend** project

| Name | Purpose | Notes |
|---|---|---|
| `VITE_API_BASE_URL` | Base URL of the backend API | Public (embedded in the bundle) — a URL, not a secret |

## Vercel Queues SDK environment (read directly by `vercel-queue`)

The Python queue SDK resolves its own configuration. These are read by the SDK,
not by this codebase:

| Name | Purpose |
|---|---|
| `VERCEL_QUEUE_TOKEN` | Bearer token for the queue broker (`vc-dev-token` under `vercel dev`) |
| `VERCEL_DEPLOYMENT_ID` | Deployment the producer/consumer is pinned to |
| `VERCEL_QUEUE_BASE_URL` | Optional override of the queue broker URL |

If neither `VERCEL_QUEUE_TOKEN` nor a Vercel OIDC token is available, the worker
cannot poll the queue and must fall back to the PostgreSQL lease-recovery path
(see below).

## Worker execution model

The training worker (`src/ml_project/training/worker.py`) is a long-running
loop and is **not** a request handler. It must run on a host that allows
long-running processes — a container (see `worker/Dockerfile`), a Vercel
daemon, or a dedicated worker dyno. That host must:

1. Set every **backend** variable above (it is the same application).
2. Set `ML_DURABLE_TRAINING_ENABLED=true`.
3. Have `vercel-queue` installed if it is to consume Vercel Queues.
4. Have access to PostgreSQL (for the durable job table and lease recovery).

### If the queue is unavailable: lease recovery still works

Training job state always lives in PostgreSQL, never in the queue. If the worker
cannot reach Vercel Queues (missing token/OIDC, outage, or a plain container),
the durable job rows are still recoverable:

- `recover_expired_lease_jobs()` returns expired `running` jobs to `queued`.
- A worker that can reach PostgreSQL (or the submit/status API plus a requeue
  path) can re-drive those jobs.

A `POST /training/jobs/{id}/requeue` endpoint and a periodic recovery sweep are
the safety net when queues are not guaranteed. See
`docs/ML_READINESS_AND_LIMITATIONS.md` for the current status of that endpoint.


---

# Manual Deployment Checklist

Work top to bottom. Each step has a verification command or observable result.
Do not skip a verification because the previous step "usually works".

## 0. Preconditions

- [ ] `git status` shows only the intended training changes.
- [ ] `pytest tests -q` passes (backend), `pytest tests/postgres -q` passes.
- [ ] `npm test` and `npm run build` pass in `frontend/`.
- [ ] `alembic heads` shows **exactly one** head.
- [ ] `worker/` is committed to the repository (it must be in the deployment
      context for the backend project).

## 1. Neon PostgreSQL

- [ ] Create or select the production database and role.
- [ ] Set `DATABASE_URL` in the **backend** Vercel project (Production + Preview).
- [ ] Apply migrations **against Neon**, from a machine with the production URL:
      `alembic upgrade head`
- [ ] Verify: `SELECT version_num FROM alembic_version;` returns
      `b2c3d4e5f6a7`.
- [ ] Verify the `training_jobs` table has `heartbeat_at` and
      `lease_duration_seconds`:
      `SELECT column_name FROM information_schema.columns WHERE table_name='training_jobs';`

## 2. Tigris object storage

- [ ] Create the bucket; note its name.
- [ ] Create a **ReadWrite** key pair (worker uploads) and a **ReadOnly** key
      pair (inference downloads).
- [ ] Set on the **backend** project:
      `ML_ARTIFACT_STORAGE_BACKEND`, `ML_ARTIFACT_BUCKET`,
      `ML_ARTIFACT_ENDPOINT_URL`, `ML_ARTIFACT_REGION`,
      `ML_ARTIFACT_WRITE_ACCESS_KEY_ID`, `ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY`,
      `ML_ARTIFACT_READ_ACCESS_KEY_ID`, `ML_ARTIFACT_READ_SECRET_ACCESS_KEY`.
- [ ] Confirm conditional-create support: uploading the same key twice must
      return `412 PreconditionFailed` (the storage layer relies on
      `IfNoneMatch="*"` so a version is never silently overwritten).
- [ ] Verify after the first real training run that **both**
      `suitability/versions/<version>/model.joblib` and
      `.../metadata.json` exist. A missing `metadata.json` makes the version
      invisible to `list_versions()`.

## 3. Vercel Queues

- [ ] Provision the `training-jobs` topic and the `ml-training-worker`
      consumer group.
- [ ] Ensure `vercel-queue` is installed in the worker environment
      (`pip install -e ".[worker]"` — the Dockerfile already does this).
- [ ] Ensure a queue token resolves: either the Vercel OIDC token is available
      to the daemon, or `VERCEL_QUEUE_TOKEN` is set on the **backend** project.
- [ ] Verify: publish a test message and confirm it is delivered to the
      consumer group (`vercel queues …` or the dashboard).

## 4. Backend project (`ai-recruitment-platform-api`)

- [ ] Root Directory is the repository root.
- [ ] `ENV=production`.
- [ ] Core secrets set: `DATABASE_URL`, `JWT_SECRET_KEY`, `JWT_ISSUER`,
      `JWT_AUDIENCE`, `REFRESH_TOKEN_HASH_SECRET`, `CORS_ALLOWED_ORIGINS`.
- [ ] `ML_DURABLE_TRAINING_ENABLED=true`.
- [ ] Deploy a **preview** (see `docs/VERCEL_PROJECT_SEPARATION.md` for the
      exact command — never `vercel --prod` from the repo root).
- [ ] Verify the preview: `GET /health` returns `{"status":"ok"}`.

## 5. Vercel Daemon (training worker)

- [ ] The `daemons` entry in `vercel.json` points at `worker/entrypoint.py`.
- [ ] The daemon starts and logs
      `[ml-training-worker] started (poll_interval=…, max_retries=3)`.
- [ ] Verify it does **not** exit immediately (it is a long-running loop, not a
      request handler).
- [ ] Send `SIGTERM` and confirm the log line
      `[ml-training-worker] shutting down (processed=…, errors=…)`.

## 6. Frontend project (`ai-recruitment-platform`)

- [ ] Root Directory is `frontend`.
- [ ] `VITE_API_BASE_URL` points at the **verified** backend preview/production
      URL.
- [ ] Deploy the frontend preview with `vercel --cwd frontend`.
- [ ] Open the SPA; confirm login and the Matching page render (Candidate
      Matching behaviour must be unchanged).

## 7. End-to-end training verification (do this on preview, not production)

- [ ] Submit one job: `POST /training/jobs` with a workspace that meets the
      gate; expect `202` with `status: "queued"`.
- [ ] Poll `GET /training/jobs/{id}` until terminal.
- [ ] Success must mean: `status: "succeeded"`, `artifact_reference` is a
      `suitability/versions/...` key (not a bare version id), and both Tigris
      objects exist.
- [ ] Failure drill: stop the daemon mid-run, wait past the lease
      (`lease_duration_seconds`, default 300s), restart it, and confirm the job
      is recovered and re-run — exactly once.
- [ ] Requeue drill: `POST /training/jobs/{id}/requeue?workspace_id=…` for a
      stuck job; expect `202`. Repeat the call and confirm no duplicate
      execution (the atomic claim prevents it).
- [ ] Duplicate-delivery drill: publish the same message twice; confirm only
      one training run occurs.

## 8. Promote to production

- [ ] Promote the backend deployment.
- [ ] Re-run the end-to-end check against production with a single job.
- [ ] Promote the frontend deployment.

## 9. Known bundle-size note

Measured locally (`pip` distribution sizes, uncompressed): the full ML stack is
**≈362 MB**, of which **≈268 MB** is worker-only
(`scipy 129 MB`, `pandas 71 MB`, `numpy 52 MB`, `scikit-learn 41 MB`,
`botocore 22 MB`, `joblib 2 MB`, `boto3 1 MB`, `s3transfer <1 MB`). The API
import path needs pandas/numpy but not scikit-learn/scipy/boto3.

- [ ] If a Vercel build reports bundle-size pressure, splitting the API and the
      worker into separate projects is the safe fix: keep this project as the
      **worker** (full dependency set) and give the API its own project with a
      reduced requirements file. That is a deployment-topology change and must
      be validated with a real build before relying on it.
- [ ] Do **not** blindly exclude `scipy`/`scikit-learn` from the shared bundle:
      the training daemon imports them.
