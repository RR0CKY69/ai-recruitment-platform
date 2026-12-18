# Project Cleanup Audit

Date: 2026-12-18
Scope: full repository audit, safe cleanup, verified bug fixes, and production-stability review.

This document records what was inspected, what was changed, what was deliberately left
alone, and what still needs manual attention. It does not replace the existing
architecture documentation (`docs/ML_ARCHITECTURE.md`,
`docs/DEPLOYMENT_ENVIRONMENT_VARIABLES.md`, `docs/MODEL_REGISTRY_GUIDE.md`, `README.md`).

---

## 1. Baseline and Git safety

| Check | Result |
|---|---|
| `git status --short --branch` | `HEAD (no branch)` - detached HEAD at `47214b8` |
| Branches | `origin/main` points at the same commit; no commits ahead or behind |
| Local modifications before the audit | none (only untracked audit artifacts) |
| `git stash` entries | none |
| Worktree | no uncommitted user changes were present |

The repository was left on the detached HEAD that was checked out. No branch was
switched, and nothing was committed or pushed.

Untracked files found at the start were review/inventory artifacts from earlier
sessions (`.review-*.diff`, `.review-router.txt`, `check_debug.py`,
`phase_4c2_*.py`, `git_status.txt`, `project_inventory.csv`, `tracked_files.txt`,
`untracked_review_files.zip`, `frontend/build-verify.log`). They were **not
deleted**: they were moved to an external quarantine folder (see section 6).

---

## 2. Repository architecture (as found)

- **Backend/API** - FastAPI application in `src/ml_project/api/` (`main.py` creates the
  app; routers for auth, workspaces, jobs/candidates, matching, evaluations,
  shortlists, dashboard, model experiments, AI matching, training). Entry point for
  Vercel: `api/index.py` → `ml_project.api.main:app`.
- **Domain/ML services** - `src/ml_project/*.py`: matching (TF-IDF + cosine),
  matching signals, feature extraction, evaluation, model registry, artifact
  storage, capability modules in `src/ml_project/capabilities/` (suitability,
  ranking, segmentation, semantic, time-to-hire, retraining).
- **Durable training** - `src/ml_project/training/`: transactional outbox,
  queue publisher/consumer, PostgreSQL job repository with leases, worker daemon,
  shared registry (PostgreSQL `RegisteredModel` + Tigris objects), health.
- **Worker daemon** - `worker/entrypoint.py` + `worker/Dockerfile`, configured as a
  Vercel daemon in `vercel.json`.
- **Frontend** - React 19 + TypeScript + Vite + Tailwind + TanStack Query + Axios in
  `frontend/`, deployed as a separate Vercel project.
- **Database** - SQLAlchemy models in `src/ml_project/models.py`; Alembic
  migrations in `migrations/versions/` (11 revisions).
- **Deployment** - `vercel.json` (API + daemon), `.vercelignore`,
  `frontend/vercel.json` (SPA rewrite), `pyproject.toml` (`[tool.vercel]`
  entrypoint), `requirements.txt`.

### Protected production components (untouched)

| Component | Status |
|---|---|
| Worker daemon (`worker/`, `training/worker.py`, outbox, leases, recovery) | Intact; only mechanical lint fixes |
| Tigris storage (`artifact_storage.py`, shared registry) | Intact; no key/prefix/format changes |
| Model registry / artifacts (`models/registry/`, 695 joblib + 695 metadata files, 165 MB) | Not modified, not deleted |
| Database and migrations (`migrations/`, `models.py`) | No schema change; no migration run against any database |
| FastAPI backend | Intact; routers and contracts unchanged |
| React frontend | Intact; only unused npm dependencies removed |
| Vercel configuration (`vercel.json`, `.vercelignore`, `frontend/vercel.json`) | Unchanged |

---

## 3. Bugs found and fixed

1. **`predict_registered_segmentation` raised `NameError: settings`**
   (`src/ml_project/capabilities/segmentation.py`). The function read
   `settings.is_tigris` but never defined `settings`. It is called by
   `GET /ai/segmentation` (`ai_matching.py` router). The crash only happened when a
   segmentation snapshot existed for the workspace (otherwise the function returned
   early), which is why it was not caught by tests. Fixed by loading
   `get_artifact_storage_settings()` at the start of the function. Two regression tests
   were added in `tests/test_segmentation_training.py`:
   `test_predict_registered_segmentation_uses_registered_snapshot` and
   `test_predict_registered_segmentation_none_without_snapshot`.
2. **Undefined `Session` type annotation** (`segmentation.py`,
   `evaluate_segmentation_snapshot`). Harmless at runtime because of
   `from __future__ import annotations`, but it breaks type checking and any
   `typing.get_type_hints()` call. Fixed with a `TYPE_CHECKING` import.
3. **Dead assignment** `per_job_total = report.total_pairs and None` in
   `canonical_labels.py` (`dataset_readiness_metrics`). Removed; it had no effect.
4. **Test depended on git-ignored data** - `tests/test_matching_baseline_unchanged.py`
   read `data/jobs.csv` and `data/candidates.csv`, which are private local data and not
   in Git, so the test failed on a clean clone. It now uses absolute paths and skips
   with an explicit reason when the files are absent. Behaviour is unchanged where the
   data exists.

---

## 4. Code-quality cleanup (mechanical, test-verified)

Ruff was run over `src` and `tests`. Only behaviour-preserving auto-fixes were
applied:

- `UP017` - `datetime.timezone.utc` → `datetime.UTC` (Python ≥ 3.11 is required by
  `pyproject.toml`; the worker image is Python 3.11).
- `F401` - genuinely unused imports (each diff was reviewed first; no re-exports
  were removed).
- `I001` - import sorting.
- `RUF100` - unused `noqa` directives.
- `RUF046`, `UP037`, `UP012`, `RET501` - redundant casts/quotes/encode arg/return None.

Result of the first pass: **242 → 116 remaining Ruff findings**. The remaining
findings were intentional patterns (broad `except` in best-effort paths, `dict(...)`
style, implicit string concatenation in long messages, `logger.error(..., exc_info=True)`)
or unused local variables in tests.

A follow-up cleanup on 2026-12-18 resolved the remaining 108 findings (after an
intervening session had already reduced the count): unused unpacked/local variables
were renamed or their side-effecting calls kept, `dict(...)` calls became literals,
implicit concatenations were parenthesized, exception-aware logging was made
idiomatic, nested `if`/`with` statements were collapsed, and blind exception handlers
were narrowed (or kept deliberately with an inline justification). The migration
`75d22e4b57a5` now inspects the live index set instead of swallowing every exception.
`python -m ruff check .` now reports **All checks passed**.

Full suite was re-run after the changes (see section 7).

---

## 5. Unused-code and dependency audit

### Frontend

- Removed from `frontend/package.json` (and lockfile): `@tanstack/react-table`,
  `class-variance-authority`. Neither was imported anywhere in `frontend/src`
  (verified by searching every import form).
- `frontend/package-lock.json` was regenerated with `npm install` (no version
  upgrades; 5 packages pruned).
- Verified after removal: `tsc -b && vite build` succeeds and Vitest passes
  (180 tests).
- Kept (unreferenced but intentional capability UI, not deleted to avoid removing
  features): `frontend/src/features/matching/ModelCardPanel.tsx`,
  `SemanticPanel.tsx`, `TimeToHirePanel.tsx`, `frontend/src/components/shared/Placeholder.tsx`,
  `frontend/src/lib/utils.ts` (the `cn` helper).
- One stale ignored build log (`frontend/build-verify.log`) was quarantined;
  `frontend/dist/` was regenerated with the current build and kept.

### Backend

An AST-based import graph over `src`, `tests`, `scripts`, `api`, `worker` found these
modules with no importer in the repository:

| Module | Decision |
|---|---|
| `ml_project.cli` | Kept - console entry point `ml-project` in `pyproject.toml` |
| `ml_project.boolean_generator` | Kept - documented utility (README); part of the public package |
| `ml_project.export` | Kept - documented export utility (README) |
| `ml_project.job_processing` | Kept - small CSV helper; possible external use |

None was removed: they are small, documented or externally addressable, and deleting
them could break consumers outside the repository. They are listed here for a future
owner decision.

### Streamlit

No Streamlit source, dependency, or configuration exists in the repository
(`pyproject.toml`, `requirements.txt`, `frontend/package.json`), and it is not
installed in the local virtual environment. Nothing to remove.

### Python dependencies

`pip check` reports no broken requirements. Every declared dependency was traced to a
runtime path: FastAPI/Uvicorn/SQLAlchemy/Alembic/psycopg (API + worker),
argon2-cffi/PyJWT (auth), scikit-learn/pandas/joblib (ML), boto3 (Tigris),
vercel-queue (worker), pypdf/python-docx/python-multipart (resume upload),
openpyxl (`export` extra), sentence-transformers (`semantic` extra, optional),
httpx/pytest/ruff (`dev` extra). No dependency was removed.

---

## 6. Files removed or archived

### Quarantined (moved, not deleted)

Destination: `C:\Users\CRUITER\AppData\Local\Temp\opencode\apex-recruit-quarantine-20261218\`

| File | Reason |
|---|---|
| `.review-api.diff`, `.review-art.diff`, `.review-repo.diff`, `.review-worker.diff`, `.review-router.txt` | Review artifacts from 2026-12-07; duplicated inside the zip |
| `untracked_review_files.zip` | Duplicate archive of the review files + scripts |
| `check_debug.py`, `phase_4c2_audit.py`, `phase_4c2_in_sample.py` | One-off investigation scripts (full copies preserved) |
| `git_status.txt`, `project_inventory.csv`, `tracked_files.txt` | Generated inventory output |
| `frontend/build-verify.log` | Regeneratable build log (renamed `frontend-build-verify.log`) |

Nothing was permanently deleted. The quarantine folder can be emptied by the owner
once the artifacts are no longer needed.

### Removed (regeneratable only)

| Item | Reason |
|---|---|
| `node_modules/` at the repository root (only `.vite` / `.vitest-cache` / `.package-lock.json`, 1.8 MB) | Tool caches; the root `package.json` has no dependencies. Recreated automatically if needed. |
| `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` generated by the verification runs | Regeneratable Python/tool caches |

### Retained on purpose

- `.venv/` (543 MB) - the local development/test environment.
- `frontend/node_modules/` - installed for verification and kept for local development
  (`npm ci` regenerates it).
- `models/` (165 MB) and `reports/` (23 MB) - protected ML artifacts and historical
  experiment evidence (see section 5 of the prompt's rules; they are git-ignored local
  assets). Byte-identical duplicates found: 5 files / 3.4 MB in `models/`,
  16 files / 1.5 MB in `reports/`. They were **not** deleted because registry metadata
  and reproducibility may reference them.
- `backups/` - existing database backups.
- `data/` - private local CSV data (including `data/ml/canonical_evaluation_labels.csv`).
- All `.env*` files, `.vercel/`, `.vscode/`, `.kilo/`, `.migration/`, `.github/`.

### Hidden files classification

| Category | Entries | Action |
|---|---|---|
| Critical configuration | `.git/`, `.gitignore`, `.vercelignore`, `.env*`, `.vercel/`, `.vscode/`, `.github/`, `.kilo/`, `.migration/` | Preserved |
| Regeneratable caches | `.pytest_cache/`, `.ruff_cache/`, `__pycache__/` (created by this audit's test runs) | Removed |
| Unknown | none | - |

---

## 7. Verification runs

All commands were executed in this workspace on 2026-12-18.

### Python

| Check | Command | Result |
|---|---|---|
| Test suite (baseline, before changes) | `python -m pytest -q` | **991 passed** (339 s) |
| Test suite (after source fixes) | `python -m pytest -q` | **991 passed** (346 s) |
| Test suite (final, after all changes) | `python -m pytest -q` | **993 passed** |
| Segmentation + baseline tests | `python -m pytest tests/test_segmentation_training.py tests/test_matching_baseline_unchanged.py -q` | **22 passed** |
| Lint | `python -m ruff check src tests` | 242 → 0 (final pass, see section 4) |
| Dependency consistency | `python -m pip check` | No broken requirements |
| Import checks | `import ml_project.api.main`, `ml_project.training.worker`, `ml_project.artifact_storage`, `python api/index.py` | All OK |

### Frontend

| Check | Command | Result |
|---|---|---|
| Install | `npm --prefix frontend ci` | 239 packages, OK |
| Lockfile sync | `npm --prefix frontend install` | 5 packages removed, no upgrades |
| Lint | `npm --prefix frontend run lint` | Warnings only (no errors) |
| Unit tests | `npm --prefix frontend test` | **180 passed** (34 files) |
| Production build | `npm --prefix frontend run build` (`tsc -b && vite build`) | OK; only the pre-existing >500 kB chunk warning |

### Not executed / blocked

- **PostgreSQL integration tests** (`tests/postgres`) - need a local PostgreSQL
  server and the ignored `.env.test` credentials; not run in this audit.
  (`postgres_conftest.py` deliberately refuses non-local or unapproved databases.)
- **Worker Docker image build** - Docker is not installed in this environment.
  The Dockerfile was reviewed statically (it installs the package from
  `pyproject.toml` and `vercel-queue`, then runs `worker/entrypoint.py`).
- **Vercel build/deploy** - requires the linked project and production
  environment variables. `vercel.json`, `.vercelignore`, `frontend/vercel.json` and
  `api/index.py` were reviewed; the API entry point imports successfully.
- **Tigris round-trip** - needs real Tigris credentials; not exercised.
  Artifact storage tests run against the local backend.

---

## 8. Worker daemon and Tigris integration (maintainer notes)

See also `docs/DEPLOYMENT_ENVIRONMENT_VARIABLES.md` for the full variable list.

### How the worker starts

1. `vercel.json` declares a daemon `ml-training-worker` with `root: "."`,
   `entrypoint: worker/Dockerfile`, one instance in `iad1`, and a 50 s
   termination grace period.
2. `worker/Dockerfile` (python:3.11-slim) installs the package (`pip install .`),
   the `vercel-queue` SDK, copies `worker/`, and runs
   `python worker/entrypoint.py`.
3. `worker/entrypoint.py` calls `ml_project.training.worker.main`, which builds a
   `Worker`: database session factory, queue consumer, and signal handlers for
   `SIGTERM`/`SIGINT` (graceful shutdown).
4. On startup the worker calls `recover()`: requeues expired-lease `running` jobs and
   stranded `queued` jobs, then republishes pending outbox entries.

### How jobs are processed

- The API creates a `TrainingJob` row plus a `TrainingOutbox` row **in one
  transaction** (`training/repository.create_training_job_and_outbox`).
- The outbox sweep publishes the message to the Vercel Queues topic
  (`training-jobs` by default, consumer group `ml-training-worker`, region `iad1`;
  overridable with `ML_TRAINING_QUEUE_TOPIC`, `ML_TRAINING_CONSUMER_GROUP`,
  `ML_TRAINING_QUEUE_REGION`).
- The daemon polls up to 5 messages, then for each message:
  1. `claim_training_job` performs an atomic conditional `UPDATE` `queued → running`,
     sets `heartbeat_at` and `lease_duration_seconds`, and reserves a model version.
  2. Training runs (`_run_suitability`, `_run_ranking`, `_run_segmentation`).
  3. A heartbeat thread refreshes the lease every 60 s while training runs.
  4. The result is durably recorded and the message acknowledged **only after**
     the commit. On retryable failure the message is left unacknowledged so the
     queue redelivers it; when retries are exhausted it is acknowledged as terminal.
- **Fencing:** before writing success/failure, the worker re-checks that it still
  owns a valid lease on the attempt. A late result from an expired lease is
  discarded (`training.success_discarded` / `training.failure_discarded`).

### Retries and recovery

- `fail_training_job` returns the job to `queued` with bounded exponential backoff
  plus deterministic per-attempt jitter, or marks it terminal after the retry limit.
- Expired leases are recovered by `requeue_expired_jobs`; `queued` jobs whose queue
  message was lost are recovered by `requeue_stranded_jobs`. Both write a fresh
  outbox intent atomically.
- The outbox publisher uses a publication lease so two concurrent sweeps cannot
  double-publish; failed publications back off and are flagged `exhausted` for an
  operator after the limit.

### Artifact registration and Tigris

- Training writes a local registry entry, then
  `training/shared_registry.sync_local_registration_to_shared` uploads the artifact
  to Tigris under the workspace/model/version key
  `{ML prefix}/registry/{workspace_id}/{model_name}/{version}/model.joblib`
  (`registered_artifact_location`), verifies its SHA-256, uploads
  `metadata.json` as the completion marker, and finally commits the authoritative
  `registered_models` PostgreSQL row. The job is marked succeeded only afterwards.
- The worker also writes the legacy version-only key (`{prefix}/versions/{version}/`)
  used by the capability loaders' Tigris fallback.
- **Configuration:** `ML_ARTIFACT_STORAGE_BACKEND` (`local` or `tigris`),
  `ML_ARTIFACT_BUCKET`, `ML_ARTIFACT_ENDPOINT_URL`, `ML_ARTIFACT_REGION`,
  `ML_ARTIFACT_WRITE_ACCESS_KEY_ID` / `ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY` (worker
  upload), `ML_ARTIFACT_READ_ACCESS_KEY_ID` / `ML_ARTIFACT_READ_SECRET_ACCESS_KEY`
  (API inference), `ML_ARTIFACT_CONNECT_TIMEOUT_SECONDS`,
  `ML_ARTIFACT_READ_TIMEOUT_SECONDS`, `ML_ARTIFACT_MAX_ATTEMPTS`. Never commit values.
- **Local vs remote:** with `local` (default) artifacts live on the filesystem under
  the model registry root. With `tigris`, artifacts live in the bucket and are loaded
  read-only by the API. Suitability inference prefers the PostgreSQL `RegisteredModel`
  row and its `artifact_key`; ranking/segmentation use the filesystem registry or the
  legacy Tigris version key with checksum verification.

---

## 9. Project size

| Metric | Before | After |
|---|---:|---:|
| Tracked files | 324 | 324 |
| Tracked content (LF-normalized) | 3,306,569 B (~3.15 MB) | 3,303,530 B (~3.15 MB) |
| Root untracked clutter | ~0.61 MB (13 files + log) | 0 (quarantined) |
| Root `node_modules` | 1.8 MB (cache only) | removed |
| `frontend/node_modules` | absent | installed for verification (~215 MB, regeneratable) |
| `models/` (protected) | 160.8 MB | 165.3 MB (unchanged content; count differences come from measurement timing) |
| `reports/` (protected) | 22.7 MB | 23.3 MB (test runs append experiment reports) |
| `.venv/` (dev environment) | 482.9 MB | 543.1 MB (Python caches generated by test runs) |

The repository payload itself did not shrink much because almost all local size is
protected/regeneratable: the environment, model registry, and historical reports.
The cleanup removed only regeneratable caches and quarantined one-off artifacts.
No production artifact was deleted.

---

## 10. Outstanding concerns (manual review recommended)

1. **Uncommitted work:** all fixes are in the working tree on a detached HEAD. The
   owner must review the diff and commit it on a branch (nothing was committed).
2. **Frontend lint warnings** with possible behavioural impact: `set-state-in-effect`
   and `exhaustive-deps` in `JobsPage.tsx`, `CandidatesPage.tsx`,
   `CandidateEditorDialog.tsx`, `AIMatchingCenter.tsx`; impure `Date` call during
   render in `AIMatchingCenter.tsx`. These need a human decision.
3. **Unused frontend capability panels** (`ModelCardPanel`, `SemanticPanel`,
   `TimeToHirePanel`) - kept because they implement real capabilities; wire them in
   or remove them deliberately.
4. **Unimported backend modules** (`boolean_generator`, `export`, `job_processing`) -
   kept; decide whether they are still part of the public package.
5. **Legacy Tigris key layout:** the worker writes both the workspace-scoped key and
   the legacy version-only key. Version strings are per workspace, so two workspaces
   registering the same version could collide at the legacy key. Not changed (risk).
6. **Ruff backlog:** resolved - `ruff check .` is clean as of 2026-12-18.
7. **Frontend bundle** is ~1 MB (305 kB gzip) in one chunk; code-splitting is a
   potential future improvement.
8. **PostgreSQL integration tests, Docker build, and Vercel deploy** still need to be
   run in an environment that has the credentials/infrastructure.
9. **`tests/test_matching_baseline_unchanged.py`** now skips without `data/`; the
   underlying private CSVs remain local-only by design.
10. **Duplicate local artifacts** (models 3.4 MB, reports 1.5 MB byte-identical) -
    left in place; can be pruned after checking registry references.

---

## 11. Recommended future cleanup

- Wire the unused capability panels into the AI Matching Center or delete them with
  owner approval.
- Decide the fate of the unimported package modules.
- Address React effect warnings and split the frontend bundle.
- Keep the Ruff baseline at zero; run it before merging new modules.
- If local disk size matters, move experimental `reports/` history to an archive
  (external) and keep the canonical evaluation reports; prune byte-identical
  duplicates after checking registry metadata.
