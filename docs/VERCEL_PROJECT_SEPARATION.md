# Vercel Project Separation — Safe Deployment Commands

Two Vercel projects deploy from this one repository. Confusing them is the
single easiest way to break production, so this page is deliberately explicit.

## The two projects

| Project | Vercel project name | Root Directory | Config file |
|---|---|---|---|
| Frontend (React SPA) | `ai-recruitment-platform` | `frontend` | `frontend/vercel.json` |
| Backend (FastAPI + worker daemon) | `ai-recruitment-platform-api` | `.` (repository root) | `vercel.json` |

## What the local links actually are

`.vercel/` is git-ignored and holds **local** state written by `vercel link`.

**Current local state (verified):**

- `.vercel/project.json` → `ai-recruitment-platform` — **the FRONTEND project**
- `frontend/.vercel/project.json` → *(not present)*

> ⚠️ **The repository root is linked to the FRONTEND project.**
>
> Running `vercel` or `vercel --prod` from the repository root today would take
> the **backend** `vercel.json` and deploy it into the **frontend** project. That
> is the failure mode this document exists to prevent.
>
> Do **not** delete or modify `.vercel/project.json`. It is a valid link to the
> frontend project and is intentionally preserved. It is not tracked by git, so
> it cannot leak into a deployment.

## Safe command patterns

### Deploy the frontend

Use the frontend directory, where `frontend/vercel.json` is the config that
belongs to the `ai-recruitment-platform` project:

```powershell
# Preview deployment (recommended first step)
vercel --cwd frontend

# Production deployment of the frontend only
vercel --cwd frontend --prod
```

Or with an explicit project (avoids relying on any local link):

```powershell
vercel --cwd frontend --prod --project ai-recruitment-platform
```

### Deploy the backend

Set `VERCEL_ORGANIZATION_ID` and `VERCEL_PROJECT_ID` for the backend project in
the shell, then pass them explicitly. This never reads `.vercel/project.json`,
so the frontend link cannot be used by mistake:

```powershell
$env:VERCEL_PROJECT_ID = "<ai-recruitment-platform-api-project-id>"
$env:VERCEL_ORG_ID     = "<team-or-user-id>"
vercel deploy --cwd . --prod
```

With the Vercel CLI, `--cwd .` plus the two environment variables is the
supported non-interactive form; the CLI prioritises `VERCEL_PROJECT_ID` over any
local `.vercel/project.json`.

### Never do this

```powershell
# ✗ From the repository root with the frontend link in place:
vercel --prod
```

That is the one command that mixes backend configuration with the frontend
project.

## How to verify the link before deploying

```powershell
# Which project does the root link point at?
Get-Content .vercel/project.json

# Confirm the CLI resolved the target you expect (shows project name/scope):
vercel project ls
```

`projectId` in `.vercel/project.json` must be `prj_...` for
`ai-recruitment-platform` — for the frontend. For the backend, confirm
`VERCEL_PROJECT_ID` matches the API project id.

## Safe order for a release

1. Deploy the **backend** preview and verify it (see the manual checklist in
   `docs/DEPLOYMENT_ENVIRONMENT_VARIABLES.md`).
2. Point the frontend's `VITE_API_BASE_URL` at the verified backend preview.
3. Deploy the **frontend** preview and smoke-test the UI.
4. Promote the backend to production.
5. Promote the frontend to production.

Deploying the backend before the frontend means the frontend never points at a
backend that is not ready yet.

## Rollback

- Vercel keeps previous deployments; promote the previous one from the dashboard
  rather than re-deploying.
- A backend rollback never changes the database schema: `alembic upgrade head`
  is forward-only for this feature. If a rollback crosses the
  `b2c3d4e5f6a7` migration, the extra columns are nullable and harmless to the
  older code, so no downgrade is required.
