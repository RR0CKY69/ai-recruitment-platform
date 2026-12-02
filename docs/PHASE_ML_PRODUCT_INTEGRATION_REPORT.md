# Phase ML Product Integration Report

## Scope

Batch 8 integrated the five ML capability surfaces without retraining models,
changing labels or datasets, replacing artifacts, or adding a database migration.

## Implemented

- Suitability: registry-verified experimental predictions with uncalibrated probabilities and evidence explanations.
- Ranking: deterministic heuristic ordering of experimental suitability scores; no trained ranker.
- Segmentation: descriptive, non-sensitive K-Means groups with member previews and client-side filtering.
- Semantic matching: explicit dependency/weights/evaluation readiness, operator-only provisioning, and opt-in comparison against TF-IDF.
- Time-to-Hire: immutable lifecycle-event analytics, coverage reporting, stage durations, open-job ages, and job lifecycle timeline.

## Safety and readiness

- All capability routes enforce workspace membership.
- Matching and analytics routes are read-only.
- Semantic weights are never downloaded during requests or tests.
- Time-to-Hire prediction remains unavailable and does not infer historical dates.
- TF-IDF remains the production matching baseline.
- No historical lifecycle events were backfilled.

## Verification

- Focused backend regression: 23 tests passed.
- Semantic unit coverage included normalization, ranking comparison, bounds, and fingerprint mismatch.
- Matching and dashboard frontend tests passed.
- TypeScript compilation and production build passed.
- Ruff passed on changed Python files.
- `JobDetailPage.test.tsx` is not present in the repository, so no dedicated Job Details test file was run.
- PostgreSQL integration verification remains environment-gated by the local psycopg/libpq setup; no unsafe database was touched.

## Known limitations

- Suitability remains experimental and uncalibrated.
- Ranking remains heuristic.
- Segments are population-relative and not permanent identifiers.
- Semantic matching requires explicit local provisioning and a valid matching evaluation report.
- Time-to-Hire statistics are descriptive only and depend on recorded lifecycle coverage.

## Follow-on training-readiness repair

- Suitability and ranking readiness use their own supervised-data gates. Segmentation readiness counts usable, distinct candidate profiles and does not depend on reviewed labels. The capability catalog is workspace-scoped; segmentation fingerprints include the workspace ID.
- Newly eligible suitability examples are counted by pair identity from snapshots created with this version. Older snapshots without pair identities are reported as not comparable rather than estimating from row-count differences.
- The legacy suitability retrain endpoint is synchronous and writes an experimental snapshot. It does not create a durable training job, prevent cross-process duplicate runs, or promote the snapshot to production. Ranking has no trained-model registration path; segmentation runs K-Means on demand and does not persist a trained artifact. The UI therefore reports training as unavailable rather than showing a false success.
- Direct retraining now requires an explicit workspace ID; dataset fingerprints are workspace-scoped, and the CLI requires `--workspace-id`.
- Production training requires a persistent job table in the configured PostgreSQL database, an independently deployed worker that claims jobs and records progress/results, and durable shared artifact storage available to both the API and worker. Deployment currently declares no queue or worker service; adding Redis/Celery or another broker is not justified until the deployment explicitly provisions and supports it.
- The TF-IDF + cosine-similarity matching and shortlist workflow remains unchanged.
