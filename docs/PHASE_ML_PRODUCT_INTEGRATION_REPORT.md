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
