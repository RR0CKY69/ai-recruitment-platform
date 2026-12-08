# Kinetic Hire — Manual Training Readiness Report

**Workspace:** Kinetic Hire
**Status:** READ-ONLY readiness assessment — no training started, no CLI command invented, no existing pipeline bypassed.
**Source:** existing code only (`src/ml_project/`), verified against the branch `fix/durable-ml-reliability-registry` after corrections.

---

## 1. Supported manual training entry points

Three capabilities support manual (operator-initiated) training. None run automatically; each is invoked explicitly.

| Capability | Entry point (library function) | API route / CLI | Trains on | Writes artifact to |
|---|---|---|---|---|
| Suitability | `ml_project.capabilities.retraining.retrain_suitability(session, *, workspace_id, registry_root, experiment_id, seed, reports_dir, version)` | `POST /retrain` (api/routers/matching.py:336) | Reviewed job-candidate pairs (genuine labels) | Local/Tigris model registry |
| Ranking | `ml_project.capabilities.ranking_training.train_ranking_experiment(session, *, workspace_id, experiment_id, output_dir, registry_root, n_splits)` | Programmatic only (no HTTP route) | Grouped-by-job reviewed labels | `reports/experiments/` only (no registry) |
| Segmentation | `ml_project.capabilities.segmentation.train_segmentation_snapshot(candidates, *, workspace_id, registry_root)` | Programmatic only (no HTTP route) | Usable workspace candidate profiles | Local/Tigris model registry |

### Suitability — `retrain_suitability`
**Required arguments:** `session` (SQLAlchemy Session), `workspace_id` (UUID or str).
**Optional:** `registry_root` (defaults to `default_registry_root()`), `experiment_id`, `seed` (default 42), `reports_dir`, `version` (defaults to next free `X.Y.Z-exp`).
**Algorithm:** `random_forest` (fixed; not user-selectable).
**Determinism:** fixed seed, deterministic feature row order — refits are identical.

### Ranking — `train_ranking_experiment`
**Required arguments:** `session`, `workspace_id`.
**Optional:** `experiment_id`, `output_dir` (defaults to `reports/experiments/`), `registry_root`, `n_splits` (default 5).
**Algorithms:** `random_forest` and `hist_gradient_boosting` (both attempted; partial results preserved if one fails).
**Note:** writes experiment artifacts to `reports/experiments/` only — no model-registry writes, no Tigris uploads, no production promotion. Does not depend on suitability inference.

### Segmentation — `train_segmentation_snapshot`
**Required arguments:** `candidates` (list of `Candidate`, already workspace-scoped), `workspace_id`.
**Optional:** `registry_root` (defaults to `default_registry_root()`).
**Algorithm:** K-Means (`n_clusters` chosen by silhouette, `random_state` fixed, `n_init=10`), with `StandardScaler`.
**Note:** serialized payload includes kmeans + scaler + used features.

---

## 2. Dataset eligibility requirements (gates, not quality gates)

### Suitability (`training_eligibility`, retraining.py:62)
| Requirement | Minimum | Kinetic Hire must have |
|---|---|---|
| Eligible reviewed pairs | 10 | ≥ 10 |
| Job groups | 2 | ≥ 2 |
| Relevance levels (distinct labels) | 2 | ≥ 2 |

Additional: the dataset fingerprint must differ from the last successful snapshot (workspace-scoped, or legacy workspace-less). If unchanged, `RetrainingNotEligible` with blocker `"The eligible dataset fingerprint has not changed since the last successful run."` No new model is produced.

### Ranking (`ranking_readiness`, ranking.py:199)
| Requirement | Minimum | Kinetic Hire must have |
|---|---|---|
| Jobs per fold (validation) | 3 | ≥ 3 jobs in every fold |
| Fully-graded pairs per job | 3 | ≥ 3 reviewed pairs per job |
| Relevance levels per job | 2 | ≥ 2 distinct labels per job |
| Total job groups | 15 | `MIN_TOTAL_JOB_GROUPS = 3 * 5 = 15` |

Uses `GroupKFold` grouped by job UUID; no job-group leakage across train/validation. Every validation job must achieve complete evaluation coverage (`evaluation_status == "complete"`), otherwise the experiment fails.

### Segmentation (`training_readiness`, segmentation.py:89)
| Requirement | Minimum | Kinetic Hire must have |
|---|---|---|
| Usable workspace candidates | 12 | `MIN_CANDIDATES = 12` |
| Distinct profile feature vectors | 2 | ≥ 2 |

"Usable" = candidate has `experience_years` set OR at least one skill. Sensitive attributes (name, email, location, education) are never used as features.

---

## 3. Output artifact locations and verification

### Registry root resolution (`model_registry.default_registry_root`)
1. `ML_MODEL_REGISTRY_DIR` env var if set (`~` expanded; relative values resolved against project root, never CWD).
2. Otherwise `PROJECT_ROOT / models / registry`.

### Local (non-Tigris) artifact layout
- Model: `{registry_root}/suitability/versions/{version}/model.joblib`
- Metadata: `{registry_root}/suitability/versions/{version}/metadata.json`
- A version is *registered* only when **both** objects exist; metadata is the completion marker.

### Tigris object-storage layout (production, `ML_ARTIFACT_STORAGE_BACKEND=tigris`)
- Model: `suitability/versions/{version}/model.joblib`
- Metadata: `suitability/versions/{version}/metadata.json`
- Shared-registry (worker-mirrored) keys are workspace-namespaced: `{ARTIFACT_OBJECT_PREFIX}/registry/{workspace_id}/{model_name}/{version}/model.joblib` (+ `metadata.json`). `ARTIFACT_OBJECT_PREFIX = "suitability"`.

### Version naming
- Suitability/segmentation: `X.Y.Z-exp` (e.g. `0.1.2-exp`), monotonically increasing patch within a model name; never overwrites an existing registered version.
- Worker durability branch tags suitability versions per workspace: `{MODEL_VERSION}-ws{sha256(workspace_id)[:12]}` (e.g. `0.1.1-exp-wsabc123def45`), so tenants never collide.

### Verification steps (read-only, do not modify)
For any produced artifact:
1. Confirm both `model.joblib` and `metadata.json` exist at the version path (local `model_exists`/`metadata_exists`; Tigris `object_exists`).
2. Confirm SHA-256: `hashlib.sha256(model_bytes).hexdigest()` == `metadata["artifact"]["sha256"]` (or `storage.verify_model_sha256(version, expected_sha)`).
3. Confirm `metadata["lifecycle_status"]` is one of `experimental` / `candidate` / `approved` (never `rejected`).
4. Confirm `metadata["feature_columns"]` ⊆ `FEATURE_COLUMNS` (12-column frozen schema) — no unknown features.
5. Confirm the artifact deserializes via `joblib.load` and exposes `predict`.
6. For shared-registry rows: `RegisteredModel.registration_status == "registered"`, `artifact_sha256` present, checksum matches the object at `artifact_key`.

**Nothing is auto-promoted:** every new registration is `lifecycle_status = experimental`, `is_active_inference = False`. Promotion to serving requires an explicit operator step (`promote_model_for_inference`), which is not wired into any API route yet (documented limitation L3).

---

## 4. Readiness checks to run before training Kinetic Hire

Run these read-only checks (no jobs created, no data modified):

1. **Confirm durable training is not accidentally enabled** for this manual path: `ML_DURABLE_TRAINING_ENABLED` controls the *async worker* path only; manual `retrain_suitability`/`train_segmentation_snapshot`/`train_ranking_experiment` are independent and callable regardless.
2. **Confirm registry root** is writable and points at the intended location: check `ML_MODEL_REGISTRY_DIR` or fall back to `PROJECT_ROOT/models/registry`.
3. **Confirm artifact storage backend**: if `ML_ARTIFACT_STORAGE_BACKEND=tigris`, confirm Read/Write Tigris credentials are present and the bucket is reachable; otherwise local filesystem is used.
4. **Suitability:** call `retraining.training_eligibility(build_training_dataset(session, workspace_id=<Kinetic Hire id>))` — expect `eligible == true` with ≥10 pairs, ≥2 job groups, ≥2 levels. Then `latest_successful_snapshot(registry_root, workspace_id=<id>)` and compare `dataset_fingerprint` against the current fingerprint (`suitability_fingerprints(dataset, workspace_id=<id>)`). Equal → blocked (unchanged).
5. **Ranking:** call `ranking.ranking_readiness(session, workspace_id=<id>)` — expect `feasible_now == true`.
6. **Segmentation:** call `segmentation.training_readiness(candidates, workspace_id=<id>)` — expect `eligible == true` with ≥12 usable candidates and ≥2 distinct profiles.
7. **Version collision:** confirm the next free version (`retraining.next_version(registry)` / `_next_segmentation_version(registry)`) is not already registered.

---

## 5. What is NOT part of manual training (do not invoke)

- **Do not** create/cancel/requeue `TrainingJob` rows via `/training/jobs` — that is the *durable async worker* path, separate from manual training.
- **Do not** run `alembic` migrations or touch production data.
- **Do not** invent a CLI command; the only documented CLI entry point is `python scripts/retrain_suitability.py --workspace-id <workspace_uuid>` (retraining.py:43), which is unchanged by this branch.
- **Do not** promote any produced model to inference; promotion is an explicit operator action not exposed via API yet.

---

## 6. Backward-compatibility confirmation

- TF-IDF + cosine similarity baseline (`MatchResult.tfidf_similarity`, `skill_coverage`, `hybrid_score`) is unchanged; `match_results` table untouched.
- Suitability model algorithm and scoring unchanged (`random_forest`, 12 frozen features `E0`, uncalibrated probabilities, `human_review_required = true`).
- Ranking and segmentation capabilities unmodified by this branch.
- Pinned active suitability version `0.1.1-exp` is unchanged; shared-registry discovery is additive and falls back to the local/Tigris pinned model (M1 fix).
- No model algorithms, scoring, or feature-schema changes.
