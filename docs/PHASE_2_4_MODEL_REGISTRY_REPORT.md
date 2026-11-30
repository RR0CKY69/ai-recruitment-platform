# ML Phase 2.4 — Model Registry Report

**Date:** 2026-11-26
**Scope:** Local filesystem-based registry for experimental models: versioning, metadata persistence, artifact integrity, controlled loading, and explicit lifecycle. Experimental only — no model was deployed, activated, or integrated into production matching; no API/frontend changes; no dependencies added; no database migration.

---

## 1. Architecture and directory structure

New module: **`src/ml_project/model_registry.py`** (no CLI additions — the existing CLI surface was left untouched to avoid unnecessary refactoring).

```
models/registry/                  # gitignored experimental store (outside production model paths)
├── metadata/
│   └── <model_name>__<version>.json
└── artifacts/
    └── <model_name>__<version>.joblib
```

Pre-implementation inspection: `.gitignore` and existing conventions checked; `models/` had no existing registry content; Phase 2.2/2.3 experiment artifacts (JSON only) live under `reports/experiments/` and are untouched. Nothing existing was overwritten.

Key classes/functions:

| Symbol | Purpose |
| --- | --- |
| `ModelVersionID` | Validated identity `<model_name>/<version>` (regex-checked; path-traversal-hostile) with `metadata_id` = `<model_name>__<version>` |
| `ModelRegistry` | `register_model`, `list_models`, `get_model_metadata`, `update_model_status`, `verify_model_artifact`, `load_registered_model` |
| `RegistryError` | All failure modes surface as typed errors |
| `create_experimental_snapshot(...)` | Explicit minimal workflow: fit estimator on the complete dataset, serialize via joblib, register as experimental |
| `VALID_TRANSITIONS` / `LIFECYCLE_STATUSES` | Lifecycle rule table |

Metadata and serialized estimators are stored **separately** (JSON in `metadata/`, joblib bytes in `artifacts/`). Reuses existing `joblib` (already a project dependency) and the Phase 2.2/2.3 harness constants (`MODEL_FACTORIES`, `validate_feature_subset`, `dataset_fingerprint`).

---

## 2. Registry metadata schema

Each version's JSON record contains (complete field list, as required):

| Field | Content |
| --- | --- |
| `model_version_id` | `<model_name>__<version>` (unique; duplicate registration rejected) |
| `model_name` / `version` | identity components |
| `algorithm` | must be a known harness algorithm (`random_forest`, `hist_gradient_boosting`) |
| `experiment_id` | E0–E7 reference (e.g. `E0_baseline_all_features`) |
| `dataset_fingerprint` | SHA-256 from `training_harness.dataset_fingerprint` |
| `feature_schema_version` | `"2.1"` |
| `feature_columns` | exact **ordered** feature columns |
| `excluded_features` | complement of the subset within the frozen schema |
| `random_seed` | training seed |
| `hyperparameters` | explicit overrides + provenance of defaults |
| `validation_strategy` / `fold_count` | e.g. `"GroupKFold grouped by job UUID (5 folds)"`, 5 |
| `metrics` | `macro_f1`, `balanced_accuracy`, per-class precision/recall/F1 |
| `trained_at_utc` | UTC training timestamp |
| `artifact` | `{path, sha256}` of the joblib artifact (relative to registry root) |
| `lifecycle_status` / `status_history` | current state + full transition history with UTC timestamps and notes |
| `snapshot_methodology` | explicit statement that the snapshot was fitted on the complete training dataset and that this is NOT independent validation |
| `registered_at_utc` / `registry_version` | provenance |

This is sufficient to identify exactly which experiment and feature configuration produced the artifact.

---

## 3. Model versioning approach

- Identity = `(model_name, version)`; the first registered version is `suitability-rf__0.1.0-exp`.
- Re-registering an existing ID raises; new IDs are additive — no version is ever mutated out of existence.
- Metric JSON files from `reports/experiments/` are **not** treated as estimators: the registry stores its own joblib artifact, produced only through the explicit snapshot workflow.

## 4. Lifecycle rules

States: `experimental → candidate → approved | rejected`; `candidate` may return to `experimental`; `rejected` is terminal.

| From | Allowed to |
| --- | --- |
| experimental | candidate, rejected |
| candidate | approved, rejected, experimental |
| approved | rejected |
| rejected | — (terminal) |

- New registrations default to `experimental` and that initial state is the first entry in `status_history`.
- Invalid transitions (e.g. `experimental → approved`, any transition out of `rejected`, unknown statuses, same-status "changes") raise with the allowed set in the message.
- **No automatic approval exists; approval is always an explicit `update_model_status` call, and approving never touches deployment, matching, or production paths.**

## 5. Artifact integrity and loading safeguards

`load_registered_model` performs, in order:

1. **Metadata existence check** — unregistered IDs (including rogue files dropped into `artifacts/`) are rejected before any file read.
2. **Artifact existence check** — missing files rejected.
3. **SHA-256 verification** — recomputed file hash must equal the hash recorded at registration; tampered/corrupted files rejected.
4. **Feature-schema validation** — registered columns must all belong to the current frozen `FEATURE_COLUMNS`; a caller may additionally require an exact column list (`expected_feature_columns`), and mismatches are rejected.
5. **Estimator sanity** — loaded object must expose `predict`; anything else rejected.

Only artifacts created and registered by this registry can be loaded; arbitrary user-supplied serialized files are unsupported by construction.

## 6. Experimental snapshot methodology

`create_experimental_snapshot` is the single sanctioned path to a fitted artifact:

- Fits the selected harness model configuration (algorithm + seed + explicit hyperparameters) on the **complete current training dataset** (all eligible rows — the deployment-shaped artifact), preserving the exact ordered feature subset (defaults to E0's full 12-feature schema; subsets must validate).
- Registers the artifact as `experimental` with metadata recording `snapshot_fitted_on: "complete current training dataset"`, `independent_validation: false`, and the explicit warning that fitting on all available data is **not** independent validation; CV metrics (from the Phase 2.2/2.3 artifacts) are stored alongside but are not claims about the snapshot itself.
- **Reproducibility verified by test**: identical dataset + seed + parameters produce byte-identical artifacts (equal SHA-256) and identical predictions.

### Initial experimental model registered (live run)

```
model_version_id:  suitability-rf__0.1.0-exp
algorithm:         random_forest (seed 42, n_estimators=200)
experiment_id:     E0_baseline_all_features (all 12 features)
dataset:           69 rows / 8 jobs / 42-14-13
dataset fingerprint: 0e4ffe44fb04f79497acaff3c73c008edec97c675e8183004380ba78f0dccf4a
  → IDENTICAL to the Phase 2.3 fingerprint; no fingerprint drift, nothing substituted
artifact sha256:   27deaec5f41bf0fc3423d355cfbf3cd93cb493350a88cd12b1c8c5c89cc8278f
lifecycle:         experimental (never approved)
CV metrics recorded (from Phase 2.2/2.3): macro-F1 0.712, balanced accuracy 0.731
```

HistGradientBoosting remains available as the comparison arm via `MODEL_FACTORIES`; no HistGB snapshot was registered (Phase 2.3 showed RF clearly ahead at this scale).

## 7. Test results

`tests/test_model_registry.py` — **21 passed**:

1. `test_register_and_retrieve_metadata` — registration + metadata persistence/retrieval
2. `test_unique_version_ids_enforced` — duplicate registration rejected
3. `test_invalid_model_version_ids` — path-hostile IDs rejected
4. `test_unknown_algorithm_rejected`
5. `test_artifact_hash_recorded_and_verified` — recorded SHA-256 matches recomputed file hash
6. `test_corrupted_artifact_rejected` — tampered bytes rejected at verify and load
7. `test_missing_artifact_rejected`
8. `test_metadata_only_registration_has_no_artifact` — metadata-only versions handled honestly
9. `test_feature_schema_compatibility` — matching expectation loads; mismatch rejected
10. `test_feature_subset_preserved_in_metadata` — subset + excluded complement recorded
11. `test_out_of_schema_feature_columns_rejected`
12. `test_lifecycle_transitions_and_history` — experimental→candidate→approved with full timestamped history
13. `test_invalid_lifecycle_transitions_rejected` — experimental→approved, rejected→candidate (terminal), unknown status, same-status all rejected
14. `test_list_models`
15. `test_snapshot_reproducibility` — byte-identical artifacts + identical predictions
16. `test_snapshot_records_methodology_and_experimental_status`
17. `test_snapshot_preserves_feature_subset` — subset-trained estimator has the right feature count
18. `test_no_database_writes_during_registry_operations` — register/status/verify/load leave the DB untouched
19. `test_registry_never_writes_production_paths` — artifacts confined to `models/registry/`; production dirs empty
20. `test_load_rejects_arbitrary_unregistered_files` — rogue joblib file not loadable
21. `test_lifecycle_statuses_constant`

Re-run of related suites: `test_training_harness.py` (13) + `test_feature_ablation.py` (9) + `test_feature_extraction.py` (13) — **combined: 56 passed, 0 failed**.

## 8. Known limitations

- **Local filesystem only** — no concurrency control, no remote storage, no signing beyond SHA-256; suitable for a single-operator experimental workflow.
- **No DB integration** — by design; the registry is deliberately decoupled from PostgreSQL (spec restriction).
- **No automated promotion** — `experimental → candidate → approved` is entirely manual; there is no metric-based auto-promotion (and none is wanted).
- **Approval is inert** — an `approved` status confers no runtime effect; production activation is out of scope (Phase 2.5 decision).
- **Snapshot ≠ validation** — the registered snapshot is fitted on all data; its recorded CV metrics describe the *procedure*, not that artifact's out-of-sample performance.
- **`hyperparameters.defaults_from`** is provenance text, not enforcement — explicit overrides are recorded separately.

## 9. Explicit scope statement

**No model was deployed, activated, integrated into the matching API, or made recruiter-facing. The TF-IDF production matching system is unchanged. No database migration, no new dependency, no probability calibration, no monitoring, no automated approval. Phase 2.5 not started.**
