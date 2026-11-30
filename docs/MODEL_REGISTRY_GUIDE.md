# Apex Recruit — Model Registry Guide

The registry lives at `models/registry/` (git-ignored) and stores two kinds of files:

```
models/registry/
  metadata/<model_name>__<version>.json    provenance + metrics + lifecycle
  artifacts/<model_name>__<version>.joblib serialized fitted estimator
```

## 1. Integrity model

- Artifact SHA-256 is computed at registration and re-verified on **every** load.
- Feature columns must be a subset of the frozen 12-feature schema and are compared
  against the caller's expectation before inference.
- Missing, corrupted, or unknown-schema artifacts are rejected with `RegistryError`.
- Only artifacts written through `register_model`/`create_experimental_snapshot` load.

## 2. Lifecycle

```
experimental ──► candidate ──► approved
      │              │            │
      └──────────────┴────────────┴──► rejected (terminal)
```

Transitions are explicit, recorded with UTC timestamps in `status_history`, and never
automatic. **Registration never approves. Approval never deploys.**

## 3. Snapshots

| Snapshot | Dataset fingerprint | Macro-F1 | Lifecycle | Notes |
| --- | --- | --- | --- | --- |
| `suitability-rf__0.1.0-exp` | `0e4ffe44…dccf4a` | 0.712 | experimental | historical, pair-local TF-IDF — **preserved, do not modify** |
| `suitability-rf__0.1.1-exp` | `33dbf93b…2ef4707` | 0.7456 | experimental | corrected per-job TF-IDF corpus |

`suitability-rf__0.1.1-exp` metadata records: algorithm, seed, hyperparameters,
12-feature schema, GroupKFold(5) by job UUID, fold metrics, per-class metrics, artifact
SHA-256, fitted row/job counts, and `independent_validation: false`.

Both snapshots are experimental. 0.1.0 is stale relative to current extraction but
remains loadable because the feature schema is unchanged.

## 4. Using a snapshot

```python
from ml_project.model_registry import ModelRegistry, ModelVersionID

registry = ModelRegistry()
mid = ModelVersionID("suitability-rf", "0.1.1-exp")
registry.verify_model_artifact(mid)              # SHA-256 check
estimator, metadata = registry.load_registered_model(mid)
```

Runtime code should prefer `ml_project.capabilities.suitability`, which adds caching,
pool-based feature extraction, and the governance payload.

## 5. Adding a snapshot

1. Run the corrected baseline (`scripts/run_phase22_corrected.py`) and confirm the
   dataset fingerprint.
2. Register with a **new** version (`scripts/register_corrected_snapshot.py` pattern).
3. Verify: `verify_model_artifact` + `load_registered_model`.
4. Never edit metadata JSON by hand; never overwrite an existing version.
5. Promotion to `candidate` requires independent validation evidence — not CV metrics
   measured on the same 8 job groups.
