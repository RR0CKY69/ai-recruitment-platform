# ML Training and Evaluation Guide

## 1. Prerequisites

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows
pip install -e ".[dev,database]"
# optional semantic capability:
pip install -e ".[semantic]"
```

PostgreSQL must be reachable and `DATABASE_URL` configured (`.env`). Training reads only.

## 2. Verify the dataset

```bash
.\.venv\Scripts\python.exe -c "from ml_project.database import get_default_session_factory; from ml_project.feature_extraction import build_training_dataset; from ml_project.training_harness import dataset_fingerprint; s=get_default_session_factory()(); d=build_training_dataset(s); print(len(d.target), d.job_group.nunique(), dataset_fingerprint(d)); s.close()"
```

Expected for the corrected baseline: `69 8 33dbf93b10bab7894870fa93cf42bb8fa281a65ca147214eac72b7c9c2ef4707`.

Any different fingerprint means data changed; do not compare metrics across fingerprints.

## 3. Corrected baseline (Phase 2.2)

```bash
python scripts/run_phase22_corrected.py
```

Writes `reports/experiments/phase22_corrected_tfidf_20261126/` (never overwrites the
original Phase 2.2 results). Expected: RF macro-F1 ≈ 0.7456, balanced accuracy ≈ 0.7648.

## 4. Corrected ablation (Phase 2.3)

```bash
python scripts/run_phase23_ablation_corrected.py
```

Runs E0–E7 × {RandomForest, HistGradientBoosting} on identical folds. Writes
`reports/experiments/phase23_corrected_tfidf_20261126/`.
Interpretation guide: `docs/PHASE_2_3_CORRECTED_ABLATION_REPORT.md`.

## 5. Register a snapshot (Phase 2.4)

```bash
python scripts/register_corrected_snapshot.py
```

Refuses to overwrite existing versions. Verify afterwards:

```python
from ml_project.model_registry import ModelRegistry, ModelVersionID
m = ModelRegistry(); mid = ModelVersionID("suitability-rf", "0.1.1-exp")
m.verify_model_artifact(mid); m.load_registered_model(mid)
```

## 6. Capability checks

```bash
# readiness for all five capabilities (read-only, no server needed)
python -c "from ml_project.database import get_default_session_factory; from ml_project.capabilities.catalog import build_catalog; from ml_project.models import Workspace; from sqlalchemy import select; s=get_default_session_factory()(); w=s.scalar(select(Workspace).limit(1)); import json; print(json.dumps(build_catalog(s,w.id),indent=2,default=str)); s.close()"
```

## 7. Tests

```bash
# ML + API (fast, no external services)
python -m pytest tests/test_ai_capabilities.py tests/test_ai_matching_api.py tests/test_feature_extraction.py tests/test_model_registry.py tests/test_matching.py tests/test_matching_api.py tests/test_matching_baseline_unchanged.py tests/test_matching_signals.py tests/test_feature_ablation.py -q

# broad backend suite (PostgreSQL integration tests need TEST_DATABASE_URL)
python -m pytest tests -q --ignore=tests/postgres

# frontend
cd frontend && npm test -- --run
```

`tests/test_training_harness.py` writes scratch artifacts under `reports/experiments/_test*`;
run it from a temporary working directory if you must preserve local scratch folders.

## 8. Rules

- Never change validation methodology (GroupKFold by job UUID, seed 42) to improve metrics.
- Never train on a different fingerprint and compare results.
- Never overwrite `reports/phase22_preliminary_experiment.json` or
  `reports/phase23_feature_ablation.json`.
- Never promote a snapshot without independent validation evidence.
