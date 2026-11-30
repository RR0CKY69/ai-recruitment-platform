"""Capability 4 — semantic resume matching (sentence-transformers boundary).

The embedding dependency is optional (``pip install -e ".[semantic]"``). When
it is absent, this module reports an explicit unavailable status instead of
silently substituting another metric. TF-IDF remains the production baseline
and is never replaced. A comparison harness is provided so an embedding model
can be measured against TF-IDF as soon as one is installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.config import PROJECT_ROOT
from ml_project.matching import match_candidates

CAPABILITY_KEY = "semantic_matching"
PROVIDER_MODULE = "sentence_transformers"
DEFAULT_MODEL = os.environ.get(
    "SEMANTIC_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
INSTALL_HINT = 'pip install -e ".[semantic]"'
PROVISIONING_SCRIPT = "python scripts/provision_semantic_model.py"
EVALUATION_REPORT = Path(
    os.environ.get(
        "SEMANTIC_EVALUATION_REPORT",
        str(PROJECT_ROOT / "reports" / "semantic_evaluation.json"),
    )
)
MAX_COMPARISON_CANDIDATES = 100
EVALUATION_DATASET = PROJECT_ROOT / "data" / "ml" / "canonical_evaluation_labels.csv"

Encoder = Callable[[Sequence[str]], np.ndarray]


@lru_cache(maxsize=1)
def provider_available() -> bool:
    return importlib.util.find_spec(PROVIDER_MODULE) is not None


def _local_model_snapshots() -> list[Path]:
    model_path = Path(DEFAULT_MODEL)
    if model_path.is_dir():
        return [model_path]
    repo_cache_name = "models--" + DEFAULT_MODEL.replace("/", "--")
    roots = [
        Path(value) / "hub"
        for value in (
            os.environ.get("HF_HOME"),
            os.environ.get("HUGGINGFACE_HUB_CACHE"),
            os.environ.get("TRANSFORMERS_CACHE"),
        )
        if value
    ]
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    snapshots: list[Path] = []
    for root in dict.fromkeys(roots):
        snapshots.extend((root / repo_cache_name / "snapshots").glob("*"))
    return snapshots


@lru_cache(maxsize=1)
def model_weights_available() -> tuple[bool, str | None]:
    """Check local model provisioning without importing or loading weights."""
    if not provider_available():
        return False, f"'{PROVIDER_MODULE}' is not installed"
    for snapshot in _local_model_snapshots():
        required = (
            snapshot / "config.json",
            snapshot / "modules.json",
        )
        if all(path.is_file() for path in required):
            return True, None
    return False, f"model weights for {DEFAULT_MODEL!r} are not provisioned locally"


def invalidate_model_provisioning_cache() -> None:
    """Refresh the non-loading provisioning check after an operator provisions weights."""
    provider_available.cache_clear()
    model_weights_available.cache_clear()
    evaluation_report.cache_clear()


@lru_cache(maxsize=1)
def _default_encoder() -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as error:  # pragma: no cover - dependency absent in CI
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"'{PROVIDER_MODULE}' is not installed; run {INSTALL_HINT}",
        ) from error
    model = SentenceTransformer(DEFAULT_MODEL, local_files_only=True)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(model.encode(list(texts), normalize_embeddings=True))

    return encode


def evaluation_dataset_fingerprint() -> str | None:
    if not EVALUATION_DATASET.is_file():
        return None
    return hashlib.sha256(EVALUATION_DATASET.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def evaluation_report() -> dict[str, Any]:
    """Return a validated report state without loading an embedding model."""
    if not EVALUATION_REPORT.is_file():
        return {"status": "not_evaluated", "report_path": str(EVALUATION_REPORT)}
    try:
        report = json.loads(EVALUATION_REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "invalid_report", "report_path": str(EVALUATION_REPORT)}
    required = {"model_name", "model_version", "dataset_fingerprint", "metrics"}
    if not required.issubset(report):
        return {"status": "invalid_report", "report_path": str(EVALUATION_REPORT)}
    if report["model_name"] != DEFAULT_MODEL or report["model_version"] != DEFAULT_MODEL:
        return {"status": "model_mismatch", "report_path": str(EVALUATION_REPORT)}
    current_fingerprint = evaluation_dataset_fingerprint()
    if current_fingerprint is None or report["dataset_fingerprint"] != current_fingerprint:
        return {
            "status": "fingerprint_mismatch",
            "report_path": str(EVALUATION_REPORT),
            "dataset_fingerprint": report["dataset_fingerprint"],
            "current_dataset_fingerprint": current_fingerprint,
        }
    return {"status": "evaluated", "report_path": str(EVALUATION_REPORT), **report}


def status() -> dict[str, Any]:
    dependency_available = provider_available()
    weights_available, weights_error = model_weights_available()
    model_available = dependency_available and weights_available
    report = evaluation_report()
    return {
        "capability": CAPABILITY_KEY,
        "state": (
            "unavailable_dependency"
            if not dependency_available
            else "unavailable_model"
            if not weights_available
            else "experimental"
        ),
        "provider_module": PROVIDER_MODULE,
        "model_name": DEFAULT_MODEL,
        "dependency_available": dependency_available,
        "model_weights_available": weights_available,
        "available": model_available,
        "evaluation_status": report["status"],
        "evaluated": report["status"] == "evaluated",
        "evaluation_report": report,
        "baseline": "tfidf-cosine (unchanged, remains production matching)",
        "install_hint": None if dependency_available else INSTALL_HINT,
        "weights_error": weights_error,
        "provisioning_instructions": PROVISIONING_SCRIPT,
        "resource_note": (
            "all-MiniLM-L6-v2 is ~90 MB and CPU-friendly; larger models need GPU "
            "and add latency to every matching run. " + PROVISIONING_SCRIPT
        ),
    }


def semantic_scores(
    query: str,
    documents: Sequence[str],
    *,
    encoder: Encoder | None = None,
) -> list[float]:
    """Cosine similarity of one query against documents (embeddings required)."""
    if not documents:
        return []
    encode = encoder or _default_encoder()
    matrix = np.asarray(encode([query, *documents]), dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(documents) + 1:
        raise ValueError("encoder must return one vector per input text")
    query_vector, doc_matrix = matrix[0], matrix[1:]
    query_norm = np.linalg.norm(query_vector)
    if query_norm:
        query_vector = query_vector / query_norm
    norms = np.linalg.norm(doc_matrix, axis=1)
    norms[norms == 0] = 1.0
    return [float(value) for value in (doc_matrix @ query_vector) / norms]


def compare_with_tfidf(
    job_text: str,
    candidates_frame: pd.DataFrame,
    *,
    encoder: Encoder | None = None,
) -> dict[str, Any]:
    """Measure semantic vs TF-IDF agreement for one job pool.

    Both signals are computed independently over the same explicitly assigned
    candidates. The TF-IDF path calls the unchanged production matcher.
    """
    if len(candidates_frame) > MAX_COMPARISON_CANDIDATES:
        raise ValueError(
            f"semantic comparison is limited to {MAX_COMPARISON_CANDIDATES} candidates"
        )
    tfidf = match_candidates(job_text, candidates_frame)
    tfidf_by_id = {
        str(row["candidate_id"]): float(row["similarity_score"])
        for _, row in tfidf.iterrows()
    }

    documents = [
        " ".join(
            str(value or "")
            for value in (
                row.get("current_title", ""),
                row.get("summary", ""),
                row.get("skills", ""),
            )
        ).strip()
        for _, row in candidates_frame.iterrows()
    ]
    started = time.perf_counter()
    try:
        semantic_values = semantic_scores(job_text, documents, encoder=encoder)
    except CapabilityUnavailable as error:
        return {
            "capability": CAPABILITY_KEY,
            "state": "unavailable_dependency",
            "reason": error.reason,
            "install_hint": INSTALL_HINT,
            "evaluation_status": status()["evaluation_status"],
            "limitations": ["Semantic weights are unavailable; TF-IDF is shown only as the production baseline."],
            "tfidf_ranking": sorted(
                (
                    {"candidate_id": cid, "tfidf_similarity": value}
                    for cid, value in tfidf_by_id.items()
                ),
                key=lambda item: -item["tfidf_similarity"],
            ),
        }

    latency_ms = (time.perf_counter() - started) * 1000
    rows = []
    for (_, candidate_row), similarity in zip(candidates_frame.iterrows(), semantic_values, strict=True):
        candidate_id = str(candidate_row["candidate_id"])
        rows.append(
            {
                "candidate_id": candidate_id,
                "tfidf_similarity": tfidf_by_id.get(candidate_id, 0.0),
                "semantic_similarity": similarity,
            }
        )
    if not rows:
        return {
            "capability": CAPABILITY_KEY,
            "state": "experimental",
            "model_name": DEFAULT_MODEL,
            "n_candidates": 0,
            "pearson_correlation": None,
            "semantic_ranking": [],
            "ranking_overlap_at_5": 0.0,
            "inference_latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "evaluation_status": status()["evaluation_status"],
            "pairs": [],
            "warnings": ["No assigned candidates were available for comparison."],
            "limitations": [
                "Semantic matching is experimental and does not replace the TF-IDF production baseline."
            ],
        }
    tfidf_order = sorted(
        rows, key=lambda item: (-item["tfidf_similarity"], item["candidate_id"])
    )
    semantic_order = sorted(
        rows, key=lambda item: (-item["semantic_similarity"], item["candidate_id"])
    )
    tfidf_ids = [row["candidate_id"] for row in tfidf_order]
    semantic_ids = [row["candidate_id"] for row in semantic_order]
    top_k = min(5, len(rows))
    overlap = (
        len(set(tfidf_ids[:top_k]).intersection(semantic_ids[:top_k])) / top_k
        if top_k
        else 0.0
    )
    for rank, candidate_id in enumerate(tfidf_ids, start=1):
        next(row for row in rows if row["candidate_id"] == candidate_id)["tfidf_rank"] = rank
    for rank, candidate_id in enumerate(semantic_ids, start=1):
        next(row for row in rows if row["candidate_id"] == candidate_id)["semantic_rank"] = rank
    series = pd.DataFrame(rows)
    correlation = float(series["tfidf_similarity"].corr(series["semantic_similarity"]))
    return {
        "capability": CAPABILITY_KEY,
        "state": "experimental",
        "model_name": DEFAULT_MODEL,
        "n_candidates": len(rows),
        "pearson_correlation": None if pd.isna(correlation) else correlation,
        "semantic_ranking": semantic_ids,
        "ranking_overlap_at_5": overlap,
        "inference_latency_ms": round(latency_ms, 3),
        "evaluation_status": status()["evaluation_status"],
        "pairs": rows,
        "warnings": [
            "Semantic similarity is an additional evidence signal, not a replacement for TF-IDF.",
            "Correlation with TF-IDF measures agreement, not correctness.",
            "Inference latency is measured for this request and is not a quality metric.",
        ],
        "limitations": [
            "Semantic matching is experimental and does not replace the TF-IDF production baseline.",
            "Human relevance evaluation is separate from similarity agreement.",
        ],
    }
