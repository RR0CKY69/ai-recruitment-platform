from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_project.capabilities import semantic


def test_semantic_scores_normalizes_query_and_documents():
    def encoder(texts):
        return np.asarray([[3.0, 4.0], [0.0, 5.0], [0.0, 0.0]])

    assert semantic.semantic_scores("job", ["profile", "empty"], encoder=encoder) == [
        0.8,
        0.0,
    ]


def test_compare_returns_both_rankings_and_metrics():
    frame = pd.DataFrame(
        [
            {"candidate_id": "a", "current_title": "Python", "summary": "", "skills": "python"},
            {"candidate_id": "b", "current_title": "Design", "summary": "", "skills": "figma"},
        ]
    )

    def encoder(texts):
        return np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    result = semantic.compare_with_tfidf("Python", frame, encoder=encoder)

    assert result["semantic_ranking"] == ["a", "b"]
    assert result["pairs"][0]["semantic_rank"] == 1
    assert result["inference_latency_ms"] >= 0
    assert result["evaluation_status"] in {
        "not_evaluated",
        "invalid_report",
        "fingerprint_mismatch",
    }


def test_comparison_candidate_bound_is_enforced():
    frame = pd.DataFrame(
        [{"candidate_id": str(index), "summary": ""} for index in range(101)]
    )
    with pytest.raises(ValueError, match="limited"):
        semantic.compare_with_tfidf("job", frame, encoder=lambda texts: np.ones((len(texts), 2)))


def test_evaluation_report_fingerprint_mismatch_is_not_evaluated(tmp_path, monkeypatch):
    labels = tmp_path / "labels.csv"
    labels.write_text("job_id,candidate_id,relevance_label\n", encoding="utf-8")
    report = tmp_path / "semantic.json"
    report.write_text(
        json.dumps(
            {
                "model_name": semantic.DEFAULT_MODEL,
                "model_version": semantic.DEFAULT_MODEL,
                "dataset_fingerprint": "wrong",
                "metrics": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(semantic, "EVALUATION_DATASET", labels)
    monkeypatch.setattr(semantic, "EVALUATION_REPORT", report)
    semantic.evaluation_report.cache_clear()

    assert semantic.evaluation_report()["status"] == "fingerprint_mismatch"
    semantic.evaluation_report.cache_clear()
