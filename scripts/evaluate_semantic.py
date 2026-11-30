"""Evaluate the provisioned semantic model against human relevance labels.

This is an explicit operator action.  It reads existing labels and writes only
the semantic evaluation report; it does not modify labels, datasets, or model
artifacts.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ml_project.capabilities import semantic
from ml_project.evaluation import evaluate_job_ranking


def evaluate(data_dir: Path, report_path: Path) -> dict[str, object]:
    readiness = semantic.status()
    if not readiness["model_weights_available"]:
        raise RuntimeError(
            "Semantic weights are not provisioned. Run scripts/provision_semantic_model.py first."
        )
    jobs = pd.read_csv(data_dir / "jobs.csv")
    candidates = pd.read_csv(data_dir / "candidates.csv")
    labels_path = data_dir / "ml" / "canonical_evaluation_labels.csv"
    labels = pd.read_csv(labels_path)
    encoder = semantic._default_encoder()
    rows: list[dict[str, object]] = []
    for _, job in jobs.iterrows():
        job_id = str(job["job_id"])
        job_labels = labels.loc[labels["job_id"].astype(str) == job_id].copy()
        candidate_ids = set(job_labels["candidate_id"].astype(str))
        pool = candidates.loc[candidates["candidate_id"].astype(str).isin(candidate_ids)].copy()
        if pool.empty:
            continue
        comparison = semantic.compare_with_tfidf(
            str(job["description"]), pool, encoder=encoder
        )
        label_map = dict(
            zip(
                job_labels["candidate_id"].astype(str),
                job_labels["relevance_label"],
                strict=True,
            )
        )
        semantic_ids = comparison["semantic_ranking"]
        tfidf_ids = [
            row["candidate_id"]
            for row in sorted(
                comparison["pairs"],
                key=lambda item: (-item["tfidf_similarity"], item["candidate_id"]),
            )
        ]
        semantic_eval = evaluate_job_ranking(
            semantic_ids,
            pd.DataFrame(
                [
                    {"candidate_id": candidate_id, "relevance_label": label_map[candidate_id]}
                    for candidate_id in semantic_ids
                ]
            ),
        )
        tfidf_eval = evaluate_job_ranking(
            tfidf_ids,
            pd.DataFrame(
                [
                    {"candidate_id": candidate_id, "relevance_label": label_map[candidate_id]}
                    for candidate_id in tfidf_ids
                ]
            ),
        )
        score_frame = pd.DataFrame(comparison["pairs"])
        score_frame["relevance_label"] = score_frame["candidate_id"].map(label_map)
        rows.append(
            {
                "job_id": job_id,
                "sample_count": len(pool),
                "spearman_correlation": score_frame["semantic_similarity"].corr(
                    score_frame["relevance_label"], method="spearman"
                ),
                "ndcg_at_5": semantic_eval["ndcg_at_5"],
                "precision_at_5": semantic_eval["precision_at_5"],
                "tfidf_ndcg_at_5": tfidf_eval["ndcg_at_5"],
                "ranking_lift_ndcg_at_5": semantic_eval["ndcg_at_5"]
                - tfidf_eval["ndcg_at_5"],
            }
        )
    report: dict[str, object] = {
        "model_name": semantic.DEFAULT_MODEL,
        "model_version": semantic.DEFAULT_MODEL,
        "dataset_fingerprint": semantic.evaluation_dataset_fingerprint(),
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": sum(int(row["sample_count"]) for row in rows),
        "job_group_count": len(rows),
        "job_grouped": True,
        "metrics": rows,
        "limitations": [
            "Evaluation uses job-grouped reporting and does not train a model.",
            "Semantic matching remains an additional research signal; TF-IDF remains production.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "reports" / "semantic_evaluation.json",
    )
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.report)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
