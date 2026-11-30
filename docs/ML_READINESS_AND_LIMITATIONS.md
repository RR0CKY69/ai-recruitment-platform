# ML Readiness and Limitations

**Date:** 2026-11-26 · **Dataset fingerprint:** `33dbf93b…2ef4707` · **Rows:** 69 pairs / 8 job groups

Measured results are separated from interpretation throughout. Nothing here is a
production-readiness claim.

---

## 1. Readiness matrix

| Capability | Data | Model | Evaluation | Integration | Production |
| --- | --- | --- | --- | --- | --- |
| Suitability | marginal (69/8) | trained (RF) | 5-fold GroupKFold | experimental endpoint | not approved |
| Ranking | insufficient (folds 1–2 jobs) | none | harness ready | readiness + heuristic | not trained |
| Segmentation | sufficient for descriptive use (22 candidates) | K-Means, on demand | silhouette only | experimental endpoint | not approved |
| Semantic | no labels | dependency missing | comparison harness | status only | unavailable |
| Time-to-hire | no fill events | none | contract only | readiness only | blocked |

## 2. Measured evidence

- Corrected baseline: RF macro-F1 0.7456 ± 0.1055, balanced accuracy 0.7648 ± 0.1225;
  HistGB macro-F1 0.5516 ± 0.1158.
- Out-of-fold confusion (RF, true 0/1/2): `[[35,6,1],[4,10,0],[1,3,9]]` — 54/69 correct.
- Corrected ablation: all 12 features best (0.7456); skill group marginal +0.155;
  TF-IDF marginal +0.063; experience/location weak alone.
- Segmentation: k=2, silhouette 0.345 on 22 candidates.
- Data gate for deployment (≥20 jobs / ≥300 pairs / ≥50 per class): **not met**.

## 3. Known limitations and biases

1. **Sample size.** 8 job groups cannot support stable per-class estimates. Class 1 has 14
   examples; its F1 standard deviation is ~0.19.
2. **Single seed.** No seed-variance study; fold spread is reported instead.
3. **Uncalibrated probabilities.** `predict_proba` is raw forest frequency, not a
   probability of being hired. No calibration set exists.
4. **Label subjectivity.** Relevance labels are individual recruiter judgments; agreement
   between reviewers is not measured yet.
5. **Coverage bias.** The dataset reflects the jobs and candidates one workspace chose to
   review; it is not a random sample of the labour market.
6. **Feature proxies.** `location_compatibility_code` compares literal locations and
   `title_similarity` compares titles. They are job-related, but any location-derived
   signal can correlate with protected characteristics; neither is used to infer them, and
   neither should be interpreted as a candidate-quality measure.
7. **No temporal validation.** All pairs are effectively from one collection period, so
   drift is unmeasured.
8. **Segmentation instability.** K-Means partitions depend on k and sample; segments are
   descriptive and must not be read as candidate tiers.

## 4. Human oversight requirements

- Every model output is decision support; recruiters make all decisions.
- The API marks `human_review_required: true`; the UI prints the same.
- No capability ranks candidates as "reject"; no capability filters candidates out.
- Suitability output never replaces the evaluation workflow or the shortlist decision.

## 5. What would change the assessment

| Capability | Unblock condition |
| --- | --- |
| Suitability → candidate | ≥20 jobs, ≥300 pairs, ≥50/class, independent holdout + calibration |
| Ranking | ≥20 job groups with ≥3 graded candidates each and multi-level labels per job |
| Semantic | install `[semantic]`, collect labels for semantic-only comparison |
| Time-to-hire | ≥30 jobs with immutable open/fill timestamps over several months |
| Segmentation | larger candidate pool before any segment is used operationally |
