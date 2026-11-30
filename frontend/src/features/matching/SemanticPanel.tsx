import type { SemanticCompareResponse, SemanticStatusResponse } from './aiApi'

export default function SemanticPanel({
  status,
  comparison,
  pending,
  onCompare,
  onRefresh,
}: {
  status: SemanticStatusResponse
  comparison: SemanticCompareResponse | null
  pending: boolean
  onCompare: () => void
  onRefresh: () => void
}) {
  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Semantic matching">
      <h3 className="text-sm font-semibold text-slate-100">Semantic matching research signal</h3>
      <p className="mt-1 text-xs text-slate-400">
        Semantic matching is an additional research signal. TF-IDF remains the production matching baseline.
      </p>
      <div className="mt-3 grid gap-2 text-xs text-slate-300 sm:grid-cols-3">
        <span>Dependency: <strong>{status.dependency_available ? 'available' : 'missing'}</strong></span>
        <span>Weights: <strong>{status.model_weights_available ? 'provisioned' : 'not provisioned'}</strong></span>
        <span>Evaluation: <strong>{status.evaluation_status}</strong></span>
      </div>
      {!status.model_weights_available && (
        <p className="mt-2 text-xs text-amber-200">
          Provision weights explicitly with <code>python scripts/provision_semantic_model.py</code>. API requests never download weights.
        </p>
      )}
      {status.evaluation_status !== 'evaluated' && (
        <p className="mt-2 text-xs text-slate-400">
          No valid matching evaluation report is active for this exact model and dataset fingerprint.
        </p>
      )}
      <div className="mt-3 flex flex-wrap gap-2">
        <button className="button-secondary" type="button" onClick={onRefresh}>Refresh readiness</button>
        <button
          className="button-secondary"
          type="button"
          disabled={!status.available || pending}
          onClick={onCompare}
        >
          {pending ? 'Comparing…' : 'Compare semantic signal'}
        </button>
      </div>
      {comparison && (
        <div className="mt-3 overflow-x-auto">
          <div className="mb-2 text-xs text-slate-400">
            Pearson correlation: {comparison.pearson_correlation == null ? '—' : comparison.pearson_correlation.toFixed(3)}
            {' · '}Top-5 overlap: {comparison.ranking_overlap_at_5 == null ? '—' : `${(comparison.ranking_overlap_at_5 * 100).toFixed(0)}%`}
            {' · '}Inference: {comparison.inference_latency_ms == null ? '—' : `${comparison.inference_latency_ms.toFixed(1)} ms`}
          </div>
          <table className="table-shell min-w-full">
            <thead><tr><th>Candidate</th><th>TF-IDF</th><th>Semantic</th><th>Semantic rank</th></tr></thead>
            <tbody>
              {comparison.pairs.map(pair => (
                <tr key={pair.candidate_id}>
                  <td>{pair.candidate_id}</td>
                  <td>{pair.tfidf_similarity.toFixed(3)}</td>
                  <td>{pair.semantic_similarity.toFixed(3)}</td>
                  <td>{pair.semantic_rank ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
