import { useQuery } from '@tanstack/react-query'
import {
  BrainCircuit, Layers3, ListFilter, ShieldAlert,
} from 'lucide-react'
import { useAuth } from '../features/auth/AuthContext'
import { ErrorState, LoadingState, StatusBadge } from '../components/shared/Primitives'
import ApplicationShell from '../components/layout/ApplicationShell'
import { fetchModelExperiments } from '../features/ml-models/api'
import type { ModelExperiment, ModelExperimentAlgorithm } from '../features/ml-models/api'

const capabilityIcons: Record<string, typeof BrainCircuit> = {
  suitability: BrainCircuit,
  ranking: ListFilter,
  segmentation: Layers3,
}

export default function MLModelsPage() {
  const { selectedWorkspace } = useAuth()
  const wsId = selectedWorkspace?.workspace_id

  const experimentsQ = useQuery({
    queryKey: ['ml-experiments', wsId],
    queryFn: () => fetchModelExperiments(wsId!),
    enabled: !!wsId,
    staleTime: 30_000,
  })

  if (!wsId) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell"><p className="text-slate-300">Select a workspace.</p></div>
        </main>
      </ApplicationShell>
    )
  }

  if (experimentsQ.isLoading) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell"><LoadingState label="Loading ML experiment results…" /></div>
        </main>
      </ApplicationShell>
    )
  }

  if (experimentsQ.isError) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell"><ErrorState title="Unable to load ML model experiments" description="Please refresh the page and try again." /></div>
        </main>
      </ApplicationShell>
    )
  }

  const data = experimentsQ.data
  if (!data) return null
  const isKineticHire = data.available && data.experiments.length > 0

  return (
    <ApplicationShell>
      <main className="min-w-0 flex-1 p-4 md:p-6">
        <div className="page-shell ml-models-page">
          <header className="ml-models-header">
            <div>
              <p className="ml-models-kicker">ML Models</p>
              <h1 className="ml-models-title">Trained Model Experiments</h1>
              <p className="ml-models-subtitle">
                Verified experiment metrics for the Kinetic Hire workspace. All models are experimental snapshots — not deployed to production serving.
              </p>
            </div>
            {!isKineticHire && <StatusBadge label="Not available for this workspace" tone="neutral" />}
          </header>

          {!isKineticHire && (
            <section className="ml-models-unavailable">
              <ShieldAlert size={24} aria-hidden="true" />
              <h2>No ML experiment results</h2>
              <p>
                This workspace does not have recorded ML experiment results. Experiment metadata is only available for the Kinetic Hire workspace.
              </p>
            </section>
          )}

          {isKineticHire && (
            <>
              <section className="ml-models-experiment-info">
                <div className="ml-models-info-card">
                  <h3>Experiment {data.experiment_id}</h3>
                  <p>Workspace: {data.workspace_name} ({data.workspace_slug})</p>
                  <p>Artifacts: {data.artifact_availability}</p>
                  <p className="ml-models-deployed-note">
                    ⚠ None of these models are deployed to production serving. The production serving model is unchanged.
                  </p>
                </div>
              </section>

              <section aria-label="ML model experiments" className="ml-models-grid">
                {data.experiments.map(experiment => (
                  <ModelCard key={experiment.capability} experiment={experiment} />
                ))}
              </section>

              <section className="ml-models-comparison">
                <h2>Algorithm Comparison</h2>
                <div className="ml-models-comparison-cards">
                  {data.experiments
                    .filter(exp => exp.algorithms && exp.algorithms.length > 1)
                    .flatMap(exp =>
                      exp.algorithms!.map(algo => ({
                        capability: exp.name,
                        capabilityKey: exp.capability,
                        algorithm: algo,
                      }))
                    )
                    .map(item => (
                      <MetricCard key={`${item.capabilityKey}-${item.algorithm.name}`} item={item} />
                    ))}
                </div>
              </section>

              <section className="ml-models-warnings">
                <h2>Important Notes</h2>
                <ul className="ml-models-warning-list">
                  {data.experiments.flatMap(exp =>
                    (exp.notes ?? []).map((note, index) => (
                      <li key={`${exp.capability}-${index}`}>{note}</li>
                    ))
                  )}
                </ul>
              </section>
            </>
          )}
        </div>
      </main>
    </ApplicationShell>
  )
}
function ModelCard({ experiment }: { experiment: ModelExperiment }) {
  const Icon = capabilityIcons[experiment.capability] ?? BrainCircuit
  return (
    <article className="ml-models-card">
      <header className="ml-models-card-head">
        <div className="ml-models-card-icon"><Icon size={20} aria-hidden="true" /></div>
        <div>
          <StatusBadge label={experiment.lifecycle.toUpperCase()} tone="warning" />
          <span className="ml-models-deployed-tag">{experiment.deployed ? 'Deployed' : 'Not deployed'}</span>
        </div>
      </header>
      <div className="ml-models-card-body">
        <h2>{experiment.name}</h2>
        <p className="ml-models-card-algorithm">
          Algorithm: {experiment.algorithm ?? 'Not specified'}
          {experiment.model_version && <><span> · </span><span className="ml-models-version">{experiment.model_version}</span></>}
        </p>
        <div className="ml-models-metrics">
          {experiment.metrics && (
            <>
              {experiment.metrics.macro_f1 != null && (
                <MetricItem label="Macro F1" value={experiment.metrics.macro_f1} format="decimal" />
              )}
              {experiment.metrics.balanced_accuracy != null && (
                <MetricItem label="Balanced Accuracy" value={experiment.metrics.balanced_accuracy} format="decimal" />
              )}
            </>
          )}
          {experiment.dataset && (
            <>
              {experiment.dataset.reviewed_pairs != null && <MetricItem label="Reviewed pairs" value={experiment.dataset.reviewed_pairs} format="number" />}
              {experiment.dataset.job_groups != null && <MetricItem label="Job groups" value={experiment.dataset.job_groups} format="number" />}
              {experiment.dataset.validation_folds != null && <MetricItem label="Validation folds" value={experiment.dataset.validation_folds} format="number" />}
              {experiment.dataset.evaluation_coverage != null && <MetricItem label="Evaluation coverage" value={Math.round(experiment.dataset.evaluation_coverage * 100)} format="percent" />}
              {experiment.dataset.n_clusters != null && <MetricItem label="Clusters" value={experiment.dataset.n_clusters} format="number" />}
              {experiment.dataset.candidates_analyzed != null && <MetricItem label="Candidates analyzed" value={experiment.dataset.candidates_analyzed} format="number" />}
              {experiment.dataset.silhouette_score != null && <MetricItem label="Silhouette score" value={experiment.dataset.silhouette_score} format="decimal" />}
              {experiment.dataset.cluster_distribution && <MetricItem label="Cluster distribution" value={experiment.dataset.cluster_distribution.join(' and ')} format="text" />}
            </>
          )}
        </div>
        {experiment.notes && experiment.notes.length > 0 && (
          <div className="ml-models-card-notes">
            {experiment.notes.map((note, index) => (
              <p key={index} className="ml-models-card-note">{note}</p>
            ))}
          </div>
        )}
      </div>
    </article>
  )
}
function MetricItem({ label, value, format }: { label: string; value: number | string; format: 'decimal' | 'number' | 'percent' | 'text' }) {
  const formatted =
    format === 'decimal' && typeof value === 'number'
      ? value.toFixed(4)
      : format === 'number' && typeof value === 'number'
        ? value.toString()
        : format === 'percent' && typeof value === 'number'
          ? `${value}%`
          : String(value)
  return (
    <div className="ml-models-metric-item">
      <span className="ml-models-metric-label">{label}</span>
      <span className="ml-models-metric-value">{formatted}</span>
    </div>
  )
}
function MetricCard({ item }: { item: { capability: string; capabilityKey: string; algorithm: ModelExperimentAlgorithm } }) {
  const { algorithm } = item
  return (
    <article className="ml-models-comparison-card">
      <h3>{item.capability}</h3>
      <p className="ml-models-comparison-algo">{algorithm.name}</p>
      <div className="ml-models-comparison-metrics">
        {algorithm.ndcg_at_5 != null && <MetricItem label="NDCG@5" value={algorithm.ndcg_at_5} format="decimal" />}
        {algorithm.precision_at_5 != null && <MetricItem label="Precision@5" value={algorithm.precision_at_5} format="decimal" />}
        {algorithm.recall_at_10 != null && <MetricItem label="Recall@10" value={algorithm.recall_at_10} format="decimal" />}
        {algorithm.macro_f1 != null && <MetricItem label="Macro F1" value={algorithm.macro_f1} format="decimal" />}
        {algorithm.balanced_accuracy != null && <MetricItem label="Balanced Accuracy" value={algorithm.balanced_accuracy} format="decimal" />}
      </div>
      {algorithm.non_discriminative_note && (
        <p className="ml-models-comparison-note">{algorithm.non_discriminative_note}</p>
      )}
    </article>
  )
}