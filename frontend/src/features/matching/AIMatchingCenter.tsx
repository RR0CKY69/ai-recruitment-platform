import axios from 'axios'
import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Brain, Clock, Layers, ListOrdered, Scale } from 'lucide-react'
import {
  fetchCapabilities,
  fetchSegmentation,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
  type ModelTrainingReadiness,
} from './aiApi'
import { fetchMatching, type MatchResult } from './api'
import type { SuitabilityResponse } from './aiApi'
import {
  submitModelTraining,
  fetchTrainingReadiness as fetchDurableTrainingReadiness,
  fetchModelExperiments,
  type ModelExperimentsResponse,
  type SubmitTrainingResponse,
} from '../ml-models/api'
import SuitabilityPanel from './SuitabilityPanel'
import RankingPanel from './RankingPanel'
import SegmentationPanel from './SegmentationPanel'
import DatasetTrainingPanel from './DatasetTrainingPanel'
import { EmptyState, ErrorState, LoadingState } from '../../components/shared/Primitives'
import { getApiErrorMessage } from '../../lib/apiErrors'

type OutputId = 'suitability' | 'ranking' | 'segmentation'

function formatDateTime(value: string) {
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

const MODEL_CARDS = [
  {
    id: 'suitability' as OutputId,
    name: 'Suitability Prediction',
    algorithm: 'RandomForestClassifier · 0.1.634-exp',
    description: 'Predict candidate suitability from human-reviewed candidate-job examples.',
  },
  {
    id: 'ranking' as OutputId,
    name: 'Candidate Ranking',
    algorithm: 'RandomForestRegressor · 1.0.2-exp',
    description: 'Order assigned candidates by continuous ordinal relevance predictions.',
  },
  {
    id: 'segmentation' as OutputId,
    name: 'Candidate Segmentation',
    algorithm: 'KMeans · 1.0.0-exp',
    description: 'Group similar profiles using non-sensitive profile features.',
  },
]

export default function AIMatchingCenter({
  wsId,
  jobId,
  job,
}: {
  wsId: string
  jobId: string
  job?: { title: string } | null
}) {
  const [activeOutputId, setActiveOutputId] = useState<OutputId | null>(null)
  const [activeRunAt, setActiveRunAt] = useState<string | null>(null)
  const [trainingJobs, setTrainingJobs] = useState<Record<string, { jobId: string; status: string }>>(
    {}
  )
  const [trainingErrors, setTrainingErrors] = useState<Record<string, string>>({})
  const [historyRefreshToken, setHistoryRefreshToken] = useState(0)
  const queryClient = useQueryClient()

  useEffect(() => {
    setActiveOutputId(null)
    setActiveRunAt(null)
  }, [wsId, jobId])

  const submitTraining = async (modelType: string) => {
    if (!wsId) return
    try {
      const result: SubmitTrainingResponse = await submitModelTraining(wsId, modelType as any)
      setTrainingErrors((prev) => {
        const next = { ...prev }
        delete next[modelType]
        return next
      })
      setTrainingJobs((prev) => ({
        ...prev,
        [modelType]: { jobId: result.job_id, status: result.status },
      }))
      setHistoryRefreshToken((value) => value + 1)
      void queryClient.invalidateQueries({ queryKey: ['training-readiness', wsId] })
      return result
    } catch (error: unknown) {
      setTrainingErrors((prev) => ({
        ...prev,
        [modelType]: getApiErrorMessage(error, 'Training could not be started.'),
      }))
      if (axios.isAxiosError(error) && error.response?.status === 409) {
        setHistoryRefreshToken((value) => value + 1)
        void queryClient.invalidateQueries({ queryKey: ['training-readiness', wsId] })
      }
    }
  }

  const catalogQuery = useQuery({
    queryKey: ['ai-capabilities', wsId],
    queryFn: () => fetchCapabilities(wsId),
    enabled: !!wsId,
  })
  const timeToHireQuery = useQuery({
    queryKey: ['ai-time-to-hire-analytics', wsId],
    queryFn: () => fetchTimeToHireAnalytics(wsId),
    enabled: !!wsId,
  })
  const trainingReadinessQuery = useQuery({
    queryKey: ['training-readiness', wsId],
    queryFn: () => fetchDurableTrainingReadiness(wsId),
    enabled: !!wsId,
  })
  const experimentsQuery = useQuery<ModelExperimentsResponse>({
    queryKey: ['model-experiments', wsId],
    queryFn: () => fetchModelExperiments(wsId),
    enabled: !!wsId,
  })

  const suitability = useMutation({
    mutationFn: () => predictSuitability(wsId, jobId),
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  const ranking = useMutation({
    mutationFn: async () => {
      const ranked = await rankCandidates(wsId, jobId)
      const [suitabilityResult, matchingResult] = await Promise.allSettled([
        queryClient.fetchQuery<SuitabilityResponse>({
          queryKey: ['ai-suitability', wsId, jobId],
          queryFn: () => predictSuitability(wsId, jobId),
          staleTime: 60_000,
        }),
        queryClient.fetchQuery<MatchResult[]>({
          queryKey: ['matching', wsId, jobId],
          queryFn: () => fetchMatching(wsId, jobId),
          staleTime: 60_000,
        }),
      ])
      return {
        ranking: ranked,
        suitability: suitabilityResult.status === 'fulfilled' ? suitabilityResult.value : null,
        matching: matchingResult.status === 'fulfilled' ? matchingResult.value : null,
        suitabilityUnavailable: suitabilityResult.status === 'rejected',
        matchingUnavailable: matchingResult.status === 'rejected',
      }
    },
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  const segmentation = useMutation({
    mutationFn: () => fetchSegmentation(wsId),
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  useEffect(() => {
    suitability.reset()
    ranking.reset()
    segmentation.reset()
  }, [wsId, jobId])
  const capabilities = catalogQuery.data?.capabilities ?? []
  const capabilityFor = (id: OutputId) => capabilities.find(capability => capability.key === id)
  const readinessFor = (id: OutputId) =>
    capabilityFor(id)?.details.training_readiness as ModelTrainingReadiness | undefined
  const suitabilityCapability = capabilityFor('suitability')
  const suitabilityAvailable =
    suitabilityCapability?.state === 'experimental' ||
    suitabilityCapability?.state === 'available'
  const segmentationReady = readinessFor('segmentation')?.eligible === true

  const runModel = (id: OutputId) => {
    setActiveOutputId(id)
    setActiveRunAt(new Date().toISOString())
    if (id === 'suitability') suitability.mutate()
    if (id === 'ranking') ranking.mutate()
    if (id === 'segmentation') segmentation.mutate()
  }

  const activeMutation =
    activeOutputId === 'suitability'
      ? suitability
      : activeOutputId === 'ranking'
        ? ranking
        : activeOutputId === 'segmentation'
          ? segmentation
          : null
  const dataset = catalogQuery.data?.dataset
  const experiments = experimentsQuery.data

  return (
    <section className="matching-ai-capabilities" aria-label="AI Matching Capabilities">
      <div className="matching-ai-capabilities-heading">
        <div>
          <p className="matching-ai-eyebrow">AI matching capabilities</p>
          <h2>Additional ML capabilities</h2>
          <p>Decision support for deeper candidate analysis. Human review remains required.</p>
        </div>
      </div>

      {catalogQuery.isLoading && <LoadingState label="Loading capability status…" />}
      {catalogQuery.isError && (
        <ErrorState
          title="Could not load ML capability status"
          description={getApiErrorMessage(catalogQuery.error, 'The capability service did not respond.')}
        />
      )}
      {experimentsQuery.isError && (
        <ErrorState
          title="Model Lab is unavailable"
          description={getApiErrorMessage(experimentsQuery.error, 'Verified experiment metadata could not be loaded.')}
        />
      )}
      {experiments?.available && (
        <section className="matching-model-lab" aria-label="Model Lab" data-testid="model-lab">
          <div className="matching-model-lab-header">
            <div>
              <p className="matching-ai-eyebrow">Model Lab</p>
              <h2>Verified model snapshot</h2>
              <p>{experiments.comparison_note}</p>
            </div>
            <span className="status-pill warning">Experimental · human review required</span>
          </div>
          <div className="matching-model-lab-facts">
            <div><span>Training pairs</span><strong>{experiments.dataset_snapshot?.reviewed_pairs ?? '—'}</strong></div>
            <div><span>Job groups</span><strong>{experiments.dataset_snapshot?.job_groups ?? '—'}</strong></div>
            <div><span>Labels</span><strong>0: {experiments.dataset_snapshot?.label_counts['0'] ?? '—'} · 1: {experiments.dataset_snapshot?.label_counts['1'] ?? '—'} · 2: {experiments.dataset_snapshot?.label_counts['2'] ?? '—'}</strong></div>
            <div><span>Artifact store</span><strong>{experiments.artifact_availability}</strong></div>
          </div>
          <p className="matching-model-lab-fingerprint">
            Dataset fingerprint <code>{experiments.dataset_snapshot?.fingerprint}</code>
          </p>
          <div className="matching-model-lab-models">
            {experiments.experiments.map(model => (
              <article key={model.capability} className="matching-model-lab-model">
                <div>
                  <span className="status-pill neutral">{model.lifecycle}</span>
                  <h3>{model.name}</h3>
                </div>
                <p>{model.algorithm} · {model.model_version}</p>
                <small>SHA-256: {model.artifact?.sha256 ?? 'not reported'}</small>
              </article>
            ))}
            <article className="matching-model-lab-model">
              <div><span className="status-pill neutral">baseline</span><h3>TF-IDF similarity</h3></div>
              <p>Cosine similarity · unchanged matching baseline</p>
              <small>No learned artifact; candidate-level scores are shown only in authenticated matching output.</small>
            </article>
          </div>
          {experiments.comparison && (
            <div className="matching-model-lab-table">
              <table className="table-shell">
                <caption>GroupKFold out-of-fold benchmark · temporary fold-fitted estimators</caption>
                <thead><tr><th>Model</th><th>NDCG@3</th><th>NDCG@5</th><th>P@1</th><th>P@3</th><th>P@5</th><th>R@5</th><th>R@10</th></tr></thead>
                <tbody>{experiments.comparison.map(row => <tr key={row.name}><th scope="row">{row.name}</th><td>{row.ndcg_at_3.toFixed(4)}</td><td>{row.ndcg_at_5.toFixed(4)}</td><td>{row.precision_at_1.toFixed(4)}</td><td>{row.precision_at_3.toFixed(4)}</td><td>{row.precision_at_5.toFixed(4)}</td><td>{row.recall_at_5.toFixed(4)}</td><td>{row.recall_at_10.toFixed(4)}</td></tr>)}</tbody>
              </table>
              <p className="matching-model-lab-note">P@5 and R@10 have limited discriminative value because candidate pools are small. These are historical benchmark facts, not current database counts or predictions from the registered full-dataset artifacts.</p>
            </div>
          )}
        </section>
      )}
      {dataset && (
        <DatasetTrainingPanel dataset={dataset} historyRefreshToken={historyRefreshToken} />
      )}

      {capabilities.length > 0 && (
        <div className="matching-capabilities-grid" aria-label="Individual ML model cards">
          {MODEL_CARDS.map((model, index) => {
            const isSuitability = model.id === 'suitability'
            const isRanking = model.id === 'ranking'
            const readiness = readinessFor(model.id)
            const canRun = isSuitability
              ? suitabilityAvailable
              : isRanking
                ? suitabilityAvailable
                : segmentationReady
            const statusText = isSuitability
              ? suitabilityCapability?.state === 'available'
                ? 'Available'
                : suitabilityAvailable ? 'Experimental model' : 'Unavailable'
              : isRanking
                ? 'Registered experimental model'
                : segmentationReady ? 'On-demand ready' : 'Blocked: insufficient profiles'
            const readinessStatus = readiness
              ? readiness.eligible ? 'Dataset eligible' : 'More data needed'
              : 'Unavailable'
            const blockingReason = readiness
              ? readiness.eligible
                ? readiness.training_unavailable_reason
                : readiness.reason
              : null
            return (
              <article key={model.id} className="matching-capability-card" data-testid={`model-card-${model.id}`}>
                <div className="matching-capability-heading">
                  <div>
                    {index === 0 ? <Scale size={16} aria-hidden="true" /> : index === 1 ? <ListOrdered size={16} aria-hidden="true" /> : <Layers size={16} aria-hidden="true" />}
                    <h3>{model.name}</h3>
                  </div>
                  <span className={`status-pill ${canRun ? 'success' : 'warning'}`}>
                    {statusText}
                  </span>
                </div>
                <p className="matching-capability-purpose">{model.description}</p>
                <div className="matching-capability-algorithm">
                  <span>Algorithm</span>
                  <strong>{model.algorithm}</strong>
                </div>
                <div className="matching-capability-readiness">
                  <div className="matching-capability-readiness-head">
                    <span>Training readiness</span>
                    <span className={`status-pill ${readiness?.eligible ? 'info' : 'neutral'}`}>
                      {readinessStatus}
                    </span>
                  </div>
                  {blockingReason && (
                    <p className="matching-capability-blocker" title={blockingReason}>
                      {blockingReason}
                    </p>
                  )}
                </div>
                {readiness && (
                  <details className="matching-capability-details">
                    <summary>Dataset details</summary>
                    <div>
                      <p>
                        Eligible / required: {readiness.eligible_jobs} / {readiness.required_jobs} jobs ·{' '}
                        {readiness.eligible_candidates} / {readiness.required_candidates} candidates ·{' '}
                        {readiness.eligible_pairs} / {readiness.required_pairs} reviewed pairs
                      </p>
                      <p>
                        Additional: {readiness.additional_jobs_required ?? 0} jobs ·{' '}
                        {readiness.additional_candidates_required ?? 0} candidates ·{' '}
                        {readiness.additional_pairs_required ?? 0} pairs
                      </p>
                      <p>
                        Previously used: {readiness.previously_used?.jobs ?? '—'} jobs ·{' '}
                        {readiness.previously_used?.candidates ?? '—'} candidates ·{' '}
                        {readiness.previously_used?.pairs ?? '—'} pairs
                      </p>
                      <p>Newly eligible pairs: {readiness.newly_eligible_pairs ?? '—'}</p>
                      <p>{readiness.reason}</p>
                    </div>
                  </details>
                )}
                <div className="matching-card-actions">
                  <button
                    type="button"
                    className="button-secondary matching-card-button"
                    disabled={!jobId || !canRun || activeMutation?.isPending}
                    onClick={() => runModel(model.id)}
                     aria-label={`Run ${model.name}`}
                  >
                    Run model
                  </button>
                  {readiness?.training_supported === true && (
                    <button
                      type="button"
                      className="button-secondary matching-card-button"
                      disabled={
                        !trainingReadinessQuery.data?.models.find(
                          (item) => item.model_type === model.id
                        )?.can_train_now
                      }
                      title={readiness.training_unavailable_reason ?? readiness.reason}
                      aria-label={`Train ${model.name}`}
                      onClick={() => submitTraining(model.id).then((result) => {
                        if (result) setActiveRunAt(new Date().toISOString())
                      })}
                    >
                      {trainingJobs[model.id]?.jobId && trainingJobs[model.id].status === 'running'
                        ? 'Running…'
                        : 'Train'}
                    </button>
                  )}
                  {trainingErrors[model.id] && (
                    <p role="alert" className="matching-training-error">
                      {trainingErrors[model.id]}
                    </p>
                  )}
                </div>
              </article>
            )
          })}

          <article className="matching-capability-card" data-testid="model-card-semantic">
            <div className="matching-capability-heading"><div><Brain size={16} aria-hidden="true" /><h3>Semantic Resume Matching</h3></div><span className="status-pill neutral">Unavailable</span></div>
            <p className="matching-capability-purpose">Semantic candidate-job matching.</p>
            <div className="matching-capability-algorithm"><span>Algorithm</span><strong>Not provisioned</strong></div>
            <div className="matching-capability-readiness">
              <div className="matching-capability-readiness-head"><span>Training readiness</span><span className="status-pill neutral">Unavailable</span></div>
              <p className="matching-capability-blocker">Required model dependencies and evaluation are not provisioned.</p>
            </div>
            <div className="matching-card-actions"><button type="button" className="button-secondary matching-card-button" aria-label="Run Semantic Matching" disabled>Unavailable</button></div>
          </article>

          <article className="matching-capability-card" data-testid="model-card-time-to-hire">
            <div className="matching-capability-heading"><div><Clock size={16} aria-hidden="true" /><h3>Time-to-Hire Prediction</h3></div><span className="status-pill neutral">Unavailable</span></div>
            <p className="matching-capability-purpose">Predict time-to-hire from complete lifecycle data.</p>
            <div className="matching-capability-algorithm"><span>Algorithm</span><strong>Not implemented</strong></div>
            <div className="matching-capability-readiness">
              <div className="matching-capability-readiness-head"><span>Training readiness</span><span className="status-pill neutral">Unavailable</span></div>
              <p className="matching-capability-blocker" title={timeToHireQuery.data?.blockers.join('; ')}>
                {timeToHireQuery.data?.blockers[0] || 'Requires complete lifecycle data and validation.'}
              </p>
            </div>
            <div className="matching-card-actions"><button type="button" className="button-secondary matching-card-button" aria-label="Run Time-to-Hire Prediction" disabled>Unavailable</button></div>
          </article>
        </div>
      )}

      {activeOutputId && (
        <section className="mt-6 output-card" aria-label="Model output" data-testid="model-output">
          <header className="output-card-head">
            <span className="output-badge">Model output</span>
            <h3 className="output-card-title">
              {MODEL_CARDS.find(model => model.id === activeOutputId)?.name}
            </h3>
            <p className="output-card-run-at">
              Algorithm: {MODEL_CARDS.find(model => model.id === activeOutputId)?.algorithm}
            </p>
            <p className="output-card-run-at">
              Execution status: {activeMutation?.isPending
                ? 'Running'
                : activeMutation?.isError
                  ? 'Failed'
                  : activeMutation?.data
                    ? 'Completed'
                    : 'Queued'}
            </p>
            {activeRunAt && <p className="output-card-run-at">Executed: {formatDateTime(activeRunAt)}</p>}
          </header>
          <div className="output-card-body">
            {activeMutation?.isPending ? (
              <LoadingState label="Running model…" />
            ) : activeMutation?.isError ? (
              <ErrorState
                title="Model run failed"
                description={getApiErrorMessage(activeMutation.error, 'The model run could not be completed.')}
              />
            ) : activeOutputId === 'suitability' && suitability.data ? (
              <SuitabilityPanel data={suitability.data} jobTitle={job?.title ?? null} />
            ) : activeOutputId === 'ranking' && ranking.data ? (
              <RankingPanel
                data={ranking.data.ranking}
                suitability={ranking.data.suitability}
                matching={ranking.data.matching}
                suitabilityUnavailable={ranking.data.suitabilityUnavailable}
                matchingUnavailable={ranking.data.matchingUnavailable}
                readiness={null}
                jobTitle={job?.title ?? null}
              />
            ) : activeOutputId === 'segmentation' && segmentation.data ? (
              <SegmentationPanel data={segmentation.data} />
            ) : (
              <EmptyState title="No results yet" description="Run this model to view its output." />
            )}
          </div>
        </section>
      )}

      {Object.entries(trainingJobs).length > 0 && (
        <section className="mt-6" aria-label="Training jobs">
          <h3 className="matching-training-section-title">Training jobs</h3>
          <div className="matching-training-job-list">
            {Object.entries(trainingJobs).map(([modelType, job]) => (
              <div key={modelType} className="matching-training-job-row">
                <span>{modelType}</span>
                <span className={`status-pill ${job.status === 'succeeded' ? 'success' : job.status === 'failed' ? 'error' : 'info'}`}>
                  {job.status}
                </span>
                {job.jobId && <span className="matching-training-job-id">{job.jobId}</span>}
              </div>
            ))}
          </div>
        </section>
      )}
    </section>
  )
}
