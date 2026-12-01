import axios from 'axios'
import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Brain, Clock, Layers, ListOrdered, Scale } from 'lucide-react'
import {
  fetchCapabilities,
  fetchRankingReadiness,
  fetchSegmentation,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
  retrainSuitability,
} from './aiApi'
import SuitabilityPanel from './SuitabilityPanel'
import RankingPanel from './RankingPanel'
import SegmentationPanel from './SegmentationPanel'
import { EmptyState, ErrorState, LoadingState } from '../../components/shared/Primitives'

type OutputId = 'suitability' | 'ranking' | 'segmentation'

function detailMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (detail && typeof detail === 'object' && 'reason' in detail) {
      const reason = (detail as { reason?: unknown }).reason
      if (typeof reason === 'string') return reason
    }
  }
  return fallback
}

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
    algorithm: 'Random Forest Classifier',
    description: 'Predict candidate suitability from human-reviewed candidate-job examples.',
  },
  {
    id: 'ranking' as OutputId,
    name: 'Candidate Ranking',
    algorithm: 'Random Forest · HistGradientBoosting',
    description: 'Rank candidates by predicted relevance to a selected job.',
  },
  {
    id: 'segmentation' as OutputId,
    name: 'Candidate Segmentation',
    algorithm: 'K-Means Clustering',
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
  const queryClient = useQueryClient()
  const [activeOutputId, setActiveOutputId] = useState<OutputId | null>(null)
  const [activeRunAt, setActiveRunAt] = useState<string | null>(null)
  const [trainFeedback, setTrainFeedback] = useState<string | null>(null)

  useEffect(() => {
    setActiveOutputId(null)
    setActiveRunAt(null)
  }, [wsId, jobId])

  const catalogQuery = useQuery({
    queryKey: ['ai-capabilities', wsId],
    queryFn: () => fetchCapabilities(wsId),
    enabled: !!wsId,
  })
  const rankingReadinessQuery = useQuery({
    queryKey: ['ai-ranking-readiness', wsId],
    queryFn: () => fetchRankingReadiness(wsId),
    enabled: !!wsId,
  })
  const timeToHireQuery = useQuery({
    queryKey: ['ai-time-to-hire-analytics', wsId],
    queryFn: () => fetchTimeToHireAnalytics(wsId),
    enabled: !!wsId,
  })

  const suitability = useMutation({
    mutationFn: () => predictSuitability(wsId, jobId),
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  const ranking = useMutation({
    mutationFn: () => rankCandidates(wsId, jobId),
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  const segmentation = useMutation({
    mutationFn: () => fetchSegmentation(wsId),
    onSuccess: () => setActiveRunAt(new Date().toISOString()),
  })
  const retrain = useMutation({
    mutationFn: () => retrainSuitability(wsId),
    onMutate: () => setTrainFeedback(null),
    onSuccess: data => {
      setTrainFeedback(
        `Suitability training complete — ${data.model_version_id}. Experimental snapshot only; production serving is unchanged.`,
      )
      void queryClient.invalidateQueries({ queryKey: ['ai-capabilities', wsId] })
    },
  })

  const capabilities = catalogQuery.data?.capabilities ?? []
  const suitabilityCapability = capabilities.find(capability => capability.key === 'suitability')
  const suitabilityAvailable =
    suitabilityCapability?.state === 'experimental' ||
    suitabilityCapability?.state === 'available'
  const segmentationReady = (catalogQuery.data?.dataset?.current.eligible_pairs ?? 0) >= 12
  const rankingReady = rankingReadinessQuery.data?.feasible_now === true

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
  const trainAllEligible =
    !!dataset?.eligibility?.eligible && !retrain.isPending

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
          description={detailMessage(catalogQuery.error, 'The capability service did not respond.')}
        />
      )}

      {dataset && (
        <section className="mt-6 rounded-xl border border-slate-800 bg-slate-900/50 p-4" aria-label="Training dataset availability">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-100">Training Dataset and Model Training</h2>
            <span className="status-pill neutral">{dataset.current.dataset_fingerprint.slice(0, 12) || '—'} fingerprint</span>
          </div>
          <dl className="mt-3 grid gap-3 text-xs text-slate-300 sm:grid-cols-2 lg:grid-cols-4">
            <div><dt className="text-slate-500">Eligible jobs</dt><dd data-testid="eligible-jobs">{dataset.current.eligible_jobs} / {dataset.eligibility.minimums.job_groups} required</dd></div>
            <div><dt className="text-slate-500">Eligible candidates</dt><dd>{dataset.current.eligible_job_ids.length}</dd></div>
            <div><dt className="text-slate-500">Eligible reviewed pairs</dt><dd data-testid="eligible-pairs">{dataset.eligibility.pairs}</dd></div>
            <div><dt className="text-slate-500">Additional pairs required</dt><dd>{Math.max(0, dataset.eligibility.minimums.pairs - dataset.eligibility.pairs)}</dd></div>
            {dataset.last_successful_training && (
              <>
                <div><dt className="text-slate-500">Jobs used in last training</dt><dd data-testid="last-training-jobs">{dataset.last_successful_training.jobs_in_training ?? '—'}</dd></div>
                <div><dt className="text-slate-500">Pairs used in last training</dt><dd data-testid="last-training-pairs">{dataset.last_successful_training.rows_fitted ?? '—'}</dd></div>
              </>
            )}
          </dl>
          <div className="mt-3">
            <button
              type="button"
              className="button-secondary"
              disabled={!trainAllEligible}
              onClick={() => retrain.mutate()}
            >
              {retrain.isPending ? 'Training eligibility models…' : 'Train All Eligible Models'}
            </button>
            {dataset.eligibility.blockers.length > 0 && (
              <p className="mt-2 text-xs text-amber-200">{dataset.eligibility.blockers.join('; ')}</p>
            )}
            {trainFeedback && <p role="status" className="mt-2 text-sm text-emerald-200">{trainFeedback}</p>}
            {retrain.isError && (
              <p role="alert" className="mt-2 text-sm text-red-300">
                {detailMessage(retrain.error, 'Training could not be completed.')}
              </p>
            )}
          </div>
        </section>
      )}

      {capabilities.length > 0 && (
        <div className="matching-capabilities-grid mt-6" aria-label="Individual ML model cards">
          {MODEL_CARDS.map((model, index) => {
            const isSuitability = model.id === 'suitability'
            const isRanking = model.id === 'ranking'
            const available = isSuitability ? suitabilityAvailable : isRanking ? rankingReady : segmentationReady
            const trainingSupported = isSuitability || isRanking
            return (
              <article key={model.id} className="matching-capability-card" data-testid={`model-card-${model.id}`}>
                <div className="matching-capability-heading">
                  <div className="flex items-center gap-2">
                    {index === 0 ? <Scale size={16} /> : index === 1 ? <ListOrdered size={16} /> : <Layers size={16} />}
                    <h3 className="text-sm font-semibold text-slate-100">{model.name}</h3>
                  </div>
                  <span className={`status-pill ${available ? 'success' : 'warning'}`}>
                    {available ? 'Available' : 'Blocked: insufficient data'}
                  </span>
                </div>
                <p className="matching-capability-purpose">{model.description}</p>
                <p className="matching-capability-algorithm"><strong>Algorithm:</strong> {model.algorithm}</p>
                <p className="matching-capability-readiness">
                  <strong>Training readiness:</strong>{' '}
                  {isSuitability
                    ? dataset?.eligibility.eligible ? 'Ready' : 'Not ready'
                    : isRanking
                      ? rankingReady ? 'Ready' : rankingReadinessQuery.data?.reason ?? 'Not ready'
                      : segmentationReady ? 'Ready (candidate population)' : 'At least 12 candidates required'}
                </p>
                <div className="matching-card-actions">
                  <button
                    type="button"
                    className="button-secondary"
                    disabled={!jobId || (isSuitability ? !suitabilityAvailable : isRanking ? !rankingReady : !segmentationReady) || activeMutation?.isPending}
                    onClick={() => runModel(model.id)}
                  >
                    Run {model.name}
                  </button>
                  {trainingSupported && (
                    <button
                      type="button"
                      className="button-secondary"
                      disabled={!dataset?.eligibility.eligible || retrain.isPending || isRanking}
                      onClick={() => retrain.mutate()}
                    >
                      {retrain.isPending ? 'Training…' : `Train ${isSuitability ? 'Suitability' : 'Ranking'} Model`}
                    </button>
                  )}
                </div>
              </article>
            )
          })}

          <article className="matching-capability-card" data-testid="model-card-semantic">
            <div className="matching-capability-heading"><div className="flex items-center gap-2"><Brain size={16} /><h3>Semantic Resume Matching</h3></div><span className="status-pill neutral">Unavailable</span></div>
            <p className="matching-capability-purpose">Semantic candidate-job matching.</p>
            <p className="matching-capability-algorithm"><strong>Algorithm:</strong> Not provisioned</p>
            <p className="matching-capability-readiness">Unavailable until dependency, weights, implementation, and valid evaluation are present.</p>
            <div className="matching-card-actions"><button type="button" className="button-secondary" disabled>Run Semantic Matching</button></div>
          </article>

          <article className="matching-capability-card" data-testid="model-card-time-to-hire">
            <div className="matching-capability-heading"><div className="flex items-center gap-2"><Clock size={16} /><h3>Time-to-Hire Prediction</h3></div><span className="status-pill neutral">Unavailable</span></div>
            <p className="matching-capability-purpose">Predict time-to-hire from complete lifecycle data.</p>
            <p className="matching-capability-algorithm"><strong>Algorithm:</strong> Predictive model not implemented</p>
            <p className="matching-capability-readiness">
              {timeToHireQuery.data?.blockers.join('; ') || 'Requires sufficient complete lifecycle data and validation.'}
            </p>
            <div className="matching-card-actions"><button type="button" className="button-secondary" disabled>Run Time-to-Hire Prediction</button></div>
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
            {activeRunAt && <p className="output-card-run-at">Executed: {formatDateTime(activeRunAt)}</p>}
          </header>
          <div className="output-card-body">
            {activeMutation?.isPending ? (
              <LoadingState label="Running model…" />
            ) : activeMutation?.isError ? (
              <ErrorState
                title="Model run failed"
                description={detailMessage(activeMutation.error, 'The model run could not be completed.')}
              />
            ) : activeOutputId === 'suitability' && suitability.data ? (
              <SuitabilityPanel data={suitability.data} jobTitle={job?.title ?? null} />
            ) : activeOutputId === 'ranking' && ranking.data ? (
              <RankingPanel data={ranking.data} readiness={rankingReadinessQuery.data ?? null} jobTitle={job?.title ?? null} />
            ) : activeOutputId === 'segmentation' && segmentation.data ? (
              <SegmentationPanel data={segmentation.data} />
            ) : (
              <EmptyState title="No results yet" description="Run this model to view its output." />
            )}
          </div>
        </section>
      )}
    </section>
  )
}
