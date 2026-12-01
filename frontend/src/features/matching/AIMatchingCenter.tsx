import axios from 'axios'
import { useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Brain, BarChart3, Clock, Layers, ListOrdered, Scale, Users } from 'lucide-react'
import {
  fetchCapabilities,
  fetchRankingReadiness,
  fetchSemanticStatus,
  compareSemantic,
  fetchSegmentation,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
  retrainSuitability,
} from './aiApi'
import type {
  CapabilityState,
  RankingReadiness,
} from './aiApi'
import SuitabilityPanel from './SuitabilityPanel'
import ModelCardPanel from './ModelCardPanel'
import RankingPanel from './RankingPanel'
import SegmentationPanel from './SegmentationPanel'
import SemanticPanel from './SemanticPanel'
import TimeToHirePanel from './TimeToHirePanel'
import { EmptyState, ErrorState, LoadingState } from '../../components/shared/Primitives'

type OutputId = 'suitability' | 'ranking' | 'segmentation'

const STATE_LABELS: Record<CapabilityState, { label: string; tone: string }> = {
  available: { label: 'Available', tone: 'success' },
  experimental: { label: 'Experimental', tone: 'info' },
  not_trained: { label: 'Not trained', tone: 'warning' },
  blocked_insufficient_data: { label: 'Blocked: insufficient data', tone: 'warning' },
  unavailable_dependency: { label: 'Unavailable: dependency missing', tone: 'neutral' },
  unavailable_model: { label: 'Unavailable: model not provisioned', tone: 'neutral' },
  unavailable_integrity: { label: 'Unavailable: artifact integrity', tone: 'neutral' },
  trainable: { label: 'Trainable', tone: 'info' },
}

const ICONS: Record<string, typeof Brain> = {
  suitability: Scale,
  ranking: ListOrdered,
  segmentation: Layers,
  semantic_matching: Brain,
  time_to_hire: Clock,
}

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

function formatDateTime(value: string | null): string {
  if (!value) return '—'
  try {
    return new Date(value).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return value
  }
}

function ModelOutputCard({
  id,
  name,
  description,
  active,
  onToggle,
  onRun,
  pending,
  available,
  runAt,
  error,
  runLabel,
  children,
}: {
  id: OutputId
  name: string
  description: string
  active: boolean
  onToggle: () => void
  onRun: () => void
  pending: boolean
  available: boolean
  runAt: string | null
  error: unknown | null
  runLabel: string
  children: ReactNode
}) {
  const body = pending ? (
    <LoadingState label="Running model…" />
  ) : error ? (
    <ErrorState title="Model run failed" description={detailMessage(error, 'The model run could not be completed.')} />
  ) : children ? (
    children
  ) : (
    <EmptyState title="No results yet" description={`Run ${name} to view its output.`} />
  )

  return (
    <article className="output-card" data-testid={`output-panel-${id}`}>
      <header className="output-card-head">
        <div className="output-card-info">
          <span className="output-badge">Experimental</span>
          <h3 className="output-card-title">{name}</h3>
          <p className="output-card-description">{description}</p>
          {runAt && <p className="output-card-run-at">Last run: {formatDateTime(runAt)}</p>}
        </div>
        <div className="output-card-actions">
          <button
            type="button"
            disabled={pending || !available}
            onClick={onRun}
            className="button-secondary output-run-button"
          >
            {pending ? 'Running…' : runLabel}
          </button>
          <button type="button" onClick={onToggle} className="button-secondary output-toggle-button">
            {active ? 'Collapse' : 'Expand results'}
          </button>
        </div>
      </header>
      {active && <div className="output-card-body">{body}</div>}
    </article>
  )
}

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
  const [lastRunAt, setLastRunAt] = useState<Record<OutputId, {
    workspaceId: string
    jobId: string | null
    startedAt: string
  } | null>>({
    suitability: null,
    ranking: null,
    segmentation: null,
  })
  const [trainFeedback, setTrainFeedback] = useState<string | null>(null)
  const recordRun = (id: OutputId) => setLastRunAt(prev => ({
    ...prev,
    [id]: {
      workspaceId: wsId,
      jobId: id === 'segmentation' ? null : jobId,
      startedAt: new Date().toISOString(),
    },
  }))
  const isCurrentRun = (id: OutputId) => {
    const run = lastRunAt[id]
    return run?.workspaceId === wsId && (id === 'segmentation' || run?.jobId === jobId)
  }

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
  const semanticStatusQuery = useQuery({
    queryKey: ['ai-semantic-status', wsId],
    queryFn: () => fetchSemanticStatus(wsId),
    enabled: !!wsId,
  })
  const timeToHireQuery = useQuery({
    queryKey: ['ai-time-to-hire-analytics', wsId],
    queryFn: () => fetchTimeToHireAnalytics(wsId),
    enabled: !!wsId,
  })

  const suitability = useMutation({
    mutationFn: () => predictSuitability(wsId, jobId),
    onMutate: () => recordRun('suitability'),
  })
  const ranking = useMutation({
    mutationFn: () => rankCandidates(wsId, jobId),
    onMutate: () => recordRun('ranking'),
  })
  const segmentation = useMutation({
    mutationFn: () => fetchSegmentation(wsId),
    onMutate: () => recordRun('segmentation'),
  })
  const semanticComparison = useMutation({
    mutationFn: () => compareSemantic(wsId, jobId),
  })
  const retrain = useMutation({
    mutationFn: (workspaceId: string) => retrainSuitability(workspaceId),
    onMutate: () => setTrainFeedback(null),
    onSuccess: (data, trainedWorkspaceId) => {
      if (trainedWorkspaceId !== wsId) return
      setTrainFeedback(
        `Experimental suitability snapshot trained — ${data.model_version_id}. Prior snapshots are preserved and production serving is unchanged.`,
      )
      void queryClient.invalidateQueries({ queryKey: ['ai-capabilities', wsId] })
    },
  })
  const [semanticRefreshError, setSemanticRefreshError] = useState<string | null>(null)
  const [rankingRefreshError, setRankingRefreshError] = useState<string | null>(null)
  const handleSemanticRefresh = () => {
    setSemanticRefreshError(null)
    void fetchSemanticStatus(wsId, true)
      .then(data => {
        queryClient.setQueryData(['ai-semantic-status', wsId], data)
      })
      .catch(error => {
        setSemanticRefreshError(
          detailMessage(error, 'Could not refresh semantic matching readiness.'),
        )
      })
  }

  const handleRankingRetry = () => {
    setRankingRefreshError(null)
    void rankingReadinessQuery.refetch({ throwOnError: true }).catch(error => {
      setRankingRefreshError(
        detailMessage(error, 'Could not refresh ranking readiness.'),
      )
    })
  }

  const capabilities = catalogQuery.data?.capabilities ?? []
  const suitabilityCapability = capabilities.find(capability => capability.key === 'suitability')
  const suitabilityAvailable = suitabilityCapability?.state === 'experimental'
    || suitabilityCapability?.state === 'available'
  const rankingReadiness = rankingReadinessQuery.data
  const jobTitle = job?.title ?? null

  const runSuitability = () => {
    setActiveOutputId('suitability')
    suitability.mutate()
  }
  const runRanking = () => {
    setActiveOutputId('ranking')
    ranking.mutate()
  }
  const runSegmentation = () => {
    setActiveOutputId('segmentation')
    segmentation.mutate()
  }

  return (
    <section className="matching-ai-capabilities" aria-label="AI Matching Capabilities">
      <div className="matching-ai-capabilities-heading">
        <div>
          <p className="matching-ai-eyebrow">AI matching capabilities</p>
          <h2>Additional ML capabilities</h2>
          <p>Decision support for deeper candidate analysis. Human review remains required.</p>
        </div>
        {catalogQuery.data && (
          <span className="matching-ai-baseline">Operational baseline: {catalogQuery.data.baseline.name}</span>
        )}
      </div>
      {!jobId && (
        <p role="status" className="mt-3 text-sm text-amber-200">
          Select a job above to run suitability analysis or heuristic ordering.
        </p>
      )}

      {catalogQuery.isLoading && <p role="status" className="mt-3 text-sm text-slate-300">Loading capability status…</p>}
      {catalogQuery.isError && (
        <p role="alert" className="mt-3 text-sm text-red-300">
          {detailMessage(catalogQuery.error, 'Could not load ML capability status.')}
        </p>
      )}

      {/* Training dataset availability card */}
      {catalogQuery.data?.dataset && (
        <section className="mt-6 rounded-xl border border-slate-800 bg-slate-900/50 p-4" aria-label="Training dataset availability">
          <h2 className="text-sm font-semibold text-slate-100 mb-3">Training Dataset Availability</h2>
          <div className="grid gap-4 md:grid-cols-4">
            <div className="flex items-center gap-2">
              <Users size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="eligible-jobs">{catalogQuery.data.dataset.current.eligible_jobs}</span>
              <span className="text-sm text-slate-400">jobs</span>
            </div>
            <div className="flex items-center gap-2">
              <Layers size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="eligible-pairs">{catalogQuery.data.dataset.current.eligible_pairs}</span>
              <span className="text-sm text-slate-400">reviewed pairs</span>
            </div>
            <div className="flex items-center gap-2">
              <BarChart3 size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="last-training-jobs">{catalogQuery.data.dataset.last_successful_training?.jobs_in_training ?? '—'}</span>
              <span className="text-sm text-slate-400">jobs</span>
            </div>
            <div className="flex items-center gap-2">
              <BarChart3 size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="last-training-pairs">{catalogQuery.data.dataset.last_successful_training?.rows_fitted ?? '—'}</span>
              <span className="text-sm text-slate-400">pairs</span>
            </div>
          </div>
          <div className="mt-3">
            {trainFeedback && <p role="status" className="mt-1 text-sm text-emerald-200">{trainFeedback}</p>}
            <button
              type="button"
              className="button-secondary matching-capability-action"
              disabled={catalogQuery.data.dataset.retraining.available === false || retrain.isPending}
              onClick={() => retrain.mutate(wsId)}
            >
              {retrain.isPending ? 'Training…' : 'Train model'}
            </button>
            {retrain.isError && retrain.variables === wsId && (
              <p role="alert" className="mt-1 text-sm text-red-300">
                {detailMessage(retrain.error, 'Training could not be completed.')}
              </p>
            )}
            {catalogQuery.data.dataset.retraining.blockers.length > 0 && (
              <p className="mt-1 text-xs text-amber-200">
                {catalogQuery.data.dataset.retraining.blockers.join(', ')}
              </p>
            )}
            {catalogQuery.data.dataset.dataset_changed_since_last_training && (
              <p className="mt-1 text-xs text-indigo-200">
                New eligible data since last training
              </p>
            )}
          </div>
        </section>
      )}

      {capabilities.length > 0 && (
        <div className="matching-capabilities-grid">
          {capabilities.map(capability => {
            const Icon = ICONS[capability.key] ?? Brain
            const state = STATE_LABELS[capability.state as CapabilityState] ?? STATE_LABELS.not_trained
            return (
              <article key={capability.key} className="matching-capability-card">
                <div className="matching-capability-heading">
                  <div className="flex items-center gap-2">
                    <Icon size={16} className="text-slate-400" />
                    <h3 className="text-sm font-semibold text-slate-100">{capability.name}</h3>
                  </div>
                  <span className={`status-pill ${state.tone}`}>{state.label}</span>
                </div>
                <p className="matching-capability-purpose">{capability.purpose}</p>
                {capability.key === 'semantic_matching' && semanticStatusQuery.data && (
                  <p className="matching-capability-readiness">
                    {semanticStatusQuery.data.model_weights_available
                      ? semanticStatusQuery.data.evaluated
                        ? 'Model provisioned and evaluated.'
                        : 'Model provisioned; evaluation against human labels is still pending.'
                      : 'Model weights are not provisioned locally; no request will download them.'}
                  </p>
                )}
              </article>
            )
          })}
        </div>
      )}
      {capabilities.length > 0 && !catalogQuery.isLoading && !catalogQuery.isError && (
        <div className="mt-4 text-center">
          <p className="text-sm text-slate-400">
            Select a job to view ML capability results.
          </p>
        </div>
      )}

      {/* Ranking training-data readiness is always visible (workspace-scoped, independent of the
          collapsible output panels) so recruiters can see the training gate without running a model. */}
      {rankingReadinessQuery.isLoading && (
        <p role="status" className="mt-3 text-sm text-slate-300">Loading ranking readiness…</p>
      )}
      {rankingReadinessQuery.isError && (
        <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Candidate ranking readiness">
          <h3 className="text-sm font-semibold text-slate-100">
            Heuristic ordering of experimental suitability scores — not a trained ranker
          </h3>
          <p role="alert" className="mt-2 text-sm text-amber-200">
            Ranking readiness could not be loaded:{' '}
            {detailMessage(rankingReadinessQuery.error, 'the readiness service did not respond')}.
          </p>
          <button
            className="button-secondary mt-3"
            type="button"
            disabled={rankingReadinessQuery.isFetching}
            onClick={handleRankingRetry}
          >
            {rankingReadinessQuery.isFetching ? 'Retrying…' : 'Retry readiness'}
          </button>
          {rankingRefreshError && (
            <p role="alert" className="mt-2 text-sm text-amber-200">
              Ranking readiness refresh failed: {rankingRefreshError}
            </p>
          )}
        </section>
      )}
      {!rankingReadinessQuery.isLoading && !rankingReadinessQuery.isError && rankingReadiness && (
        <RankingPanel data={null} readiness={rankingReadiness as RankingReadiness | null} jobTitle={jobTitle} />
      )}

      {/* Mutually exclusive model output panels. Only one is expanded at a time. */}
      {jobId && (
        <section className="mt-6" aria-label="Model output panels">
          <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider ml-2 mb-3">
            Model output
          </h2>
          <ModelOutputCard
            id="suitability"
            name="Suitability Prediction"
            description="Predicts whether each assigned candidate is a good fit for the job. Uncalibrated probabilities — human review required."
            active={activeOutputId === 'suitability'}
            onToggle={() => setActiveOutputId(activeOutputId === 'suitability' ? null : 'suitability')}
            onRun={runSuitability}
            pending={isCurrentRun('suitability') && suitability.isPending}
            available={suitabilityAvailable}
            runAt={isCurrentRun('suitability') ? lastRunAt.suitability?.startedAt ?? null : null}
            error={isCurrentRun('suitability') && suitability.isError ? suitability.error : null}
            runLabel="Run suitability check"
          >
            {isCurrentRun('suitability') && suitability.data ? (
              <SuitabilityPanel data={suitability.data} jobTitle={jobTitle} />
            ) : null}
          </ModelOutputCard>
          <ModelOutputCard
            id="ranking"
            name="Candidate Ranking"
            description="Orders assigned candidates by expected relevance. Heuristic ranking of experimental suitability scores — not a trained ranker."
            active={activeOutputId === 'ranking'}
            onToggle={() => setActiveOutputId(activeOutputId === 'ranking' ? null : 'ranking')}
            onRun={runRanking}
            pending={isCurrentRun('ranking') && ranking.isPending}
            available={suitabilityAvailable}
            runAt={isCurrentRun('ranking') ? lastRunAt.ranking?.startedAt ?? null : null}
            error={isCurrentRun('ranking') && ranking.isError ? ranking.error : null}
            runLabel="Order by score"
          >
            {isCurrentRun('ranking') && ranking.data ? (
              <RankingPanel data={ranking.data} readiness={null} jobTitle={jobTitle} />
            ) : null}
          </ModelOutputCard>
          <ModelOutputCard
            id="segmentation"
            name="Candidate Segmentation"
            description="Groups workspace candidates into similarity clusters. Clusters describe profile structure, not candidate quality."
            active={activeOutputId === 'segmentation'}
            onToggle={() => setActiveOutputId(activeOutputId === 'segmentation' ? null : 'segmentation')}
            onRun={runSegmentation}
            pending={isCurrentRun('segmentation') && segmentation.isPending}
            available={true}
            runAt={isCurrentRun('segmentation') ? lastRunAt.segmentation?.startedAt ?? null : null}
            error={isCurrentRun('segmentation') && segmentation.isError ? segmentation.error : null}
            runLabel="Cluster workspace"
          >
            {isCurrentRun('segmentation') && segmentation.data ? (
              <SegmentationPanel data={segmentation.data} />
            ) : null}
          </ModelOutputCard>
        </section>
      )}

      {suitabilityCapability && <ModelCardPanel capability={suitabilityCapability} />}

      {semanticStatusQuery.isLoading && (
        <p role="status" className="mt-3 text-sm text-slate-300">Loading semantic matching readiness…</p>
      )}
      {semanticStatusQuery.data && (
        <SemanticPanel
          status={semanticStatusQuery.data}
          comparison={semanticComparison.data ?? null}
          pending={semanticComparison.isPending}
          onCompare={() => semanticComparison.mutate()}
          onRefresh={handleSemanticRefresh}
        />
      )}
      {semanticStatusQuery.isError && (
        <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Semantic matching">
          <h3 className="text-sm font-semibold text-slate-100">Semantic matching research signal</h3>
          <p role="alert" className="mt-2 text-sm text-amber-200">
            Semantic matching readiness could not be loaded:{' '}
            {detailMessage(semanticStatusQuery.error, 'the status service did not respond')}.
            {' '}Semantic matching is not assumed available; TF-IDF remains the production matching baseline.
            {semanticStatusQuery.data ? ' The readiness details shown above are the last known values and may be out of date.' : ''}
          </p>
          <button className="button-secondary mt-3" type="button" onClick={handleSemanticRefresh}>
            Retry readiness
          </button>
        </section>
      )}
      {semanticRefreshError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Semantic matching readiness refresh failed: {semanticRefreshError}
        </p>
      )}
      {semanticComparison.isError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Semantic comparison unavailable. {detailMessage(semanticComparison.error, 'Provision the local model and try again.')}
        </p>
      )}
      {timeToHireQuery.isLoading && <p role="status" className="mt-3 text-sm text-slate-300">Loading hiring velocity analytics…</p>}
      {timeToHireQuery.isError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Hiring velocity analytics unavailable. {detailMessage(timeToHireQuery.error, 'No lifecycle history is available.')}
        </p>
      )}
      {timeToHireQuery.data && <TimeToHirePanel data={timeToHireQuery.data} />}
    </section>
  )
}
