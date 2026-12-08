import { apiClient } from '../../services/apiClient'

export interface ModelExperimentMetric {
  label: string
  value: number | string
  note?: string
}

export interface ModelExperimentAlgorithm {
  name: string
  version?: string
  ndcg_at_3?: number
  ndcg_at_5?: number
  precision_at_1?: number
  precision_at_3?: number
  precision_at_5?: number
  recall_at_5?: number
  recall_at_10?: number
  mean_squared_error?: number
  r2_score?: number
  macro_f1?: number
  balanced_accuracy?: number
  evaluation_coverage?: number
  non_discriminative_note?: string
}

export interface ModelExperimentDataset {
  reviewed_pairs?: number
  job_groups?: number
  validation_folds?: number
  evaluation_coverage?: number
  n_clusters?: number
  candidates_analyzed?: number
  silhouette_score?: number
  cluster_distribution?: number[]
  relevance_levels?: number
  fingerprint?: string
}

export interface ModelExperiment {
  capability: 'suitability' | 'ranking' | 'segmentation'
  name: string
  status: string
  lifecycle: string
  deployed: boolean
  algorithm?: string
  model_version?: string | null
  dataset?: ModelExperimentDataset
  metrics?: { macro_f1?: number; balanced_accuracy?: number }
  algorithms?: ModelExperimentAlgorithm[]
  notes?: string[]
  experiment_leader?: string
  leader_is_production_approved?: boolean
  artifact?: { sha256: string; storage: string }
  oof_metrics?: Record<string, number>
  stability?: { mean_adjusted_rand_index?: number }
}

export interface ModelExperimentsResponse {
  available: boolean
  experiment_id: string | null
  workspace_slug: string
  workspace_name: string
  artifact_availability: string
  experiments: ModelExperiment[]
  dataset_snapshot?: {
    reviewed_pairs: number
    job_groups: number
    label_counts: Record<string, number>
    fingerprint: string
    interpretation: string
  }
  comparison?: Array<{
    name: string
    ndcg_at_3: number
    ndcg_at_5: number
    precision_at_1: number
    precision_at_3: number
    precision_at_5: number
    recall_at_5: number
    recall_at_10: number
  }>
  comparison_note?: string
}

export async function fetchModelExperiments(workspaceId: string): Promise<ModelExperimentsResponse> {
  const { data } = await apiClient.get<ModelExperimentsResponse>('/model-experiments', {
    params: { workspace_id: workspaceId },
  })
  return data
}

export type TrainingJobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export interface TrainingJob {
  id: string
  workspace_id: string
  requested_by_id: string
  model_type: 'suitability' | 'ranking' | 'segmentation'
  dataset_fingerprint: string
  status: TrainingJobStatus
  created_at: string
  started_at: string | null
  completed_at: string | null
  metrics: Record<string, unknown>
  artifact_reference: string | null
  retry_count: number
  error_details: string | null
  archived_at?: string | null
  archived_from_status?: string | null
}

export interface TrainingHistoryArchiveResponse {
  archived_queued_jobs: number
  archived_failed_jobs: number
  cancelled_outbox_events: number
}

export interface SubmitTrainingResponse {
  job_id: string
  status: TrainingJobStatus
}

export interface ModelTrainingReadiness {
  model_type: string
  eligible: boolean
  can_train_now: boolean
  blockers: string[]
  reason: string
  dataset_fingerprint: string | null
  eligible_jobs: number
  eligible_pairs: number
  required_jobs: number
  required_pairs: number
}

export interface TrainingReadinessResponse {
  workspace_id: string
  durable_training_available: boolean
  models: ModelTrainingReadiness[]
}

export async function submitModelTraining(
  workspaceId: string,
  modelType: 'suitability' | 'ranking' | 'segmentation'
): Promise<SubmitTrainingResponse> {
  const { data } = await apiClient.post<SubmitTrainingResponse>('/training/jobs', {
    workspace_id: workspaceId,
    model_type: modelType,
  })
  return data
}

export async function submitAllEligibleModels(
  workspaceId: string
): Promise<SubmitTrainingResponse[]> {
  const { data } = await apiClient.post<SubmitTrainingResponse[]>('/training/jobs/train-all', {
    workspace_id: workspaceId,
  })
  return data
}

export async function fetchTrainingJob(
  workspaceId: string,
  jobId: string
): Promise<TrainingJob> {
  const { data } = await apiClient.get<TrainingJob>(`/training/jobs/${jobId}`, {
    params: { workspace_id: workspaceId },
  })
  return data
}

export async function fetchTrainingHistory(workspaceId: string): Promise<TrainingJob[]> {
  const { data } = await apiClient.get<{ jobs: TrainingJob[] }>('/training/jobs', {
    params: { workspace_id: workspaceId },
  })
  return data.jobs
}

export async function clearTrainingHistory(
  workspaceId: string
): Promise<TrainingHistoryArchiveResponse> {
  const { data } = await apiClient.post<TrainingHistoryArchiveResponse>(
    '/training/jobs/clear-history',
    { workspace_id: workspaceId, confirmed: true },
  )
  return data
}

export async function fetchTrainingReadiness(workspaceId: string): Promise<TrainingReadinessResponse> {
  const { data } = await apiClient.get<TrainingReadinessResponse>('/training/readiness', {
    params: { workspace_id: workspaceId },
  })
  return data
}export type TrainingHealthStatus = 'healthy' | 'degraded' | 'unavailable'

export interface TrainingWorkerHealth {
  worker_id: string
  deployment_id: string | null
  region: string
  topic: string
  consumer_group: string
  status: string
  configured: boolean
  healthy: boolean
  heartbeat_age_seconds: number | null
  last_poll_success_age_seconds: number | null
  last_message_received_at: string | null
  last_claim_at: string | null
  last_job_completed_at: string | null
  poll_error_count: number
  last_error_type: string | null
  queue_configuration_matches: boolean | null
}

export interface TrainingHealth {
  status: TrainingHealthStatus
  reasons: string[]
  checked_at: string
  durable_training_enabled: boolean
  worker_stale_after_seconds: number
  workers: TrainingWorkerHealth[]
  any_worker_healthy: boolean
  outbox: {
    pending_count: number
    oldest_pending_age_seconds: number | null
    failed_count: number
  }
  queued_jobs: {
    queued_over_sla: number
    running_lease_expired: number
    failed_retry_exhausted: number
    oldest_queued_age_seconds: number | null
    sla_seconds: number
  }
  registry: {
    registered_models: number
    pending_registrations: number
    failed_registrations: number
    active_inference_models: number
    artifact_verification: string
  }
  queue_configuration: { topic: string; consumer_group: string; region: string }
}

export async function fetchTrainingHealth(workspaceId: string): Promise<TrainingHealth> {
  const { data } = await apiClient.get<TrainingHealth>('/training/health', {
    params: { workspace_id: workspaceId },
  })
  return data
}
