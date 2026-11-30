import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('../../services/apiClient', () => ({
  apiClient: { get: vi.fn(), post: vi.fn() },
}))

import {
  fetchLifecycleTimeline,
  fetchSemanticStatus,
  predictSuitability,
} from './aiApi'
import type {
  LifecycleTimeline,
  SemanticStatusResponse,
  SuitabilityResponse,
} from './aiApi'
import { apiClient } from '../../services/apiClient'

// These are offline contract tests: they assert the frontend interfaces keep every
// field the FastAPI serializers actually return, including nullable ones.
beforeEach(() => {
  vi.clearAllMocks()
})

const getClient = () => vi.mocked(apiClient.get)
const postClient = () => vi.mocked(apiClient.post)

const lifecycleFixture: LifecycleTimeline = {
  job_id: 'job-1',
  workspace_id: 'ws-1',
  available: true,
  message: null,
  events: [
    {
      kind: 'job',
      event_type: 'OPENED',
      occurred_at: '2026-11-01T09:00:00Z',
      actor_id: 'user-1',
    },
    {
      kind: 'stage',
      event_type: 'STAGE_TRANSITION',
      occurred_at: '2026-11-02T10:00:00Z',
      from_stage: null,
      to_stage: null,
      candidate_id: null,
      actor_id: null,
    },
  ],
}

const semanticStatusFixture: SemanticStatusResponse = {
  capability: 'semantic_matching',
  state: 'unavailable_dependency',
  provider_module: 'sentence_transformers',
  model_name: 'sentence-transformers/all-MiniLM-L6-v2',
  dependency_available: false,
  model_weights_available: false,
  available: false,
  evaluated: false,
  evaluation_status: 'not_evaluated',
  baseline: 'tfidf-cosine (unchanged, remains production matching)',
  install_hint: 'pip install -e ".[semantic]"',
  weights_error: "'sentence_transformers' is not installed",
  resource_note: null,
  provisioning_instructions: null,
  evaluation_report: { status: 'not_evaluated' },
}

test('lifecycle events keep actor_id on job and stage events, including null', async () => {
  getClient().mockResolvedValueOnce({ data: lifecycleFixture } as never)

  const timeline = await fetchLifecycleTimeline('ws-1', 'job-1')

  const [jobEvent, stageEvent] = timeline.events
  expect(jobEvent.kind).toBe('job')
  expect(jobEvent.actor_id).toBe('user-1')
  expect(stageEvent.kind).toBe('stage')
  expect(stageEvent.from_stage).toBeNull()
  expect(stageEvent.to_stage).toBeNull()
  expect(stageEvent.candidate_id).toBeNull()
  expect(stageEvent.actor_id).toBeNull()
  expect(getClient()).toHaveBeenCalledWith('/matching/time-to-hire/timeline', {
    params: { workspace_id: 'ws-1', job_id: 'job-1' },
  })
})

test('semantic status exposes provisioning instructions without a cast', async () => {
  getClient().mockResolvedValueOnce({ data: semanticStatusFixture } as never)

  const status = await fetchSemanticStatus('ws-1')

  const provisioning: string | null = status.provisioning_instructions
  expect(provisioning).toBeNull()
  expect(status.install_hint).toBe('pip install -e ".[semantic]"')
  expect(getClient()).toHaveBeenCalledWith('/matching/semantic/status', {
    params: { workspace_id: 'ws-1' },
  })

  getClient().mockResolvedValueOnce({
    data: { ...semanticStatusFixture, provisioning_instructions: 'python scripts/provision_semantic_model.py' },
  } as never)
  const provisioned = await fetchSemanticStatus('ws-1')
  expect(provisioned.provisioning_instructions).toBe('python scripts/provision_semantic_model.py')
})

test('suitability signals type location compatibility as nullable and handle null safely', async () => {
  const response: SuitabilityResponse = {
    capability: 'suitability',
    state: 'experimental',
    model_version_id: 'suitability-rf__0.1.1-exp',
    algorithm: 'random_forest',
    lifecycle_status: 'experimental',
    dataset_fingerprint: '33dbf93b',
    feature_schema_version: '2.1',
    feature_columns: [],
    validation_strategy: 'GroupKFold',
    fold_count: 5,
    cross_validation_metrics: { macro_f1: 0.74 },
    artifact_sha256: 'abc',
    predictions: [{
      candidate_id: 'c1',
      candidate_name: 'Alice',
      predicted_label: 2,
      predicted_class: 'Suitable',
      class_probabilities: { Suitable: 0.9 },
      expected_relevance: 1.9,
      max_probability: 0.9,
      signals: {
        matched_skills: ['python'],
        missing_skills: [],
        skill_coverage_percent: 100,
        experience_gap: null,
        experience_unknown: true,
        tfidf_similarity: 0.5,
        location_compatibility: null,
      },
      rationale: [],
    }],
    class_labels: { '0': 'Not suitable', '1': 'Partially suitable', '2': 'Suitable' },
    uncalibrated_probabilities: true,
    human_review_required: true,
    warnings: [],
  }

  // A location the backend cannot resolve serializes as null; the nullable type must accept it
  // and consumers must degrade it safely to the backend's own "Unknown" value.
  const prediction = response.predictions[0]
  expect(prediction.signals.location_compatibility).toBeNull()
  expect(prediction.signals.location_compatibility ?? 'Unknown').toBe('Unknown')

  postClient().mockResolvedValueOnce({ data: response } as never)
  const result = await predictSuitability('ws-1', 'job-1')
  expect(result.predictions[0].signals.location_compatibility).toBeNull()
})
