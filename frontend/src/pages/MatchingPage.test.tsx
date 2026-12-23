import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('../features/auth/AuthContext', () => ({ useAuth: () => ({ selectedWorkspace: { workspace_id: 'ws-1' }, loading: false }) }))
vi.mock('../services/apiClient', () => ({ apiClient: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }))

import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation, useNavigate } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { apiClient } from '../services/apiClient'
import MatchingPage from './MatchingPage'

function NavProbe() {
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <span data-testid="current-search">{location.search}</span>
      <button type="button" onClick={() => navigate(-1)}>Go back</button>
      <button type="button" onClick={() => navigate(1)}>Go forward</button>
    </>
  )
}

const wrap = (entry?: string) => {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <MemoryRouter initialEntries={entry ? [entry] : ['/matching']}>
      <QueryClientProvider client={qc}>
        <MatchingPage />
        <NavProbe />
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

const jobData = [
  {
    id: 'j1',
    title: 'Job A',
    status: 'OPEN',
    location: 'Remote',
    description: 'Build software',
    required_skills: ['python'],
    minimum_experience_years: 3,
    employment_type: 'FULL_TIME',
    candidate_count: 1,
  },
  {
    id: 'j2',
    title: 'Job B',
    status: 'OPEN',
    location: 'Remote',
    description: 'Design systems',
    required_skills: ['figma'],
    minimum_experience_years: 2,
    employment_type: 'FULL_TIME',
    candidate_count: 1,
  },
]
const matchData = [{
  job_id: 'j1',
  candidate_id: 'c1',
  candidate_name: 'Alice',
  current_title: 'Dev',
  tfidf_similarity: 0.8,
  skill_coverage: 0.5,
  experience_compatibility: 'Meets minimum',
  location_compatibility: 'Exact match',
  semantic_similarity: null,
  hybrid_score: null,
  explanation: {
    matched_skills: ['python'],
    related_skills: ['docker'],
    missing_skills: ['django'],
    skill_match_details: [
      { required: 'python', candidate: 'python', status: 'matched', reason: 'Exact skill match.' },
      { required: 'docker', candidate: 'kubernetes', status: 'related', reason: 'Related skill family.' },
      { required: 'django', candidate: null, status: 'missing', reason: 'No candidate skill supplied.' },
    ],
  },
}]

const capabilitiesData = {
  workspace_id: 'ws-1',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline (unchanged)', module: 'ml_project.matching.match_candidates' },
  registry: { model_version_id: 'suitability-rf__0.1.1-exp' },
  capabilities: [
    { key: 'suitability', name: 'Suitability Prediction', purpose: 'Estimate suitability.', method: 'RandomForestClassifier', state: 'experimental', trained: true, evaluated: true, integration: 'on demand', limitations: ['Probabilities are uncalibrated.'], details: {} },
    { key: 'ranking', name: 'Candidate Ranking', purpose: 'Order candidates.', method: 'Learning-to-rank contract', state: 'not_trained', trained: false, evaluated: false, integration: 'readiness only', limitations: [], details: {} },
    { key: 'segmentation', name: 'Candidate Segmentation', purpose: 'Group profiles.', method: 'K-Means', state: 'experimental', trained: false, evaluated: false, integration: 'on demand', limitations: [], details: {} },
    { key: 'semantic_matching', name: 'Semantic Resume Matching', purpose: 'Semantic similarity.', method: 'Sentence Transformers', state: 'unavailable_dependency', trained: false, evaluated: false, integration: 'boundary', limitations: ['Dependency not installed.'], details: {} },
    { key: 'time_to_hire', name: 'Time-to-Hire Prediction', purpose: 'Estimate fill time.', method: 'RandomForestRegressor (contract only)', state: 'blocked_insufficient_data', trained: false, evaluated: false, integration: 'readiness only', limitations: [], details: {} },
  ],
}
const candidateDetail = {
  candidate_id: 'c1',
  full_name: 'Alice',
  current_title: 'Dev',
  location: 'Remote',
  experience_years: 4,
  summary: 'Builds reliable software systems.',
  skills: [{ name: 'python', normalized_name: 'python', years_experience: 4 }],
  sources: [],
  associated_jobs: [],
}

const timeToHireData = {
  capability: 'time_to_hire',
  state: 'insufficient_history',
  prediction_available: false,
  metrics: {
    total_jobs_with_open_event: 0,
    total_jobs_with_fill_event: 0,
    jobs_with_complete_history: 0,
    median_time_to_fill_days: null,
    mean_time_to_fill_days: null,
    filled_jobs_included: 0,
    open_job_ages: [],
    stage_duration_distributions: [],
  },
  coverage: {
    jobs_total: 1,
    jobs_with_lifecycle_events: 0,
    jobs_missing_open_event: 1,
    jobs_missing_fill_event: 1,
    complete_records: 0,
    coverage_percentage: 0,
  },
  blockers: ['No jobs have both recorded OPENED and FILLED events.'],
}

beforeEach(() => {
  vi.resetAllMocks()
})

function mockWorkspaceReads({
  results = matchData,
}: {
  results?: typeof matchData
} = {}) {
  vi.mocked(apiClient.get).mockImplementation(async (url: string) => {
    if (url === '/jobs') return { data: jobData } as never
    if (url === '/matching') return { data: results } as never
    if (url === '/shortlists') return { data: [] } as never
    if (url === '/candidates/c1') return { data: candidateDetail } as never
    if (url === '/matching/capabilities') return { data: capabilitiesData } as never
    if (url === '/matching/ranking/readiness') return { data: { state: 'not_trained', feasible_now: false, reason: 'Test readiness' } } as never
    if (url === '/matching/semantic/status') return { data: { capability: 'semantic_matching', state: 'unavailable_dependency', provider_module: 'sentence_transformers', model_name: 'test', dependency_available: false, model_weights_available: false, available: false, evaluated: false, evaluation_status: 'not_evaluated', baseline: 'tfidf-cosine', install_hint: 'test', weights_error: null, resource_note: null } } as never
    if (url === '/matching/time-to-hire/analytics') return { data: timeToHireData } as never
    throw new Error(`Unexpected GET ${url}`)
  })
}

async function selectJob() {
  const user = userEvent.setup()
  await user.click(await screen.findByRole('combobox', { name: 'Job' }))
  await user.click(await screen.findByRole('option', { name: 'Job A' }))
}

test('enables Run Matching after job selection and calls matching API', async () => {
  mockWorkspaceReads()
  vi.mocked(apiClient.post).mockResolvedValueOnce({ data: [] } as never)
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()

  const runButton = screen.getByRole('button', { name: 'Run matching' })
  expect(runButton).not.toBeDisabled()

  fireEvent.click(runButton)
  await waitFor(() => expect(apiClient.post).toHaveBeenCalledWith('/matching/run', {
    workspace_id: 'ws-1',
    job_id: 'j1',
  }))
})

test('displays stored matching results', async () => {
  mockWorkspaceReads()
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  await screen.findByRole('button', { name: 'Select Alice' })
  expect(screen.getAllByText('80%').length).toBeGreaterThan(0)
  expect(screen.getAllByText('50%').length).toBeGreaterThan(0)
  expect(screen.getAllByText('Meets minimum').length).toBeGreaterThan(0)
  expect(screen.getAllByText('Exact match').length).toBeGreaterThan(0)
  expect(screen.getByText('1 matched')).toBeInTheDocument()
  expect(screen.getByText('1 related')).toBeInTheDocument()
  expect(screen.getByText('1 missing')).toBeInTheDocument()
})

test('shows the candidate explanation in the persistent detail panel', async () => {
  mockWorkspaceReads()
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  await screen.findByRole('button', { name: 'Select Alice' })

  fireEvent.click(screen.getByRole('button', { name: 'Select Alice' }))

  expect(screen.getByRole('complementary', { name: 'Details for Alice' })).toBeInTheDocument()
  expect(screen.getAllByText('TF-IDF similarity').length).toBeGreaterThan(0)
  expect(screen.getAllByText('Textual overlap between the job description and candidate profile.').length).toBeGreaterThan(0)
})

test('empty results', async () => {
  mockWorkspaceReads({ results: [] })
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  await waitFor(() => expect(screen.getByText('No stored matching results for this job')).toBeInTheDocument())
  const runButton = screen.getByRole('button', { name: 'Run matching' })
  expect(runButton).not.toBeDisabled()
})

test('shows one compact start state before a job is selected', async () => {
  mockWorkspaceReads()
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  expect(await screen.findByRole('heading', { name: 'Select a job to begin' })).toBeInTheDocument()
  expect(screen.getByText(/matching analyzes candidates already assigned to the selected job/i)).toBeInTheDocument()
})

test('stored matching API failure is visible', async () => {
  mockWorkspaceReads()
  const base = vi.mocked(apiClient.get).getMockImplementation()!
  vi.mocked(apiClient.get).mockImplementation(async (url: string, config?: any) => {
    if (url === '/matching') throw new Error('fail')
    return base(url, config)
  })
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  await waitFor(() => expect(screen.getByText('Failed to load matching results.')).toBeInTheDocument())
})

test('run matching API failure is visible', async () => {
  mockWorkspaceReads()
  vi.mocked(apiClient.post).mockRejectedValueOnce(Object.assign(new Error('fail'), {
    isAxiosError: true,
    response: { status: 400, data: { detail: 'Job not found in workspace.' } },
  }))
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  fireEvent.click(screen.getByRole('button', { name: 'Run matching' }))
  await waitFor(() => expect(screen.getByText('Job not found in workspace.')).toBeInTheDocument())
})

test('shortlists a matched candidate', async () => {
  mockWorkspaceReads()
  vi.mocked(apiClient.post).mockResolvedValueOnce({ data: {}, status: 201 } as never)
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await selectJob()
  await screen.findByRole('button', { name: 'Select Alice' })
  fireEvent.click(screen.getByRole('button', { name: 'Shortlist' }))
  await waitFor(() => expect(apiClient.post).toHaveBeenCalledWith('/shortlists', {
    workspace_id: 'ws-1',
    job_id: 'j1',
    candidate_id: 'c1',
  }))
  expect(await screen.findByText('Candidate added to the shortlist.')).toBeInTheDocument()
  expect(apiClient.post).toHaveBeenCalledTimes(1)
})

test('renders the redesigned Additional ML capability cards', async () => {
  mockWorkspaceReads()
  wrap()
  await screen.findByRole('combobox', { name: 'Job' })
  await screen.findByRole('region', { name: 'AI Matching Capabilities' })
  expect(await screen.findByText('Suitability Prediction')).toBeInTheDocument()
  expect(screen.getByText('Candidate Ranking')).toBeInTheDocument()
  expect(screen.getByText('Candidate Segmentation')).toBeInTheDocument()
  expect(screen.getByText('Semantic Resume Matching')).toBeInTheDocument()
  expect(screen.getByText('Time-to-Hire Prediction')).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: 'Model output' })).not.toBeInTheDocument()
})

test('keeps TF-IDF matching usable when capability readiness fails', async () => {
  mockWorkspaceReads()
  const base = vi.mocked(apiClient.get).getMockImplementation()!
  vi.mocked(apiClient.get).mockImplementation(async (url, config) => {
    if (url === '/matching/capabilities') throw new Error('capability service unavailable')
    return base(url, config)
  })

  wrap()

  expect(await screen.findByRole('heading', { name: 'Recruitment matching' })).toBeInTheDocument()
  expect(await screen.findByText('Could not load ML capability status')).toBeInTheDocument()
  await selectJob()
  expect(screen.getAllByText('Alice').length).toBeGreaterThan(0)
  expect(screen.getAllByText('80%').length).toBeGreaterThan(0)
})
test('selects a valid job from the ?job= parameter on load', async () => {
  mockWorkspaceReads()
  wrap('/matching?job=j1')
  await screen.findByRole('region', { name: 'Job matching overview' })
  await waitFor(() => expect(screen.getByRole('combobox', { name: 'Job' })).toHaveTextContent('Job A'))
  expect(apiClient.get).toHaveBeenCalledWith('/matching', { params: { workspace_id: 'ws-1', job_id: 'j1' } })
  expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j1')
})

test('updating the job selection updates the ?job= URL parameter', async () => {
  mockWorkspaceReads()
  wrap()
  const user = userEvent.setup()
  await user.click(await screen.findByRole('combobox', { name: 'Job' }))
  await user.click(await screen.findByRole('option', { name: 'Job A' }))
  await waitFor(() => expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j1'))
  await user.click(screen.getByRole('combobox', { name: 'Job' }))
  await user.click(await screen.findByRole('option', { name: 'Job B' }))
  await waitFor(() => expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j2'))
})

test('browser back and forward keep the selection in sync with the URL', async () => {
  mockWorkspaceReads()
  wrap('/matching?job=j1')
  const user = userEvent.setup()
  await user.click(await screen.findByRole('combobox', { name: 'Job' }))
  await user.click(await screen.findByRole('option', { name: 'Job B' }))
  await waitFor(() => expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j2'))

  fireEvent.click(screen.getByRole('button', { name: 'Go back' }))
  await waitFor(() => expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j1'))
  expect(screen.getByRole('combobox', { name: 'Job' })).toHaveTextContent('Job A')

  fireEvent.click(screen.getByRole('button', { name: 'Go forward' }))
  await waitFor(() => expect(screen.getByTestId('current-search')).toHaveTextContent('?job=j2'))
  expect(screen.getByRole('combobox', { name: 'Job' })).toHaveTextContent('Job B')
})

test('shows a clear message when the ?job= parameter is not in the workspace', async () => {
  mockWorkspaceReads()
  wrap('/matching?job=unknown-1')
  expect(await screen.findByText(/not available in the current workspace/i)).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: 'Job matching overview' })).not.toBeInTheDocument()
  expect(await screen.findByRole('combobox', { name: 'Job' })).toBeInTheDocument()
  expect(vi.mocked(apiClient.get)).toHaveBeenCalledWith('/matching', { params: { workspace_id: 'ws-1', job_id: 'unknown-1' } })
})

test('a foreign job parameter keeps every request workspace-scoped', async () => {
  mockWorkspaceReads()
  wrap('/matching?job=j-foreign')
  expect(await screen.findByText(/not available in the current workspace/i)).toBeInTheDocument()
  const workspaceCalls = vi.mocked(apiClient.get).mock.calls.filter(([url]) => url === '/jobs' || url === '/matching' || url === '/shortlists')
  expect(workspaceCalls.length).toBeGreaterThan(0)
  for (const [, config] of workspaceCalls) {
    expect((config as { params?: { workspace_id?: string } } | undefined)?.params?.workspace_id).toBe('ws-1')
  }
  expect(screen.queryByText('Bob')).not.toBeInTheDocument()
})

test('without a ?job= parameter the page stays in its start state and issues no matching request', async () => {
  mockWorkspaceReads()
  wrap()
  expect(await screen.findByRole('heading', { name: 'Select a job to begin' })).toBeInTheDocument()
  await waitFor(() => {
    expect(vi.mocked(apiClient.get).mock.calls.filter(([url]) => url === '/matching').length).toBe(0)
  })
})
