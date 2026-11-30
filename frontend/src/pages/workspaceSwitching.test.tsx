import React, { useState, createContext } from 'react'
import { vi, beforeEach } from 'vitest'

const WsContext = createContext('ws-1')
;(globalThis as any).__WsContext = WsContext

vi.mock('../services/apiClient', () => ({
  apiClient: { get: vi.fn(), post: vi.fn(), delete: vi.fn(), put: vi.fn() },
}))
vi.mock('../features/auth/AuthContext', () => ({
  useAuth: () => {
    const id = React.useContext((globalThis as any).__WsContext)
    return { selectedWorkspace: { workspace_id: id }, loading: false }
  },
}))

import { act, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { apiClient } from '../services/apiClient'
import ShortlistsPage from './ShortlistsPage'
import MatchingPage from './MatchingPage'

function Wrapper({ children }: { children: React.ReactNode }) {
  const [ws, setWs] = useState('ws-1')
  ;(globalThis as any).__setWs = setWs
  return <WsContext.Provider value={ws}>{children}</WsContext.Provider>
}

beforeEach(() => {
  (apiClient.get as any).mockReset()
  ;(globalThis as any).__wsSet = undefined
})

test('Workspace switching', async () => {
  (apiClient.get as any).mockImplementation((url: string, opts: any) => {
    const ws = opts?.params?.workspace_id
    if (url === '/shortlists') {
      if (ws === 'ws-1') return Promise.resolve({ data: [{ shortlist_id: 's1', job_id: 'j1', candidate_id: 'c1', job_title: 'Job A', candidate_name: 'Alice', current_title: 'Dev', status: 'ACTIVE' }] })
      if (ws === 'ws-2') return Promise.resolve({ data: [{ shortlist_id: 's2', job_id: 'j2', candidate_id: 'c2', job_title: 'Job B', candidate_name: 'Bob', current_title: 'QA', status: 'ACTIVE' }] })
    }
    return Promise.resolve({ data: [] })
  })
  const qc = new QueryClient()
  render(<MemoryRouter><QueryClientProvider client={qc}><Wrapper><ShortlistsPage /></Wrapper></QueryClientProvider></MemoryRouter>)
  await waitFor(() => expect(screen.getByText('Alice')).toBeTruthy())
  act(() => (globalThis as any).__setWs('ws-2'))
  await waitFor(() => expect(screen.getByText('Bob')).toBeTruthy())
  expect(screen.queryByText('Alice')).toBeNull()
})

const minimalCatalog = {
  workspace_id: 'ws-2',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline (unchanged)', module: 'ml_project.matching.match_candidates' },
  registry: { model_version_id: null },
  capabilities: [],
}
const minimalSemantic = {
  capability: 'semantic_matching', state: 'unavailable_dependency', provider_module: 'sentence_transformers',
  model_name: 'test', dependency_available: false, model_weights_available: false, available: false,
  evaluated: false, evaluation_status: 'not_evaluated', baseline: 'tfidf-cosine',
  install_hint: 'test', weights_error: null, resource_note: null,
}
const minimalTth = {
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
  coverage: { jobs_total: 0, jobs_with_lifecycle_events: 0, jobs_missing_open_event: 0, jobs_missing_fill_event: 0, complete_records: 0, coverage_percentage: 0 },
  blockers: ['Prediction remains unavailable; this endpoint reports descriptive analytics only.'],
}

test('Matching Center does not retain a stale job selection after workspace switching', async () => {
  (apiClient.get as any).mockImplementation((url: string, opts: any) => {
    const ws = opts?.params?.workspace_id
    if (url === '/jobs') {
      if (ws === 'ws-1') return Promise.resolve({ data: [{ id: 'j1', title: 'Job A', status: 'OPEN', location: 'Remote', description: 'a', required_skills: ['python'], minimum_experience_years: 1, employment_type: 'FULL_TIME', candidate_count: 1 }] })
      if (ws === 'ws-2') return Promise.resolve({ data: [{ id: 'j2', title: 'Job B', status: 'OPEN', location: 'Remote', description: 'b', required_skills: ['figma'], minimum_experience_years: 1, employment_type: 'FULL_TIME', candidate_count: 1 }] })
    }
    if (url === '/matching/capabilities') return Promise.resolve({ data: minimalCatalog })
    if (url === '/matching/ranking/readiness') return Promise.resolve({ data: { state: 'not_trained', feasible_now: false, reason: 'Test readiness' } })
    if (url === '/matching/semantic/status') return Promise.resolve({ data: minimalSemantic })
    if (url === '/matching/time-to-hire/analytics') return Promise.resolve({ data: minimalTth })
    return Promise.resolve({ data: [] })
  })
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <MemoryRouter initialEntries={['/matching?job=j1']}>
      <QueryClientProvider client={qc}>
        <Wrapper><MatchingPage /></Wrapper>
      </QueryClientProvider>
    </MemoryRouter>,
  )
  await waitFor(() => expect(screen.getAllByText('Job A').length).toBeGreaterThan(0))
  const callsBefore = (apiClient.get as any).mock.calls.length

  act(() => (globalThis as any).__setWs('ws-2'))
  await waitFor(() => expect(screen.getByText(/not available in the current workspace/i)).toBeTruthy())
  await waitFor(() => expect(screen.queryAllByText('Job A').length).toBe(0))

  const workspaceCalls = ((apiClient.get as any).mock.calls as Array<[string, { params?: { workspace_id?: string } } | undefined]>)
    .slice(callsBefore)
    .filter(([url]) => url === '/jobs' || url === '/matching' || url === '/shortlists')
  expect(workspaceCalls.length).toBeGreaterThan(0)
  for (const [, config] of workspaceCalls) {
    expect(config?.params?.workspace_id).toBe('ws-2')
  }
})