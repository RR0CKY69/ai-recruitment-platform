import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, test, vi } from 'vitest'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import Sidebar from './Sidebar'

const { selectWorkspace } = vi.hoisted(() => ({ selectWorkspace: vi.fn() }))

vi.mock('../../features/auth/AuthContext', () => ({
  useAuth: () => ({
    selectedWorkspace: { workspace_id: 'ws-1', name: 'Workspace One', role: 'RECRUITER' },
    workspaces: [
      { workspace_id: 'ws-1', name: 'Workspace One', role: 'RECRUITER' },
      { workspace_id: 'ws-2', name: 'Workspace Two', role: 'ADMIN' },
    ],
    selectWorkspace,
  }),
}))

beforeEach(() => vi.clearAllMocks())

function renderSidebar() {
  return render(<MemoryRouter><Sidebar /></MemoryRouter>)
}

test('renders the persistent navigation without a collapse control', () => {
  const { container } = renderSidebar()
  const sidebar = container.querySelector('aside')
  expect(sidebar).toHaveClass('app-sidebar')
  expect(screen.queryByRole('button', { name: 'Collapse sidebar' })).not.toBeInTheDocument()
  expect(screen.getByRole('link', { name: 'Dashboard' }).getAttribute('title')).toBe('Dashboard')
})

test('keeps navigation links accessible and groups them by workflow', () => {
  const { container } = renderSidebar()
  expect(screen.getByRole('link', { name: 'AI Matching' })).toHaveAttribute('href', '/matching')
  expect(screen.getByRole('link', { name: 'Shortlisted' })).toHaveAttribute('href', '/shortlisted')
  expect(screen.getByRole('link', { name: 'Pipeline' })).toHaveAttribute('href', '/pipeline')
  expect(screen.getByRole('link', { name: 'Workspace & Team' })).toHaveAttribute('href', '/workspace-team')
  expect(screen.queryByRole('link', { name: 'Settings' })).not.toBeInTheDocument()
  expect(screen.getByText('Recruitment')).toBeInTheDocument()
  const collapsedLink = screen.getByRole('link', { name: 'AI Matching' })
  expect(collapsedLink).toHaveAttribute('title', 'AI Matching')
  expect(container.querySelector('aside')).toHaveClass('app-sidebar')
  expect(container.querySelector('nav')).toHaveClass('app-sidebar-nav')
  expect(screen.queryByRole('link', { name: 'ML Models' })).not.toBeInTheDocument()
})

test('keeps workspace switching in the sidebar', async () => {
  renderSidebar()
  expect(screen.getByRole('combobox', { name: 'Workspace' })).toBeInTheDocument()
  fireEvent.click(screen.getByRole('combobox', { name: 'Workspace' }))
  const option = await screen.findByRole('option', { name: 'Workspace Two' })
  expect(option).toBeInTheDocument()
  fireEvent.click(option)
  expect(selectWorkspace).toHaveBeenCalledWith({ workspace_id: 'ws-2', name: 'Workspace Two', role: 'ADMIN' })
})

test('opens and closes the mobile drawer through the shared shell event', async () => {
  const { container } = renderSidebar()
  const sidebar = container.querySelector('aside')
  await act(async () => {
    window.dispatchEvent(new CustomEvent('shell:toggle-sidebar'))
  })
  expect(sidebar).toHaveClass('sidebar-mobile-open')
  fireEvent.click(screen.getByRole('button', { name: 'Close navigation' }))
  expect(sidebar).not.toHaveClass('sidebar-mobile-open')
})

test('marks record-detail routes active on their parent navigation item', () => {
  render(
    <MemoryRouter initialEntries={['/jobs/job-1']}>
      <Routes>
        <Route path="/jobs/:jobId" element={<Sidebar />} />
      </Routes>
    </MemoryRouter>,
  )

  expect(screen.getByRole('link', { name: 'Jobs' })).toHaveAttribute('aria-current', 'page')
  expect(screen.queryByRole('link', { name: 'Job Detail' })).not.toBeInTheDocument()
})

test('keeps account actions out of the sidebar', () => {
  renderSidebar()
  expect(screen.queryByRole('button', { name: 'Sign Out' })).not.toBeInTheDocument()
})
