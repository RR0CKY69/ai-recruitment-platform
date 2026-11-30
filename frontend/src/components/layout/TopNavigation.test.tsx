import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, expect, test, vi } from 'vitest'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import TopNavigation from './TopNavigation'

const { selectWorkspace, signOut } = vi.hoisted(() => ({
  selectWorkspace: vi.fn(),
  signOut: vi.fn(),
}))

vi.mock('../../features/auth/AuthContext', () => ({
  useAuth: () => ({
    user: { full_name: 'Recruiter One', email: 'recruiter@example.test' },
    selectedWorkspace: { workspace_id: 'ws-1', name: 'Workspace One', role: 'RECRUITER' },
    workspaces: [
      { workspace_id: 'ws-1', name: 'Workspace One', role: 'RECRUITER' },
      { workspace_id: 'ws-2', name: 'Workspace Two', role: 'ADMIN' },
    ],
    selectWorkspace,
    signOut,
  }),
}))

function renderNavigation() {
  return render(
    <MemoryRouter initialEntries={['/dashboard']}>
      <Routes>
        <Route path="*" element={<TopNavigation />} />
        <Route path="/candidates" element={<span>Candidate directory</span>} />
      </Routes>
    </MemoryRouter>,
  )
}

beforeEach(() => {
  selectWorkspace.mockReset()
  signOut.mockReset()
  signOut.mockResolvedValue(undefined)
})

test('submits global search to the candidate directory and supports Ctrl+K', async () => {
  const user = userEvent.setup()
  renderNavigation()
  const input = screen.getByRole('textbox', { name: 'Search workspace' })
  fireEvent.keyDown(window, { key: 'k', ctrlKey: true })
  expect(document.activeElement).toBe(input)
  await user.type(input, 'platform engineer')
  await user.click(screen.getByRole('button', { name: 'Submit workspace search' }))
  expect(await screen.findByText('Candidate directory')).toBeInTheDocument()
})

test('confirms account sign out from the profile menu', async () => {
  const user = userEvent.setup()
  renderNavigation()
  await user.click(screen.getByRole('button', { name: /Recruiter One/ }))
  await user.click(screen.getByRole('menuitem', { name: /Sign out/ }))
  expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  await user.click(screen.getByRole('alertdialog').querySelector('button:last-of-type') as HTMLButtonElement)
  await waitFor(() => expect(signOut).toHaveBeenCalledOnce())
})

test('cancels account sign out without calling the existing logout flow', async () => {
  const user = userEvent.setup()
  renderNavigation()
  await user.click(screen.getByRole('button', { name: /Recruiter One/ }))
  await user.click(screen.getByRole('menuitem', { name: /Sign out/ }))
  await user.click(screen.getByRole('alertdialog').querySelector('button:first-of-type') as HTMLButtonElement)

  expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  expect(signOut).not.toHaveBeenCalled()
})
