import { useEffect, useState } from 'react'
import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard,
  Briefcase,
  Users,
  Search,
  Filter,
  Star,
  ClipboardCheck,
  GitBranch,
  Building2,
  BrainCircuit,
} from 'lucide-react'
import { useAuth } from '../../features/auth/AuthContext'
import StyledSelect from '../shared/StyledSelect'
import Brand from '../shared/Brand'

const groups = [
  {
    label: 'Workspace',
    links: [
      { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { to: '/jobs', label: 'Jobs', icon: Briefcase },
      { to: '/candidates', label: 'Candidates', icon: Users },
    ],
  },
  {
    label: 'Recruitment',
    links: [
      { to: '/matching', label: 'AI Matching', icon: Search },
      { to: '/ml-models', label: 'ML Models', icon: BrainCircuit },
      { to: '/evaluations', label: 'Evaluations', icon: ClipboardCheck },
      { to: '/shortlisted', label: 'Shortlisted', icon: Star },
      { to: '/pipeline', label: 'Pipeline', icon: GitBranch },
    ],
  },
  {
    label: 'Sourcing',
    links: [{ to: '/boolean-search', label: 'Boolean Search', icon: Filter }],
  },
  {
    label: 'Administration',
    links: [
      { to: '/workspace-team', label: 'Workspace & Team', icon: Building2 },
    ],
  },
]

export default function Sidebar() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const { workspaces = [], selectedWorkspace, selectWorkspace } = useAuth()

  useEffect(() => {
    const toggle = () => setMobileOpen(open => !open)
    window.addEventListener('shell:toggle-sidebar', toggle)
    return () => window.removeEventListener('shell:toggle-sidebar', toggle)
  }, [])

  return (
    <>
      <button
        type="button"
        className={`sidebar-mobile-scrim ${mobileOpen ? 'is-visible' : ''}`}
        aria-label="Close navigation"
        onClick={() => setMobileOpen(false)}
      />
      <aside className={`app-sidebar ${mobileOpen ? 'sidebar-mobile-open' : ''}`}>
        <div className="app-sidebar-inner">
          <div className="sidebar-brand">
            <Brand size="large" />
          </div>
          <div className="sidebar-workspace">
            <span className="sidebar-eyebrow">Workspace</span>
            <StyledSelect
              aria-label="Workspace"
              value={selectedWorkspace?.workspace_id ?? ''}
              placeholder={workspaces.length === 0 ? 'No workspace' : 'Select workspace'}
              options={workspaces.map(workspace => ({ value: workspace.workspace_id, label: workspace.name }))}
              onValueChange={value => {
                const workspace = workspaces.find(item => item.workspace_id === value)
                if (workspace) selectWorkspace(workspace)
              }}
              disabled={workspaces.length === 0}
            />
          </div>

          <nav aria-label="Primary navigation" className="app-sidebar-nav">
            {groups.map(group => (
              <section key={group.label} aria-labelledby={`navigation-${group.label.toLowerCase()}`}>
                <h2 id={`navigation-${group.label.toLowerCase()}`} className="sidebar-group-label">
                  {group.label}
                </h2>
                <div className="space-y-1">
                  {group.links.map(link => (
                    <NavLink
                      key={link.to}
                      to={link.to}
                      end={link.to === '/dashboard'}
                      aria-label={link.label}
                      title={link.label}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) => `sidebar-nav-link ${isActive ? 'is-active' : ''}`}
                    >
                      <link.icon size={16} className="shrink-0" aria-hidden="true" />
                      <span>{link.label}</span>
                    </NavLink>
                  ))}
                </div>
              </section>
            ))}
          </nav>

          <div className="sidebar-ai-footer">
            <span>AI recruiting suite</span>
            <small>Matching, evaluation, and sourcing tools for your hiring workflow.</small>
          </div>
        </div>
      </aside>
    </>
  )
}
