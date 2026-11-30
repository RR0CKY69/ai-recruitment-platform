import { useEffect, useRef, useState } from 'react'
import { Bell, ChevronDown, Command, Menu, Search, Settings, UserRound } from 'lucide-react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { useAuth } from '../../features/auth/AuthContext'
import ConfirmationDialog from '../shared/ConfirmationDialog'

export default function TopNavigation() {
  const { user, signOut } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [query, setQuery] = useState(() => new URLSearchParams(location.search).get('search') ?? '')
  const [accountOpen, setAccountOpen] = useState(false)
  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const [confirmSignOut, setConfirmSignOut] = useState(false)
  const [signingOut, setSigningOut] = useState(false)
  const accountRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        document.querySelector<HTMLInputElement>('[data-global-search]')?.focus()
      }
      if (event.key === 'Escape') setAccountOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      if (accountRef.current && !accountRef.current.contains(event.target as Node)) setAccountOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [])

  const submitSearch = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const value = query.trim()
    if (!value) {
      navigate('/dashboard')
      return
    }
    navigate(`/candidates?search=${encodeURIComponent(value)}`)
  }

  const handleSignOut = async () => {
    setSigningOut(true)
    try {
      await signOut()
      setConfirmSignOut(false)
      navigate('/login', { replace: true })
    } finally {
      setSigningOut(false)
    }
  }

  return (
    <header className="top-navigation">
      <button
        type="button"
        className="top-navigation-menu button-icon"
        aria-label="Open navigation"
        onClick={() => window.dispatchEvent(new CustomEvent('shell:toggle-sidebar'))}
      >
        <Menu size={18} aria-hidden="true" />
      </button>
      <form className="global-search" role="search" onSubmit={submitSearch}>
        <Search size={17} aria-hidden="true" />
        <input
          data-global-search
          aria-label="Search workspace"
          value={query}
          onChange={event => setQuery(event.target.value)}
          placeholder="Search jobs, candidates, or keywords"
        />
        <button type="submit" className="global-search-shortcut" aria-label="Submit workspace search">
          <Command size={12} aria-hidden="true" /> K
        </button>
      </form>
      <div className="top-navigation-actions">
        <button
          type="button"
          className="top-navigation-icon"
          aria-label="Notifications"
          aria-expanded={notificationsOpen}
          onClick={() => setNotificationsOpen(open => !open)}
        >
          <Bell size={18} aria-hidden="true" />
        </button>
        {notificationsOpen && (
          <div className="notifications-popover" role="status">
            <strong>Notifications</strong>
            <span>There are no notifications available for this workspace</span>
          </div>
        )}
        <div className="account-menu" ref={accountRef}>
          <button
            type="button"
            className="account-trigger"
            aria-expanded={accountOpen}
            aria-haspopup="menu"
            onClick={() => setAccountOpen(open => !open)}
          >
            <span className="account-avatar" aria-hidden="true">{initials(user?.full_name)}</span>
            <span className="account-copy">
              <strong>{user?.full_name ?? 'Account'}</strong>
              <small>{user?.email ?? 'Workspace user'}</small>
            </span>
            <ChevronDown size={15} aria-hidden="true" />
          </button>
          {accountOpen && (
            <div className="account-dropdown" role="menu">
              <Link to="/settings" role="menuitem" onClick={() => setAccountOpen(false)}><Settings size={15} /> Account settings</Link>
               <button type="button" role="menuitem" onClick={() => { setAccountOpen(false); setConfirmSignOut(true) }}><UserRound size={15} /> Sign out</button>
            </div>
          )}
        </div>
      </div>
      <ConfirmationDialog
        open={confirmSignOut}
        title="Sign out?"
        description="You will need to sign in again to access this workspace."
        confirmLabel="Sign Out"
        confirmingLabel="Signing out..."
        confirming={signingOut}
        onCancel={() => setConfirmSignOut(false)}
        onConfirm={() => void handleSignOut()}
      />
    </header>
  )
}

function initials(name?: string | null) {
  const parts = name?.trim().split(/\s+/).filter(Boolean) ?? []
  return parts.slice(0, 2).map(part => part[0]).join('').toUpperCase() || 'AR'
}
