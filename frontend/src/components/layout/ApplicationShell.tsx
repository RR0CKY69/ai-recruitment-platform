import type { ReactNode } from 'react'
import Sidebar from './Sidebar'
import TopNavigation from './TopNavigation'

export default function ApplicationShell({ children }: { children: ReactNode }) {
  return (
    <div className="app-shell">
      <Sidebar />
      <div className="app-content">
        <TopNavigation />
        {children}
      </div>
    </div>
  )
}
