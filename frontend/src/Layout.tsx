import { NavLink, Outlet } from 'react-router-dom'
import { useState } from 'react'
import { useApp } from './context'
import { ErrorNote } from './ui'

const NAV = [
  { to: '/', label: 'Overview' },
  { to: '/transactions', label: 'Transaction explorer' },
  { to: '/investigation', label: 'Fraud investigation' },
  { to: '/batch', label: 'Batch analysis' },
  { to: '/performance', label: 'Model performance' },
  { to: '/settings', label: 'Settings' },
]

export default function Layout() {
  const { active, thresholds, apiError, refresh } = useApp()
  const [open, setOpen] = useState(false)
  return (
    <div className="min-h-screen md:grid md:grid-cols-[212px_1fr]">
      <aside className="border-b border-rule bg-ink text-[#c9d2dc] md:sticky md:top-0 md:h-screen md:border-b-0">
        <div className="flex items-center justify-between px-4 py-3 md:block md:py-4">
          <div>
            <div className="font-display text-[17px] font-semibold tracking-tight text-white" style={{ fontStretch: '87.5%' }}>Fraud Monitor</div>
            <div className="mt-0.5 text-[11px] text-[#8b98a7]">ANN + SMOTE research model</div>
          </div>
          <button className="btn h-8 border-[#3a4655] bg-transparent text-white md:hidden" aria-expanded={open} aria-controls="nav" onClick={() => setOpen(!open)}>
            Menu
          </button>
        </div>
        <nav id="nav" className={`${open ? 'block' : 'hidden'} px-2 pb-3 md:block`}>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === '/'} onClick={() => setOpen(false)}
              className={({ isActive }) => `block rounded px-3 py-[7px] text-[13px] ${isActive ? 'bg-[#26323f] font-medium text-white' : 'hover:bg-[#1e2a36] hover:text-white'}`}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="hidden px-4 pt-4 text-[11px] leading-4 text-[#8b98a7] md:absolute md:bottom-4 md:block">
          Research prototype. Data: ULB / Worldline public credit card dataset, September 2013. Not a production banking system.
        </div>
      </aside>

      <div className="min-w-0">
        <header className="flex flex-wrap items-center gap-x-5 gap-y-1 border-b border-rule bg-surface px-4 py-2 text-[12px] md:px-6">
          <span className="text-muted">Active model</span>
          <span className="num font-medium text-ink">{active ? `${active.id} · ${active.algorithm}, ${active.imbalance_handling}` : '–'}</span>
          {thresholds && (
            <>
              <span className="text-muted">Review ≥ <span className="num text-review">{thresholds.review_threshold.toFixed(4)}</span></span>
              <span className="text-muted">Alert ≥ <span className="num text-high">{thresholds.alert_threshold.toFixed(4)}</span></span>
              <span className="text-muted">{thresholds.source === 'validation' ? 'validated thresholds' : 'custom thresholds'}</span>
            </>
          )}
        </header>
        <main className="mx-auto max-w-[1400px] px-4 py-5 md:px-6">
          {apiError && <div className="mb-4"><ErrorNote message={apiError} onRetry={refresh} /></div>}
          <Outlet />
        </main>
      </div>
    </div>
  )
}
