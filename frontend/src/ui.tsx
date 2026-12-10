import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import type { ReviewStatus, RiskLevel, Source } from './api'

// ---------- formatting ----------
export const fmtScore = (s: number | null | undefined) => (s == null ? '–' : s < 0.0001 && s > 0 ? '<0.0001' : s.toFixed(4))
export const fmtPct = (x: number | null | undefined, d = 1) => (x == null ? '–' : `${(100 * x).toFixed(d)}%`)
export const fmtAmount = (a: number) => a.toLocaleString('en-GB', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
export const fmtInt = (n: number | null | undefined) => (n == null ? '–' : n.toLocaleString('en-GB'))
export const fmtHour = (t: number) => {
  const h = Math.floor(t / 3600)
  const m = Math.floor((t % 3600) / 60)
  return `+${h}h ${String(m).padStart(2, '0')}m`
}

// ---------- data hook ----------
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const fnRef = useRef(fn)
  fnRef.current = fn
  const reload = useCallback(() => {
    setLoading(true)
    return fnRef.current()
      .then((d) => { setData(d); setError(null) })
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { reload() }, deps)
  return { data, error, loading, reload, setData }
}

// ---------- threshold rail (signature element) ----------
// Scores live on a log-like axis because almost all legitimate scores sit below 0.01.
const AXIS = [0, 0.001, 0.01, 0.1, 0.5, 1]
export function railPos(s: number): number {
  const v = Math.min(Math.max(s, 0), 1)
  for (let i = 1; i < AXIS.length; i++) {
    if (v <= AXIS[i]) {
      const lo = AXIS[i - 1], hi = AXIS[i]
      const f = lo === 0 ? (v <= 0 ? 0 : Math.max(0, (Math.log10(v) + 5) / 2)) : (v - lo) / (hi - lo)
      return ((i - 1) + (lo === 0 ? Math.min(f, 1) : f)) / (AXIS.length - 1)
    }
  }
  return 1
}

const levelColor: Record<RiskLevel, string> = { low: 'var(--color-low)', review: 'var(--color-review)', high: 'var(--color-high)' }

export function ScoreRail({ score, review, alert, level, width = 120 }: { score: number; review: number; alert: number; level: RiskLevel; width?: number }) {
  const x = railPos(score) * width
  return (
    <svg width={width} height={14} role="img" aria-label={`risk score ${fmtScore(score)}; review at ${review.toFixed(3)}, alert at ${alert.toFixed(3)}`} className="shrink-0">
      <line x1={0} x2={width} y1={7} y2={7} stroke="var(--color-rule-strong)" strokeWidth={1} />
      <line x1={railPos(review) * width} x2={railPos(review) * width} y1={2} y2={12} stroke="var(--color-review)" strokeWidth={1} />
      <line x1={railPos(alert) * width} x2={railPos(alert) * width} y1={1} y2={13} stroke="var(--color-high)" strokeWidth={1.5} />
      <circle cx={Math.min(Math.max(x, 3.5), width - 3.5)} cy={7} r={3.5} fill={levelColor[level]} stroke="#fff" strokeWidth={1} />
    </svg>
  )
}

export function ScoreCell({ score, review, alert, level }: { score: number; review: number; alert: number; level: RiskLevel }) {
  return (
    <span className="inline-flex items-center gap-2">
      <ScoreRail score={score} review={review} alert={alert} level={level} width={96} />
      <span className="num w-[58px] text-right">{fmtScore(score)}</span>
    </span>
  )
}

// ---------- badges (colour + text + shape, never colour alone) ----------
const LEVEL: Record<RiskLevel, { label: string; cls: string; glyph: string }> = {
  high: { label: 'Alert', cls: 'bg-high-soft text-high border-high/30', glyph: '▲' },
  review: { label: 'Review', cls: 'bg-review-soft text-review border-review/30', glyph: '◆' },
  low: { label: 'Low', cls: 'bg-low-soft text-low border-low/30', glyph: '●' },
}
export function RiskBadge({ level }: { level: RiskLevel }) {
  const l = LEVEL[level]
  return (
    <span className={`inline-flex items-center gap-1 rounded-[3px] border px-1.5 py-[1px] text-[12px] font-medium ${l.cls}`}>
      <span aria-hidden className="text-[9px]">{l.glyph}</span>{l.label}
    </span>
  )
}

const REVIEW: Record<ReviewStatus, { label: string; cls: string }> = {
  unreviewed: { label: 'Unreviewed', cls: 'text-muted' },
  confirmed_fraud: { label: 'Confirmed fraud', cls: 'text-high font-medium' },
  legitimate: { label: 'Cleared', cls: 'text-low font-medium' },
  escalated: { label: 'Escalated', cls: 'text-review font-medium' },
}
export function ReviewBadge({ status }: { status: ReviewStatus }) {
  return <span className={`text-[12px] ${REVIEW[status].cls}`}>{REVIEW[status].label}</span>
}
export const reviewLabel = (s: ReviewStatus) => REVIEW[s].label

export function SourceTag({ source }: { source: Source }) {
  if (source === 'replay')
    return <span className="rounded-[3px] bg-sim-soft px-1.5 py-[1px] text-[11px] font-medium text-sim" title="Held-out record from the public dataset, replayed">Replay</span>
  return <span className="text-[12px] text-muted">{source === 'batch' ? 'CSV batch' : 'API'}</span>
}

export function DatasetLabel({ label }: { label: number | null }) {
  if (label == null) return <span className="text-muted">–</span>
  return label === 1
    ? <span className="text-[12px] font-medium text-high">Fraud</span>
    : <span className="text-[12px] text-muted">Legit</span>
}

// ---------- layout primitives ----------
export function Panel({ title, aside, children, className = '' }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      {title && (
        <header className="panel-head">
          <h2 className="panel-title">{title}</h2>
          {aside && <div className="text-[12px] text-muted">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'high' | 'review' }) {
  return (
    <div className="min-w-0 px-4 py-3">
      <div className="label">{label}</div>
      <div className={`num mt-1 text-[22px] leading-7 font-medium ${tone === 'high' ? 'text-high' : tone === 'review' ? 'text-review' : 'text-ink'}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[12px] text-muted">{sub}</div>}
    </div>
  )
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <h1 className="text-[22px] font-semibold leading-tight">{title}</h1>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </div>
  )
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex items-start justify-between gap-3 rounded border border-high/30 bg-high-soft px-3 py-2 text-[13px] text-high">
      <span>{message}</span>
      {onRetry && <button className="btn h-7" onClick={onRetry}>Retry</button>}
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="px-4 py-10 text-center">
      <div className="font-medium text-ink-2">{title}</div>
      {children && <div className="mx-auto mt-1 max-w-md text-[13px] text-muted">{children}</div>}
    </div>
  )
}

export function Loading() {
  return <div className="px-4 py-8 text-[13px] text-muted" aria-live="polite">Loading…</div>
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="text-[12px] leading-5 text-muted">{children}</p>
}
