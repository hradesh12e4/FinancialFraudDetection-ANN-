import { useRef, type PointerEvent as RPointerEvent, type KeyboardEvent } from 'react'
import { railPos } from './ui'

// Inverse of railPos, used when dragging a threshold handle.
function posToScore(p: number): number {
  const AX = [0, 0.001, 0.01, 0.1, 0.5, 1]
  const seg = Math.min(Math.floor(p * (AX.length - 1)), AX.length - 2)
  const f = p * (AX.length - 1) - seg
  if (seg === 0) return Math.pow(10, f * 2 - 5)
  return AX[seg] + f * (AX[seg + 1] - AX[seg])
}

const TICKS = [0.001, 0.01, 0.1, 0.5, 1]

interface Props {
  review: number
  alert: number
  histogram?: { edges: number[]; counts: number[] }
  onChange?: (v: { review: number; alert: number }) => void
  height?: number
}

/** Score axis with the score distribution drawn as stacked density and the two threshold handles. */
export default function ThresholdRail({ review, alert, histogram, onChange, height = 92 }: Props) {
  const ref = useRef<SVGSVGElement>(null)
  const W = 1000
  const top = 8
  const base = height - 26
  const maxC = histogram ? Math.max(1, ...histogram.counts) : 1

  const drag = (which: 'review' | 'alert') => (e: RPointerEvent) => {
    if (!onChange || !ref.current) return
    const svg = ref.current
    svg.setPointerCapture(e.pointerId)
    const move = (ev: PointerEvent) => {
      const r = svg.getBoundingClientRect()
      const p = Math.min(Math.max((ev.clientX - r.left) / r.width, 0.001), 0.999)
      const s = Number(posToScore(p).toPrecision(3))
      if (which === 'alert') onChange({ review: Math.min(review, s), alert: s })
      else onChange({ review: Math.min(s, alert), alert })
    }
    const up = () => { svg.removeEventListener('pointermove', move); svg.removeEventListener('pointerup', up) }
    svg.addEventListener('pointermove', move)
    svg.addEventListener('pointerup', up)
  }

  const key = (which: 'review' | 'alert') => (e: KeyboardEvent) => {
    if (!onChange) return
    const cur = which === 'alert' ? alert : review
    const step = e.shiftKey ? 0.05 : 0.005
    let next = cur
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') next = Math.min(cur + step, 0.999)
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') next = Math.max(cur - step, 0.0001)
    else return
    e.preventDefault()
    next = Number(next.toFixed(4))
    if (which === 'alert') onChange({ review: Math.min(review, next), alert: next })
    else onChange({ review: Math.min(next, alert), alert })
  }

  const handle = (which: 'review' | 'alert', v: number, color: string, label: string) => {
    const x = railPos(v) * W
    return (
      <g>
        <line x1={x} x2={x} y1={top - 4} y2={base + 6} stroke={color} strokeWidth={which === 'alert' ? 3 : 2} vectorEffect="non-scaling-stroke" />
        {onChange && (
          <rect x={x - 14} y={top - 6} width={28} height={base - top + 14} fill="transparent" style={{ cursor: 'ew-resize' }}
            tabIndex={0} role="slider" aria-label={`${label} threshold`} aria-valuemin={0} aria-valuemax={1} aria-valuenow={v}
            aria-valuetext={v.toFixed(4)} onPointerDown={drag(which)} onKeyDown={key(which)} />
        )}
      </g>
    )
  }

  return (
    <div className="w-full">
      <svg ref={ref} viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="block h-[92px] w-full touch-none select-none" role="group"
        aria-label="Risk score axis with review and alert thresholds">
        <rect x={0} y={top} width={railPos(review) * W} height={base - top} fill="var(--color-low-soft)" />
        <rect x={railPos(review) * W} y={top} width={(railPos(alert) - railPos(review)) * W} height={base - top} fill="var(--color-review-soft)" />
        <rect x={railPos(alert) * W} y={top} width={(1 - railPos(alert)) * W} height={base - top} fill="var(--color-high-soft)" />
        {histogram && histogram.counts.map((c, i) => {
          const x0 = railPos(histogram.edges[i]) * W
          const x1 = railPos(histogram.edges[i + 1]) * W
          const h = c === 0 ? 0 : Math.max(2, (Math.log10(c + 1) / Math.log10(maxC + 1)) * (base - top - 4))
          return (
            <rect key={i} x={x0 + 1} y={base - h} width={Math.max(x1 - x0 - 2, 1)} height={h} fill="var(--color-ink-2)" opacity={0.55}>
              <title>{`${histogram.edges[i]} to ${histogram.edges[i + 1]}: ${c.toLocaleString('en-GB')} transactions`}</title>
            </rect>
          )
        })}
        <line x1={0} x2={W} y1={base} y2={base} stroke="var(--color-ink)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
        {handle('review', review, 'var(--color-review)', 'Review')}
        {handle('alert', alert, 'var(--color-high)', 'Alert')}
      </svg>
      <div className="relative h-4 text-[11px] text-muted">
        <span className="num absolute left-0">0</span>
        {TICKS.map((t) => (
          <span key={t} className="num absolute -translate-x-1/2" style={{ left: `${railPos(t) * 100}%` }}>{t === 1 ? '' : t}</span>
        ))}
        <span className="num absolute right-0">1</span>
      </div>
    </div>
  )
}
