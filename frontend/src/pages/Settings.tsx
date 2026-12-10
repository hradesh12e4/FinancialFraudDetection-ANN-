import { useEffect, useState } from 'react'
import { api } from '../api'
import { useApp } from '../context'
import ThresholdRail from '../Rail'
import { ErrorNote, Note, PageHeader, Panel, fmtScore, useAsync } from '../ui'

export default function Settings() {
  const { models, active, thresholds, refresh } = useApp()
  const [draft, setDraft] = useState<{ review: number; alert: number } | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const ov = useAsync(() => api.overview(), [])

  useEffect(() => { if (thresholds) setDraft({ review: thresholds.review_threshold, alert: thresholds.alert_threshold }) }, [thresholds])

  const run = async (fn: () => Promise<unknown>, ok: string) => {
    setError(null); setMsg(null)
    try { await fn(); await refresh(); setMsg(ok) } catch (e) { setError((e as Error).message) }
  }

  const strat = active?.threshold_strategies_validation
  const dirty = draft && thresholds && (draft.alert !== thresholds.alert_threshold || draft.review !== thresholds.review_threshold)

  return (
    <>
      <PageHeader title="Settings" />
      {error && <div className="mb-3"><ErrorNote message={error} /></div>}
      {msg && <div role="status" className="mb-3 rounded border border-low/30 bg-low-soft px-3 py-2 text-[13px] text-low">{msg}</div>}
      <div className="grid gap-4">
        <Panel title="Risk classification thresholds" aside={active && <span className="num">{active.id}</span>}>
          {draft && thresholds && (
            <div className="grid gap-3 p-4">
              <Note>Drag a handle or focus it and use the arrow keys (Shift for larger steps). Scores at or above the alert threshold are flagged; scores between the two thresholds go to the review band. New thresholds apply to transactions scored from now on.</Note>
              <ThresholdRail review={draft.review} alert={draft.alert} histogram={ov.data?.score_histogram} onChange={setDraft} />
              <div className="flex flex-wrap items-end gap-4">
                <NumField label="Review threshold" value={draft.review} onChange={(v) => setDraft({ review: Math.min(v, draft.alert), alert: draft.alert })} tone="text-review" />
                <NumField label="Alert threshold" value={draft.alert} onChange={(v) => setDraft({ review: Math.min(draft.review, v), alert: v })} tone="text-high" />
                <div className="ml-auto flex gap-2">
                  <button className="btn" disabled={!dirty} onClick={() => setDraft({ review: thresholds.review_threshold, alert: thresholds.alert_threshold })}>Discard changes</button>
                  <button className="btn" disabled={thresholds.source === 'validation'} onClick={() => run(() => api.setThresholds({ reset_to_validated: true }), 'Thresholds reset to validated values.')}>Reset to validated</button>
                  <button className="btn btn-primary" disabled={!dirty} onClick={() => run(() => api.setThresholds({ alert_threshold: draft.alert, review_threshold: draft.review }), 'Thresholds saved.')}>Save thresholds</button>
                </div>
              </div>
              <div className="num text-[12px] text-muted">
                Validated: review {thresholds.validated.review_threshold.toFixed(4)}, alert {thresholds.validated.alert_threshold.toFixed(4)} · currently {thresholds.source === 'validation' ? 'using validated values' : 'using custom values'}
              </div>
            </div>
          )}
          {strat && (
            <div className="border-t border-rule">
              <div className="px-4 pt-3"><span className="label">Threshold options computed on the validation split</span></div>
              <div className="overflow-x-auto"><table className="tbl">
                <thead><tr><th>Strategy</th><th className="r">Threshold</th><th className="r">Val precision</th><th className="r">Val recall</th><th>Notes</th><th></th></tr></thead>
                <tbody>
                  {Object.values(strat).map((s) => (
                    <tr key={s.strategy}>
                      <td>{LABEL[s.strategy] ?? s.strategy}</td>
                      <td className="r num">{s.threshold.toFixed(4)}</td>
                      <td className="r num">{s.precision != null ? s.precision.toFixed(3) : '–'}</td>
                      <td className="r num">{s.recall != null ? s.recall.toFixed(3) : '–'}</td>
                      <td className="text-[12px] text-muted">
                        {s.strategy === 'target_recall' && `recall ≥ ${s.target}${s.feasible ? '' : ' (not reachable)'}`}
                        {s.strategy === 'min_precision' && `precision ≥ ${s.target}${s.feasible ? '' : ' (not reachable)'}`}
                        {s.strategy === 'min_cost' && `cost ${s.cost} = ${s.fp} false alerts + ${s.fn} missed (costs from config)`}
                        {s.strategy === 'max_f1' && `F1 ${s.f1?.toFixed(3)}`}
                      </td>
                      <td className="r"><button className="btn h-7" onClick={() => setDraft({ alert: s.threshold, review: Math.min(draft?.review ?? s.threshold, s.threshold) })}>Use as alert</button></td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            </div>
          )}
        </Panel>

        <Panel title="Model selection">
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead><tr><th>Model</th><th>Algorithm</th><th>Imbalance handling</th><th>Split</th><th className="r">Test AP</th><th className="r">Test recall</th><th className="r">Test precision</th><th>Calibration</th><th></th></tr></thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id} className={m.active ? 'selected' : ''}>
                    <td className="num">{m.id}</td><td>{m.algorithm}</td><td className="text-muted">{m.imbalance_handling}</td><td>{m.strategy}</td>
                    <td className="r num">{m.metrics.test.average_precision.toFixed(3)}</td>
                    <td className="r num">{m.metrics.test.recall.toFixed(3)}</td><td className="r num">{m.metrics.test.precision.toFixed(3)}</td>
                    <td className="text-[12px]">{m.calibration.method} <span className="num text-muted">ECE {fmtScore(m.calibration.test_ece_calibrated)}</span></td>
                    <td className="r">{m.active ? <span className="text-[12px] font-medium text-accent">Active</span>
                      : <button className="btn h-7" onClick={() => run(() => api.setActiveModel(m.id), `${m.id} is now the active model.`)}>Make active</button>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="px-4 py-2"><Note>Test metrics are shown for reference only; the default model and every threshold were chosen on validation data. Chronological models were trained on the earliest 70% of the dataset by time.</Note></div>
        </Panel>
      </div>
    </>
  )
}

const LABEL: Record<string, string> = { max_f1: 'Maximum F1', target_recall: 'Target recall', min_precision: 'Precision floor', min_cost: 'Minimum cost' }

function NumField({ label, value, onChange, tone }: { label: string; value: number; onChange: (v: number) => void; tone: string }) {
  const [text, setText] = useState(value.toString())
  useEffect(() => setText(value.toString()), [value])
  return (
    <label className="flex flex-col gap-1">
      <span className={`label ${tone}`}>{label}</span>
      <input className="input num w-32" inputMode="decimal" value={text} onChange={(e) => setText(e.target.value)}
        onBlur={() => { const v = Number(text); if (Number.isFinite(v) && v > 0 && v < 1) onChange(v); else setText(value.toString()) }} />
    </label>
  )
}
