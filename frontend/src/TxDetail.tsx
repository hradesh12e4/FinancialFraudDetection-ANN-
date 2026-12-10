import { useEffect, useState } from 'react'
import { api, FEATURES, type Explanation, type ReviewStatus, type TxDetail as Detail } from './api'
import { DatasetLabel, ErrorNote, Loading, Note, ReviewBadge, RiskBadge, ScoreRail, SourceTag, fmtAmount, fmtHour, fmtScore } from './ui'

const ACTIONS: { status: ReviewStatus; label: string; cls: string }[] = [
  { status: 'confirmed_fraud', label: 'Confirm fraud', cls: 'border-high/40 text-high' },
  { status: 'legitimate', label: 'Clear as legitimate', cls: 'border-low/40 text-low' },
  { status: 'escalated', label: 'Escalate', cls: 'border-review/40 text-review' },
  { status: 'unreviewed', label: 'Reset', cls: '' },
]

export default function TxDetail({ id, onChanged, showExplanation = true }: { id: number; onChanged?: () => void; showExplanation?: boolean }) {
  const [tx, setTx] = useState<Detail | null>(null)
  const [exp, setExp] = useState<Explanation | null>(null)
  const [note, setNote] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [expError, setExpError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setTx(null); setExp(null); setError(null); setExpError(null)
    api.transaction(id).then((t) => { setTx(t); setNote(t.analyst_note ?? '') }).catch((e) => setError(e.message))
    if (showExplanation) api.explain(id).then(setExp).catch((e) => setExpError(e.message))
  }, [id, showExplanation])

  const save = async (status: ReviewStatus) => {
    setSaving(true)
    try {
      setTx(await api.review(id, status, note || undefined))
      onChanged?.()
    } catch (e) { setError((e as Error).message) } finally { setSaving(false) }
  }

  if (error) return <div className="p-4"><ErrorNote message={error} /></div>
  if (!tx) return <Loading />
  const maxAbs = exp ? Math.max(...exp.contributions.map((c) => Math.abs(c.contribution)), 1e-9) : 1

  return (
    <div className="grid gap-4 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="label">Transaction {tx.id} · amount</div>
          <div className="num mt-1 text-[24px] font-medium leading-7">{fmtAmount(tx.amount)}</div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[12px] text-muted">
            <SourceTag source={tx.source} />
            <span className="num">dataset time {fmtHour(tx.time_feature)}</span>
            {tx.dataset_row != null && <span className="num">dataset row {tx.dataset_row}</span>}
            {tx.source === 'replay' && <span>label in dataset: <DatasetLabel label={tx.dataset_label} /></span>}
          </div>
        </div>
        <div className="sm:text-right">
          <RiskBadge level={tx.risk_level} />
          <div className="mt-2"><ScoreRail score={tx.risk_score} review={tx.review_threshold} alert={tx.alert_threshold} level={tx.risk_level} width={200} /></div>
          <div className="num mt-1 text-[12px] text-muted">
            risk score {fmtScore(tx.risk_score)} · alert ≥ {tx.alert_threshold.toFixed(4)}
          </div>
          {tx.calibrated_probability != null && (
            <div className="num text-[12px] text-muted" title="Validation-calibrated probability under the dataset's fraud prevalence">
              calibrated probability {fmtScore(tx.calibrated_probability)}
            </div>
          )}
          <div className="num text-[11px] text-muted">{tx.model_id}</div>
        </div>
      </div>

      <section aria-label="Analyst review" className="rounded border border-rule p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="label">Analyst review</span>
          <span>Current: <ReviewBadge status={tx.review_status} /></span>
        </div>
        <label className="sr-only" htmlFor={`note-${tx.id}`}>Analyst note</label>
        <textarea id={`note-${tx.id}`} className="input h-16 w-full py-1.5" placeholder="Note for the case file (optional)" value={note} onChange={(e) => setNote(e.target.value)} maxLength={2000} />
        <div className="mt-2 flex flex-wrap gap-2">
          {ACTIONS.map((a) => (
            <button key={a.status} className={`btn ${a.cls}`} disabled={saving || (a.status === tx.review_status && note === (tx.analyst_note ?? ''))} onClick={() => save(a.status)}>
              {a.label}
            </button>
          ))}
        </div>
        {tx.reviewed_at && <Note>Last updated {new Date(tx.reviewed_at).toLocaleString()}</Note>}
      </section>

      {showExplanation && (
        <section aria-label="Prediction explanation">
          <div className="mb-1 flex items-baseline justify-between">
            <span className="label">Feature contributions to this score (SHAP)</span>
            {exp && <span className="num text-[11px] text-muted">base {fmtScore(exp.base_value)} → score {fmtScore(exp.risk_score)}</span>}
          </div>
          {expError && <ErrorNote message={expError} />}
          {!exp && !expError && <Loading />}
          {exp && (
            <>
              <div className="overflow-x-auto"><table className="tbl">
                <thead><tr><th>Feature</th><th className="r">Value</th><th>Pushes score</th><th className="r">Contribution</th></tr></thead>
                <tbody>
                  {exp.contributions.map((c) => {
                    const w = (Math.abs(c.contribution) / maxAbs) * 50
                    const up = c.contribution > 0
                    return (
                      <tr key={c.feature}>
                        <td className="num">{c.feature}{c.anonymized_pca && <span className="ml-1 text-[10px] text-muted">PCA</span>}</td>
                        <td className="r num">{c.feature === 'Amount' ? fmtAmount(c.value) : c.value.toFixed(3)}</td>
                        <td className="w-[45%]">
                          <div className="relative h-3" aria-hidden>
                            <div className="absolute inset-y-0 left-1/2 w-px bg-rule-strong" />
                            <div className={`absolute inset-y-0 ${up ? 'bg-high' : 'bg-low'}`} style={up ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} />
                          </div>
                          <span className="sr-only">{up ? 'towards fraud' : 'towards legitimate'}</span>
                        </td>
                        <td className={`r num ${up ? 'text-high' : 'text-low'}`}>{c.contribution > 0 ? '+' : ''}{c.contribution.toFixed(4)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table></div>
              <Note>{exp.note} Red bars push the score towards fraud, green towards legitimate. Contributions add up to the score (error {exp.additivity_error.toExponential(1)}).</Note>
            </>
          )}
        </section>
      )}

      <details className="rounded border border-rule">
        <summary className="cursor-pointer px-3 py-2 text-[13px] font-medium">All 30 input features</summary>
        <div className="grid grid-cols-2 gap-x-6 px-3 pb-3 sm:grid-cols-3 lg:grid-cols-5">
          {FEATURES.map((f) => (
            <div key={f} className="flex justify-between border-b border-rule py-1 text-[12px]">
              <span className="text-muted">{f}</span><span className="num">{tx.features[f].toFixed(f === 'Time' ? 0 : 4)}</span>
            </div>
          ))}
        </div>
      </details>
    </div>
  )
}
