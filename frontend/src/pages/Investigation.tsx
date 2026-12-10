import { useEffect, useState } from 'react'
import { api, type ReviewStatus, type RiskLevel } from '../api'
import TxDetail from '../TxDetail'
import { Empty, ErrorNote, Loading, Note, PageHeader, Panel, ReviewBadge, RiskBadge, ScoreCell, SourceTag, fmtAmount, fmtInt, useAsync } from '../ui'

export default function Investigation() {
  const [level, setLevel] = useState<RiskLevel>('high')
  const [status, setStatus] = useState<ReviewStatus | ''>('unreviewed')
  const [selected, setSelected] = useState<number | null>(null)
  const q = useAsync(() => api.transactions({ risk_level: level, review_status: status, sort: 'score_desc', limit: 200 }), [level, status])

  useEffect(() => {
    if (q.data && q.data.items.length && (selected == null || !q.data.items.some((t) => t.id === selected))) setSelected(q.data.items[0].id)
    if (q.data && q.data.items.length === 0) setSelected(null)
  }, [q.data, selected])

  return (
    <>
      <PageHeader title="Fraud investigation">
        <div role="tablist" aria-label="Queue" className="inline-flex rounded border border-rule-strong bg-surface p-0.5">
          {(['high', 'review'] as RiskLevel[]).map((l) => (
            <button key={l} role="tab" aria-selected={level === l} onClick={() => setLevel(l)}
              className={`h-7 rounded-[3px] px-3 text-[13px] ${level === l ? 'bg-ink text-white' : 'text-ink-2 hover:bg-paper'}`}>
              {l === 'high' ? 'Alert queue' : 'Review band'}
            </button>
          ))}
        </div>
        <label className="label" htmlFor="st">Status</label>
        <select id="st" className="input" value={status} onChange={(e) => setStatus(e.target.value as ReviewStatus | '')}>
          <option value="unreviewed">Unreviewed</option><option value="escalated">Escalated</option>
          <option value="confirmed_fraud">Confirmed fraud</option><option value="legitimate">Cleared</option><option value="">Any status</option>
        </select>
      </PageHeader>

      <div className="grid gap-4 lg:grid-cols-[minmax(360px,0.9fr)_1.1fr]">
        <Panel title={level === 'high' ? 'Flagged transactions' : 'Below alert, above review threshold'} aside={q.data && `${fmtInt(q.data.total)} in queue · highest risk first`}>
          {q.error && <div className="p-3"><ErrorNote message={q.error} onRetry={q.reload} /></div>}
          {q.loading && !q.data && <Loading />}
          {q.data && q.data.items.length === 0 && (
            <Empty title="Queue is empty">Nothing matches this queue and status. Run the replay simulator or upload a CSV to score more transactions.</Empty>
          )}
          {q.data && q.data.items.length > 0 && (
            <div className="max-h-[70vh] overflow-auto">
              <table className="tbl">
                <thead><tr><th>ID</th><th className="r">Amount</th><th>Risk score</th><th>Level</th><th>Review</th></tr></thead>
                <tbody>
                  {q.data.items.map((t) => (
                    <tr key={t.id} tabIndex={0} aria-selected={selected === t.id} className={`cursor-pointer ${selected === t.id ? 'selected' : ''}`}
                      onClick={() => setSelected(t.id)} onKeyDown={(e) => e.key === 'Enter' && setSelected(t.id)}>
                      <td className="num">{t.id} <SourceTag source={t.source} /></td>
                      <td className="r num">{fmtAmount(t.amount)}</td>
                      <td><ScoreCell score={t.risk_score} review={t.review_threshold} alert={t.alert_threshold} level={t.risk_level} /></td>
                      <td><RiskBadge level={t.risk_level} /></td>
                      <td><ReviewBadge status={t.review_status} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
        <Panel title="Case">
          {selected == null ? <Empty title="No case selected">Pick a transaction from the queue.</Empty> : <TxDetail id={selected} onChanged={q.reload} />}
          <div className="border-t border-rule px-4 py-2"><Note>Review outcomes are stored for workflow only. They are not fed back into training.</Note></div>
        </Panel>
      </div>
    </>
  )
}
