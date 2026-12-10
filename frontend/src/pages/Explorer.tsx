import { useState } from 'react'
import { api, type ReviewStatus, type RiskLevel, type Source } from '../api'
import TxDetail from '../TxDetail'
import { DatasetLabel, Empty, ErrorNote, Loading, PageHeader, Panel, ReviewBadge, RiskBadge, ScoreCell, SourceTag, fmtAmount, fmtHour, fmtInt, useAsync } from '../ui'

const PAGE = 50

export default function Explorer() {
  const [f, setF] = useState({ source: '' as Source | '', risk_level: '' as RiskLevel | '', review_status: '' as ReviewStatus | '',
    min_amount: '', max_amount: '', q: '', sort: 'id_desc' })
  const [applied, setApplied] = useState(f)
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const res = useAsync(() => api.transactions({ ...applied, limit: PAGE, offset }), [applied, offset])

  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value })
  const apply = (e?: React.FormEvent) => { e?.preventDefault(); setOffset(0); setApplied(f) }

  return (
    <>
      <PageHeader title="Transaction explorer" />
      <Panel>
        <form onSubmit={apply} className="flex flex-wrap items-end gap-3 border-b border-rule px-4 py-3">
          <Field label="Search" id="q"><input id="q" className="input w-40" inputMode="numeric" placeholder="ID or dataset row" value={f.q} onChange={set('q')} /></Field>
          <Field label="Source" id="source">
            <select id="source" className="input" value={f.source} onChange={set('source')}>
              <option value="">Any</option><option value="replay">Replay</option><option value="batch">CSV batch</option><option value="api">API</option>
            </select>
          </Field>
          <Field label="Classification" id="risk">
            <select id="risk" className="input" value={f.risk_level} onChange={set('risk_level')}>
              <option value="">Any</option><option value="high">Alert</option><option value="review">Review</option><option value="low">Low</option>
            </select>
          </Field>
          <Field label="Review status" id="rs">
            <select id="rs" className="input" value={f.review_status} onChange={set('review_status')}>
              <option value="">Any</option><option value="unreviewed">Unreviewed</option><option value="confirmed_fraud">Confirmed fraud</option>
              <option value="legitimate">Cleared</option><option value="escalated">Escalated</option>
            </select>
          </Field>
          <Field label="Amount from" id="amin"><input id="amin" className="input w-24" type="number" min={0} step="0.01" value={f.min_amount} onChange={set('min_amount')} /></Field>
          <Field label="to" id="amax"><input id="amax" className="input w-24" type="number" min={0} step="0.01" value={f.max_amount} onChange={set('max_amount')} /></Field>
          <Field label="Sort" id="sort">
            <select id="sort" className="input" value={f.sort} onChange={set('sort')}>
              <option value="id_desc">Newest first</option><option value="score_desc">Highest risk</option><option value="amount_desc">Largest amount</option>
              <option value="score_asc">Lowest risk</option><option value="id_asc">Oldest first</option>
            </select>
          </Field>
          <button type="submit" className="btn btn-primary">Apply filters</button>
        </form>

        {res.error && <div className="p-3"><ErrorNote message={res.error} onRetry={res.reload} /></div>}
        {res.loading && !res.data && <Loading />}
        {res.data && res.data.total === 0 && <Empty title="No transactions match these filters">Clear a filter, run the replay simulator, or upload a CSV.</Empty>}
        {res.data && res.data.total > 0 && (
          <div className="grid lg:grid-cols-[1fr_minmax(380px,40%)]">
            <div className="min-w-0 overflow-x-auto lg:border-r lg:border-rule">
              <table className="tbl">
                <thead><tr><th>ID</th><th>Source</th><th>Dataset time</th><th className="r">Amount</th><th>Model risk score</th><th>Classification</th><th>Review</th><th>Label</th></tr></thead>
                <tbody>
                  {res.data.items.map((t) => (
                    <tr key={t.id} className={`cursor-pointer ${selected === t.id ? 'selected' : ''}`} onClick={() => setSelected(t.id)}
                      onKeyDown={(e) => e.key === 'Enter' && setSelected(t.id)} tabIndex={0} aria-selected={selected === t.id}>
                      <td className="num">{t.id}</td>
                      <td><SourceTag source={t.source} /></td>
                      <td className="num">{fmtHour(t.time_feature)}</td>
                      <td className="r num">{fmtAmount(t.amount)}</td>
                      <td><ScoreCell score={t.risk_score} review={t.review_threshold} alert={t.alert_threshold} level={t.risk_level} /></td>
                      <td><RiskBadge level={t.risk_level} /></td>
                      <td><ReviewBadge status={t.review_status} /></td>
                      <td><DatasetLabel label={t.dataset_label} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="flex items-center justify-between px-4 py-2 text-[12px] text-muted">
                <span className="num">{fmtInt(offset + 1)}–{fmtInt(Math.min(offset + PAGE, res.data.total))} of {fmtInt(res.data.total)}</span>
                <span className="flex gap-2">
                  <button className="btn h-7" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
                  <button className="btn h-7" disabled={offset + PAGE >= res.data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
                </span>
              </div>
            </div>
            <div className="min-w-0 border-t border-rule lg:border-t-0">
              {selected == null ? <Empty title="Select a transaction">Its features, score and review history appear here.</Empty>
                : <TxDetail id={selected} showExplanation={false} onChanged={res.reload} />}
            </div>
          </div>
        )}
      </Panel>
    </>
  )
}

function Field({ label, id, children }: { label: string; id: string; children: React.ReactNode }) {
  return <div className="flex flex-col gap-1"><label className="label" htmlFor={id}>{label}</label>{children}</div>
}
