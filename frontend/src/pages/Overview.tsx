import { useEffect, useRef, useState } from 'react'
import { Bar, CartesianGrid, Line, ComposedChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Link } from 'react-router-dom'
import { api, type Source, type TxRow } from '../api'
import { useApp } from '../context'
import ThresholdRail from '../Rail'
import {
  DatasetLabel, Empty, ErrorNote, Loading, Note, PageHeader, Panel, RiskBadge, ScoreCell, SourceTag, Stat,
  fmtAmount, fmtHour, fmtInt, fmtPct, useAsync,
} from '../ui'

const RATES = [{ label: '1 / s', n: 1, ms: 1000 }, { label: '10 / s', n: 5, ms: 500 }, { label: '50 / s', n: 25, ms: 500 }]

export default function Overview() {
  const { thresholds } = useApp()
  const [source, setSource] = useState<Source | ''>('')
  const ov = useAsync(() => api.overview(source || undefined), [source])

  return (
    <>
      <PageHeader title="Overview">
        <label className="label" htmlFor="src">Source</label>
        <select id="src" className="input" value={source} onChange={(e) => setSource(e.target.value as Source | '')}>
          <option value="">All analysed transactions</option>
          <option value="replay">Replay simulator</option>
          <option value="batch">CSV batches</option>
          <option value="api">Single API calls</option>
        </select>
      </PageHeader>

      {ov.error && <ErrorNote message={ov.error} onRetry={ov.reload} />}
      {ov.loading && !ov.data && <Loading />}
      {ov.data && (
        <div className="grid gap-4">
          <Panel>
            <div className="grid grid-cols-2 divide-rule border-b border-rule sm:grid-cols-4 sm:divide-x">
              <Stat label="Analysed" value={fmtInt(ov.data.total)} sub="transactions scored by the model" />
              <Stat label="Alerts" value={fmtInt(ov.data.flagged)} tone="high" sub="score at or above alert threshold" />
              <Stat label="Alert rate" value={fmtPct(ov.data.alert_rate, 2)} sub="alerts / analysed" />
              <Stat label="Review band" value={fmtInt(ov.data.review_band)} tone="review" sub={`${fmtInt(ov.data.reviewed)} reviewed by an analyst`} />
            </div>
            <div className="px-4 pb-3 pt-3">
              <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
                <span className="label">Risk score distribution against thresholds (log-scaled counts)</span>
                <Link to="/settings" className="text-[12px] text-accent underline-offset-2 hover:underline">Adjust thresholds</Link>
              </div>
              {thresholds && <ThresholdRail review={thresholds.review_threshold} alert={thresholds.alert_threshold} histogram={ov.data.score_histogram} />}
              <div className="num mt-1 flex flex-wrap gap-x-5 text-[12px] text-muted">
                <span><span aria-hidden className="text-low">●</span> below review {fmtInt(ov.data.total - ov.data.review_band - ov.data.flagged)}</span>
                <span><span aria-hidden className="text-review">◆</span> review band {fmtInt(ov.data.review_band)}</span>
                <span><span aria-hidden className="text-high">▲</span> alert {fmtInt(ov.data.flagged)}</span>
                <span>Bars: transactions per score bucket, log scale. Counts use the thresholds stored with each prediction.</span>
              </div>
            </div>
          </Panel>

          <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
            <Panel title="Transactions by dataset hour" aside="x-axis: hours since the first record in the source file">
              {ov.data.trend_by_dataset_hour.length === 0 ? (
                <Empty title="No transactions analysed yet">Start the replay simulator below or upload a CSV in Batch analysis.</Empty>
              ) : (
                <div className="h-[240px] px-2 py-3">
                  <ResponsiveContainer>
                    <ComposedChart data={ov.data.trend_by_dataset_hour} margin={{ left: 4, right: 12, top: 4, bottom: 4 }}>
                      <CartesianGrid stroke="var(--color-rule)" vertical={false} />
                      <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                      <YAxis yAxisId="n" tick={{ fontSize: 11 }} width={48} />
                      <YAxis yAxisId="f" orientation="right" tick={{ fontSize: 11 }} width={30} allowDecimals={false} />
                      <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v, k) => [fmtInt(Number(v)), k === 'n' ? 'analysed' : 'alerts']} labelFormatter={(h) => `hour ${h}`} />
                      <Bar yAxisId="n" dataKey="n" fill="#9fb1c4" name="n" />
                      <Line yAxisId="f" dataKey="f" stroke="var(--color-high)" dot={{ r: 2 }} strokeWidth={1.5} name="f" />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Panel>
            <Panel title="By source">
              <div className="overflow-x-auto"><table className="tbl">
                <thead><tr><th>Source</th><th className="r">Analysed</th><th className="r">Alerts</th><th className="r">Alert rate</th></tr></thead>
                <tbody>
                  {ov.data.by_source.length === 0 && <tr><td colSpan={4} className="text-muted">Nothing yet</td></tr>}
                  {ov.data.by_source.map((s) => (
                    <tr key={s.source}><td><SourceTag source={s.source} /></td><td className="r num">{fmtInt(s.n)}</td>
                      <td className="r num">{fmtInt(s.f)}</td><td className="r num">{fmtPct(s.n ? s.f / s.n : 0, 2)}</td></tr>
                  ))}
                </tbody>
              </table></div>
              {ov.data.replay_ground_truth && (
                <div className="border-t border-rule px-4 py-3">
                  <div className="label mb-1">Replayed records with known dataset labels</div>
                  <div className="num flex flex-wrap gap-x-5 text-[13px]">
                    <span>caught <b className="text-high">{ov.data.replay_ground_truth.tp}</b></span>
                    <span>false alerts <b>{ov.data.replay_ground_truth.fp}</b></span>
                    <span>missed <b>{ov.data.replay_ground_truth.fn}</b></span>
                  </div>
                  <Note>Labels come from the public dataset and are shown only for replayed records.</Note>
                </div>
              )}
            </Panel>
          </div>

          <ReplaySimulator onTick={ov.reload} />
        </div>
      )}
    </>
  )
}

function ReplaySimulator({ onTick }: { onTick: () => void }) {
  const [running, setRunning] = useState(false)
  const [rate, setRate] = useState(1)
  const [feed, setFeed] = useState<TxRow[]>([])
  const [status, setStatus] = useState<{ position: number; total: number; note: string } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const ticks = useRef(0)

  useEffect(() => { api.replayStatus().then(setStatus).catch((e) => setError(e.message)) }, [])

  useEffect(() => {
    if (!running) return
    const r = RATES[rate]
    const id = setInterval(async () => {
      try {
        const res = await api.replayNext(r.n)
        setFeed((f) => [...res.items.reverse(), ...f].slice(0, 40))
        setStatus({ position: res.position, total: res.total, note: res.note })
        ticks.current += 1
        if (ticks.current % 4 === 0) onTick()
      } catch (e) {
        setError((e as Error).message)
        setRunning(false)
      }
    }, r.ms)
    return () => clearInterval(id)
  }, [running, rate, onTick])

  return (
    <Panel
      title={<span className="inline-flex items-center gap-2">Transaction replay simulator <span className="rounded-[3px] bg-sim-soft px-1.5 text-[11px] font-medium normal-case tracking-normal text-sim">Simulated feed</span></span>}
      aside={status && <span className="num">{fmtInt(status.position)} / {fmtInt(status.total)} held-out records replayed</span>}>
      <div className="flex flex-wrap items-center gap-2 border-b border-rule px-4 py-2.5">
        <button className="btn btn-primary" onClick={() => { setRunning(!running); if (!running) setError(null) }}>
          {running ? 'Pause replay' : 'Start replay'}
        </button>
        <label className="label ml-2" htmlFor="rate">Speed</label>
        <select id="rate" className="input" value={rate} onChange={(e) => setRate(Number(e.target.value))}>
          {RATES.map((r, i) => <option key={r.label} value={i}>{r.label}</option>)}
        </select>
        <button className="btn" disabled={running} onClick={async () => { await api.replayReset(); setFeed([]); setStatus(await api.replayStatus()) }}>
          Restart from first record
        </button>
        <span className="ml-auto max-w-xl text-[12px] text-muted">
          {status?.note ?? 'Replays held-out test records from the public dataset in their recorded order.'} Each record is scored live by the active model.
        </span>
      </div>
      {error && <div className="p-3"><ErrorNote message={error} /></div>}
      {feed.length === 0 ? (
        <Empty title="Replay is idle">Start the replay to score held-out dataset records as if they were arriving now.</Empty>
      ) : (
        <div className="max-h-[360px] overflow-auto">
          <table className="tbl">
            <thead><tr><th>ID</th><th>Dataset time</th><th>Dataset row</th><th className="r">Amount</th><th>Risk score</th><th>Status</th><th>Dataset label</th></tr></thead>
            <tbody aria-live="polite">
              {feed.map((t) => (
                <tr key={t.id}>
                  <td className="num">{t.id}</td>
                  <td className="num">{fmtHour(t.time_feature)}</td>
                  <td className="num">{t.dataset_row}</td>
                  <td className="r num">{fmtAmount(t.amount)}</td>
                  <td><ScoreCell score={t.risk_score} review={t.review_threshold} alert={t.alert_threshold} level={t.risk_level} /></td>
                  <td><RiskBadge level={t.risk_level} /></td>
                  <td><DatasetLabel label={t.dataset_label} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}

