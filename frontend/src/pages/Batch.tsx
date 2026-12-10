import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, API_BASE, FEATURES, type BatchJob, type Prediction, type TransactionInput } from '../api'
import { useApp } from '../context'
import { Empty, ErrorNote, Note, PageHeader, Panel, RiskBadge, ScoreRail, fmtInt, fmtScore, useAsync } from '../ui'

export default function Batch() {
  return (
    <>
      <PageHeader title="Batch analysis" />
      <div className="grid gap-4 xl:grid-cols-[1fr_1fr]">
        <CsvUpload />
        <SinglePrediction />
      </div>
    </>
  )
}

function CsvUpload() {
  const [file, setFile] = useState<File | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [job, setJob] = useState<BatchJob | null>(null)
  const [busy, setBusy] = useState(false)
  const jobs = useAsync(() => api.batches(), [])
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!job || job.status === 'done' || job.status === 'failed') return
    const id = setInterval(async () => {
      try {
        const j = await api.batch(job.id)
        setJob(j)
        if (j.status === 'done' || j.status === 'failed') jobs.reload()
      } catch (e) { setError((e as Error).message) }
    }, 500)
    return () => clearInterval(id)
  }, [job, jobs.reload])

  const validateLocally = async (f: File): Promise<string | null> => {
    if (!f.name.toLowerCase().endsWith('.csv')) return 'Choose a .csv file.'
    const head = (await f.slice(0, 4096).text()).split(/\r?\n/)[0]
    const cols = head.split(',').map((c) => c.trim().replace(/^"|"$/g, ''))
    const missing = FEATURES.filter((c) => !cols.includes(c))
    return missing.length ? `Header is missing ${missing.length} required column(s): ${missing.join(', ')}` : null
  }

  const submit = async () => {
    if (!file) return
    setError(null); setWarnings([]); setBusy(true)
    try {
      const local = await validateLocally(file)
      if (local) { setError(local); return }
      const r = await api.uploadCsv(file)
      setWarnings(r.warnings)
      setJob(await api.batch(r.job_id))
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  const pct = job ? Math.round(100 * (job.processed_rows / Math.max(job.total_rows, 1))) : 0

  return (
    <Panel title="Score a CSV file" aside="up to 100,000 rows">
      <div className="grid gap-3 p-4">
        <Note>
          The file needs a header with all 30 model inputs: <span className="num">Time, V1 … V28, Amount</span>. Extra columns, including a
          <span className="num"> Class</span> label, are ignored. Rows with missing, non-numeric or negative Time/Amount values are rejected with their line numbers.
        </Note>
        <div className="flex flex-wrap items-center gap-2">
          <input ref={input} id="csv" type="file" accept=".csv,text/csv" className="sr-only" onChange={(e) => { setFile(e.target.files?.[0] ?? null); setError(null) }} />
          <label htmlFor="csv" className="btn cursor-pointer">Choose CSV file</label>
          <span className="num truncate text-[12px] text-muted">{file ? `${file.name} · ${(file.size / 1024).toFixed(0)} KB` : 'No file chosen'}</span>
          <button className="btn btn-primary ml-auto" disabled={!file || busy || job?.status === 'running'} onClick={submit}>Upload and score</button>
        </div>
        {error && <ErrorNote message={error} />}
        {warnings.map((w) => <div key={w} className="rounded border border-review/30 bg-review-soft px-3 py-1.5 text-[12px] text-review">{w}</div>)}
        {job && (
          <div className="rounded border border-rule p-3">
            <div className="flex items-baseline justify-between text-[13px]">
              <span><span className="font-medium">{job.filename}</span> · <span className="text-muted">{job.status}</span></span>
              <span className="num">{fmtInt(job.processed_rows)} / {fmtInt(job.total_rows)}</span>
            </div>
            <div className="mt-2 h-2 rounded-full bg-rule" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label="Scoring progress">
              <div className="h-2 rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-3 text-[13px]">
              <span>Alerts: <b className="num text-high">{fmtInt(job.flagged_rows)}</b></span>
              {job.status === 'done' && (
                <>
                  <a className="btn" href={`${API_BASE}/api/batch/${job.id}/download`} download>Download predictions CSV</a>
                  <Link className="text-[12px] text-accent hover:underline" to="/investigation">Open alert queue</Link>
                </>
              )}
              {job.error && <span className="text-high">{job.error}</span>}
            </div>
          </div>
        )}
      </div>
      <div className="border-t border-rule">
        <div className="px-4 pt-3"><span className="label">Recent batches</span></div>
        {jobs.data && jobs.data.jobs.length === 0 && <Empty title="No batches yet" />}
        {jobs.data && jobs.data.jobs.length > 0 && (
          <div className="overflow-x-auto"><table className="tbl">
            <thead><tr><th>File</th><th>Status</th><th className="r">Rows</th><th className="r">Alerts</th><th></th></tr></thead>
            <tbody>
              {jobs.data.jobs.slice(0, 8).map((j) => (
                <tr key={j.id}>
                  <td className="max-w-[220px] truncate">{j.filename}</td><td>{j.status}</td>
                  <td className="r num">{fmtInt(j.total_rows)}</td><td className="r num">{fmtInt(j.flagged_rows)}</td>
                  <td className="r">{j.status === 'done' && <a className="text-[12px] text-accent hover:underline" href={`${API_BASE}/api/batch/${j.id}/download`} download>Download</a>}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </div>
    </Panel>
  )
}

function SinglePrediction() {
  const { active } = useApp()
  const empty = Object.fromEntries(FEATURES.map((f) => [f, ''])) as Record<string, string>
  const [values, setValues] = useState<Record<string, string>>(empty)
  const [origin, setOrigin] = useState<string | null>(null)
  const [pred, setPred] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = async (label?: 0 | 1) => {
    setError(null); setPred(null)
    try {
      const s = await api.sample(label)
      setValues(Object.fromEntries(FEATURES.map((f) => [f, String(s.transaction[f])])))
      setOrigin(`Held-out dataset row ${s.dataset_row} (labelled ${s.dataset_label === 1 ? 'fraud' : 'legitimate'} in the dataset)`)
    } catch (e) { setError((e as Error).message) }
  }

  const score = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    const tx = {} as TransactionInput
    for (const f of FEATURES) {
      const v = Number(values[f])
      if (values[f].trim() === '' || !Number.isFinite(v)) { setError(`${f} must be a number.`); return }
      tx[f] = v
    }
    try { setPred(await api.predict(tx)) } catch (err) { setError((err as Error).message) }
  }

  return (
    <Panel title="Score one transaction" aside={active && <span className="num">{active.id}</span>}>
      <form onSubmit={score} className="grid gap-3 p-4">
        <Note>The model needs the complete 30-value feature vector; amount alone is not enough. Load a held-out record to see the format.</Note>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn" onClick={() => load(1)}>Load a dataset fraud</button>
          <button type="button" className="btn" onClick={() => load(0)}>Load a dataset legitimate</button>
          <button type="button" className="btn" onClick={() => { setValues(empty); setOrigin(null); setPred(null) }}>Clear</button>
        </div>
        {origin && <div className="text-[12px] text-sim">{origin}</div>}
        <div className="grid grid-cols-3 gap-x-3 gap-y-1.5 sm:grid-cols-5">
          {FEATURES.map((f) => (
            <label key={f} className="flex flex-col text-[11px] text-muted">
              {f}
              <input className="input num h-7 px-1.5 text-[12px] text-ink" inputMode="decimal" value={values[f]}
                onChange={(e) => setValues({ ...values, [f]: e.target.value })} aria-label={f} />
            </label>
          ))}
        </div>
        <div><button type="submit" className="btn btn-primary">Score transaction</button></div>
        {error && <ErrorNote message={error} />}
        {pred && (
          <div className="rounded border border-rule p-3" aria-live="polite">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <RiskBadge level={pred.risk_level} />
              <ScoreRail score={pred.risk_score} review={pred.review_threshold} alert={pred.alert_threshold} level={pred.risk_level} width={220} />
            </div>
            <dl className="num mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-[13px]">
              <dt className="text-muted">Risk score</dt><dd>{fmtScore(pred.risk_score)}</dd>
              <dt className="text-muted">Calibrated probability</dt><dd>{pred.calibrated_probability == null ? 'not available' : fmtScore(pred.calibrated_probability)}</dd>
              <dt className="text-muted">Alert threshold</dt><dd>{pred.alert_threshold.toFixed(4)}</dd>
              <dt className="text-muted">Logged as</dt><dd>{pred.id != null ? <Link className="text-accent hover:underline" to="/transactions">transaction {pred.id}</Link> : '–'}</dd>
            </dl>
            <Note>Calibration method: {pred.calibration_method}, fitted on validation data under the dataset's 0.17% fraud prevalence.</Note>
          </div>
        )}
      </form>
    </Panel>
  )
}
