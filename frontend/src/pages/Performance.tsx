/* eslint-disable @typescript-eslint/no-explicit-any */
import { useMemo, useState } from 'react'
import { Bar, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis, ComposedChart } from 'recharts'
import { api } from '../api'
import { ErrorNote, Loading, Note, PageHeader, Panel, fmtInt, useAsync } from '../ui'

const COLORS: Record<string, string> = { A: '#7b8794', B: '#8b6f47', C: '#1f4e79', D: '#2f8f83', E: '#b42318', F: '#5b4a8b' }
const f3 = (x: number) => x.toFixed(3)
const ci = (c?: number[]) => (c ? `${c[0].toFixed(2)}–${c[1].toFixed(2)}` : '')

export default function Performance() {
  const [strategy, setStrategy] = useState<'stratified' | 'chronological'>('stratified')
  const [exp, setExp] = useState('F')
  const m = useAsync(() => api.metrics(strategy), [strategy])

  return (
    <>
      <PageHeader title="Model performance">
        <div role="tablist" aria-label="Split" className="inline-flex rounded border border-rule-strong bg-surface p-0.5">
          {(['stratified', 'chronological'] as const).map((s) => (
            <button key={s} role="tab" aria-selected={strategy === s} onClick={() => setStrategy(s)}
              className={`h-7 rounded-[3px] px-3 text-[13px] ${strategy === s ? 'bg-ink text-white' : 'text-ink-2 hover:bg-paper'}`}>
              {s === 'stratified' ? 'Stratified split' : 'Chronological split'}
            </button>
          ))}
        </div>
      </PageHeader>
      {m.error && <ErrorNote message={m.error} onRetry={m.reload} />}
      {m.loading && !m.data && <Loading />}
      {m.data && <Body d={m.data} exp={exp} setExp={setExp} />}
    </>
  )
}

function Body({ d, exp, setExp }: { d: any; exp: string; setExp: (e: string) => void }) {
  const E = d.experiments
  const keys = Object.keys(E)
  const sel = E[exp]
  const test = d.data.test

  const prData = useMemo(() => keys.filter((k) => k !== 'F').map((k) => ({
    k, pts: E[k].curves_test.pr.recall.map((r: number, i: number) => ({ x: r, y: E[k].curves_test.pr.precision[i] })),
  })), [E, keys])
  const rocData = useMemo(() => keys.filter((k) => k !== 'F').map((k) => ({
    k, pts: E[k].curves_test.roc.fpr.map((x: number, i: number) => ({ x: Math.max(x, 1e-5), y: E[k].curves_test.roc.tpr[i] })),
  })), [E, keys])
  const sweep = d.threshold_sweep_validation_F.threshold.map((t: number, i: number) => ({
    t, precision: d.threshold_sweep_validation_F.precision[i], recall: d.threshold_sweep_validation_F.recall[i], f1: d.threshold_sweep_validation_F.f1[i],
  }))
  const smote = Object.entries(d.smote_sweep).map(([r, v]: [string, any]) => ({
    ratio: r, ap: v.validation.average_precision, roc: v.validation.roc_auc,
    p05: v.validation['at_0.5'].precision, r05: v.validation['at_0.5'].recall,
    synthetic: v.smote.synthetic, fraud: v.smote.resampled.fraud,
  }))

  return (
    <div className="grid gap-4">
      <Panel title="Comparative evaluation on the untouched test split"
        aside={<span className="num">{fmtInt(test.rows)} rows · {test.fraud} fraud · run {d.created_utc}</span>}>
        <div className="overflow-x-auto">
          <table className="tbl">
            <thead>
              <tr>
                <th>Exp</th><th>Model</th><th>Imbalance handling</th><th className="r">Threshold</th>
                <th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th>
                <th className="r">AP (95% CI)</th><th className="r">PR-AUC trap.</th><th className="r">ROC-AUC</th>
                <th className="r">MCC</th><th className="r">FPR</th><th className="r">FNR</th><th className="r">TP/FP/FN</th><th className="r">1-row ms</th>
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => {
                const t = E[k].test
                const b = E[k].bootstrap_95
                return (
                  <tr key={k} tabIndex={0} className={`cursor-pointer ${exp === k ? 'selected' : ''}`} onClick={() => setExp(k)} onKeyDown={(e) => e.key === 'Enter' && setExp(k)}>
                    <td><span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: COLORS[k] }} />{k}</td>
                    <td>{E[k].algorithm}</td><td className="text-muted">{E[k].imbalance_handling}</td>
                    <td className="r num">{E[k].threshold.toFixed(4)}</td>
                    <td className="r num">{f3(t.precision)}</td><td className="r num">{f3(t.recall)}</td><td className="r num">{f3(t.f1)}</td>
                    <td className="r num">{f3(t.average_precision)} <span className="text-muted">({ci(b?.average_precision)})</span></td>
                    <td className="r num">{f3(t.pr_auc_trapezoid)}</td><td className="r num">{t.roc_auc.toFixed(4)}</td>
                    <td className="r num">{f3(t.mcc)}</td><td className="r num">{t.fpr.toFixed(5)}</td><td className="r num">{f3(t.fnr)}</td>
                    <td className="r num">{t.confusion_matrix.tp}/{t.confusion_matrix.fp}/{t.confusion_matrix.fn}</td>
                    <td className="r num">{E[k].latency.single_row_ms_median.toFixed(2)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="grid gap-1 border-t border-rule px-4 py-2">
          <Note>AP is scikit-learn's step-wise average precision (primary metric); PR-AUC trap. is the trapezoidal area. A–E use the default 0.5 threshold; F uses the validation max-F1 threshold on the same network as E. Confidence intervals: 1,000 stratified bootstrap resamples of the test set. Latency: median single-row model call on this machine, excluding preprocessing.</Note>
          <Note>With {test.fraud} test frauds, one missed fraud moves recall by {(100 / test.fraud).toFixed(1)} points. Overlapping intervals mean the ranking between models is not settled by this test set.</Note>
        </div>
      </Panel>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="Precision–recall curves (test)">
          <Chart>
            <LineChart margin={{ left: 0, right: 12, top: 8, bottom: 16 }}>
              <CartesianGrid stroke="var(--color-rule)" />
              <XAxis type="number" dataKey="x" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'recall', position: 'insideBottom', offset: -8, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} width={36} />
              <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />
              {prData.map(({ k, pts }) => <Line key={k} data={pts} dataKey="y" name={`${k} AP ${f3(E[k].test.average_precision)}`} stroke={COLORS[k]} dot={false} strokeWidth={k === exp || (exp === 'F' && k === 'E') ? 2.5 : 1.2} type="stepAfter" isAnimationActive={false} />)}
              <Scatter data={[{ x: sel.test.recall, y: sel.test.precision }]} fill="#15202b" name={`${exp} operating point`} />
            </LineChart>
          </Chart>
        </Panel>
        <Panel title="ROC curves (test, log false-positive rate)">
          <Chart>
            <LineChart margin={{ left: 0, right: 12, top: 8, bottom: 16 }}>
              <CartesianGrid stroke="var(--color-rule)" />
              <XAxis type="number" dataKey="x" scale="log" domain={[1e-5, 1]} allowDataOverflow tick={{ fontSize: 11 }} tickFormatter={(v) => v.toExponential(0)}
                ticks={[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]} label={{ value: 'false positive rate', position: 'insideBottom', offset: -8, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} width={36} />
              <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />
              {rocData.map(({ k, pts }) => <Line key={k} data={pts} dataKey="y" name={`${k} AUC ${E[k].test.roc_auc.toFixed(3)}`} stroke={COLORS[k]} dot={false} strokeWidth={1.3} type="stepAfter" isAnimationActive={false} />)}
            </LineChart>
          </Chart>
        </Panel>
      </div>

      <div className="grid gap-4 xl:grid-cols-[360px_1fr]">
        <Panel title={`Confusion matrix · ${exp}`} aside={`threshold ${sel.threshold.toFixed(4)}`}>
          <ConfusionMatrix cm={sel.test.confusion_matrix} />
        </Panel>
        <Panel title="Training and validation loss" aside={sel.history ? `${exp}: ${sel.training.epochs_run} epochs, best ${sel.training.best_epoch}` : 'not a neural network'}>
          {sel.history ? (
            <Chart h={240}>
              <ComposedChart data={sel.history.loss.map((l: number, i: number) => ({ epoch: i + 1, loss: l, val_loss: sel.history.val_loss[i], val_pr_auc: sel.history.val_pr_auc[i] }))}
                margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
                <CartesianGrid stroke="var(--color-rule)" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11 }} label={{ value: 'epoch', position: 'insideBottom', offset: -8, fontSize: 11 }} />
                <YAxis yAxisId="l" tick={{ fontSize: 11 }} width={48} />
                <YAxis yAxisId="p" orientation="right" domain={[0, 1]} tick={{ fontSize: 11 }} width={32} />
                <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => Number(v).toFixed(4)} />
                <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />
                <Line yAxisId="l" dataKey="loss" name="train loss" stroke="#1f4e79" dot={false} isAnimationActive={false} />
                <Line yAxisId="l" dataKey="val_loss" name="validation loss" stroke="#b42318" dot={false} isAnimationActive={false} />
                <Line yAxisId="p" dataKey="val_pr_auc" name="validation PR-AUC (right)" stroke="#5b4a8b" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
                <ReferenceLine yAxisId="l" x={sel.training.best_epoch} stroke="#5b6675" strokeDasharray="2 2" />
              </ComposedChart>
            </Chart>
          ) : <div className="p-4"><Note>Select experiment C, D, E or F to see neural network training curves.</Note></div>}
        </Panel>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="SMOTE ratio comparison (validation)" aside={`selected ratio ${d.selected_smote_ratio} by validation AP`}>
          <Chart h={250}>
            <ComposedChart data={smote} margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
              <CartesianGrid stroke="var(--color-rule)" />
              <XAxis dataKey="ratio" tick={{ fontSize: 11 }} label={{ value: 'minority : majority ratio after SMOTE', position: 'insideBottom', offset: -8, fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} width={36} />
              <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />
              <Bar dataKey="ap" name="AP" fill="#1f4e79" />
              <Line dataKey="p05" name="precision @0.5" stroke="#2e6b50" isAnimationActive={false} />
              <Line dataKey="r05" name="recall @0.5" stroke="#b42318" isAnimationActive={false} />
            </ComposedChart>
          </Chart>
          <div className="overflow-x-auto"><table className="tbl border-t border-rule">
            <thead><tr><th>Ratio</th><th className="r">Fraud rows after</th><th className="r">Synthetic</th><th className="r">Val AP</th><th className="r">P @0.5</th><th className="r">R @0.5</th></tr></thead>
            <tbody>{smote.map((s) => (
              <tr key={s.ratio}><td className="num">{s.ratio}</td><td className="r num">{fmtInt(s.fraud)}</td><td className="r num">{fmtInt(s.synthetic)}</td>
                <td className="r num">{f3(s.ap)}</td><td className="r num">{f3(s.p05)}</td><td className="r num">{f3(s.r05)}</td></tr>
            ))}</tbody>
          </table></div>
          <div className="px-4 py-2"><Note>Higher ratios push recall up and precision down at a fixed 0.5 threshold; ranking quality (AP) barely moves. Fully balancing the data was not the best choice.</Note></div>
        </Panel>
        <Panel title="Threshold versus performance (validation, model F)" aside={`chosen ${E.F.threshold.toFixed(4)} (max F1)`}>
          <Chart h={250}>
            <LineChart data={sweep} margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
              <CartesianGrid stroke="var(--color-rule)" />
              <XAxis dataKey="t" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'threshold on risk score', position: 'insideBottom', offset: -8, fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} width={36} />
              <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} labelFormatter={(t) => `threshold ${Number(t).toFixed(3)}`} />
              <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />
              <Line dataKey="precision" stroke="#1f4e79" dot={false} isAnimationActive={false} />
              <Line dataKey="recall" stroke="#b42318" dot={false} isAnimationActive={false} />
              <Line dataKey="f1" name="F1" stroke="#15202b" dot={false} strokeWidth={2} isAnimationActive={false} />
              <ReferenceLine x={E.F.threshold} stroke="#5b4a8b" strokeDasharray="3 3" />
            </LineChart>
          </Chart>
          <CalibrationNote cal={sel.calibration} exp={exp} />
        </Panel>
      </div>

      {d.seed_sensitivity?.length > 0 && (
        <Panel title="Seed sensitivity (neural network variants)" aside="threshold: validation max-F1 per run">
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead><tr><th>Variant</th><th className="r">Seed</th><th className="r">Validation AP</th><th className="r">Test AP</th><th className="r">Threshold</th><th className="r">Test precision</th><th className="r">Test recall</th></tr></thead>
              <tbody>{d.seed_sensitivity.map((s: any) => (
                <tr key={`${s.variant}-${s.seed}`}><td>{s.variant} · {E[s.variant].imbalance_handling}</td><td className="r num">{s.seed}</td>
                  <td className="r num">{f3(s.val_ap)}</td><td className="r num">{f3(s.test_ap)}</td><td className="r num">{s.threshold.toFixed(4)}</td>
                  <td className="r num">{f3(s.test_at_threshold.precision)}</td><td className="r num">{f3(s.test_at_threshold.recall)}</td></tr>
              ))}</tbody>
            </table>
          </div>
          <div className="px-4 py-2"><Note>{d.cv_fold_resampling.model}: 5-fold AP {f3(d.cv_fold_resampling.mean)} ± {f3(d.cv_fold_resampling.std)} on the training split, with scaling and SMOTE refitted inside each fold.</Note></div>
        </Panel>
      )}
    </div>
  )
}

function Chart({ children, h = 300 }: { children: React.ReactElement; h?: number }) {
  return <div className="px-2 py-2" style={{ height: h }}><ResponsiveContainer>{children}</ResponsiveContainer></div>
}

function ConfusionMatrix({ cm }: { cm: { tn: number; fp: number; fn: number; tp: number } }) {
  const cell = (v: number, label: string, tone: string) => (
    <div className={`flex flex-col items-center justify-center rounded p-3 ${tone}`}>
      <span className="num text-[20px] font-medium">{fmtInt(v)}</span><span className="text-[11px]">{label}</span>
    </div>
  )
  return (
    <div className="p-4">
      <div className="grid grid-cols-[72px_1fr_1fr] gap-1.5 text-[12px]">
        <span /><span className="label text-center">Predicted legit</span><span className="label text-center">Predicted fraud</span>
        <span className="label self-center">Actual legit</span>{cell(cm.tn, 'true negative', 'bg-paper')}{cell(cm.fp, 'false alert', 'bg-review-soft text-review')}
        <span className="label self-center">Actual fraud</span>{cell(cm.fn, 'missed fraud', 'bg-high-soft text-high')}{cell(cm.tp, 'caught', 'bg-low-soft text-low')}
      </div>
    </div>
  )
}

function CalibrationNote({ cal, exp }: { cal: any; exp: string }) {
  const rows = Object.entries(cal.cross_fitted_validation) as [string, any][]
  return (
    <div className="border-t border-rule">
      <div className="px-4 pt-3"><span className="label">Calibration · {exp}</span></div>
      <div className="overflow-x-auto"><table className="tbl">
        <thead><tr><th>Method</th><th className="r">Val log loss (cross-fitted)</th><th className="r">Val Brier</th><th className="r">Val ECE</th></tr></thead>
        <tbody>{rows.map(([k, v]) => (
          <tr key={k} className={k === cal.selected ? 'selected' : ''}><td>{k}{k === cal.selected && ' (selected)'}</td>
            <td className="r num">{v.log_loss.toFixed(5)}</td><td className="r num">{v.brier.toFixed(6)}</td><td className="r num">{v.ece.toFixed(5)}</td></tr>
        ))}</tbody>
      </table></div>
      <div className="px-4 py-2">
        <Note>Test ECE: raw {cal.test_raw.ece.toFixed(5)} → calibrated {cal.test_calibrated.ece.toFixed(5)}; test log loss {cal.test_raw.log_loss.toFixed(5)} → {cal.test_calibrated.log_loss.toFixed(5)}. Calibrated probabilities assume the dataset's fraud prevalence.</Note>
      </div>
    </div>
  )
}


