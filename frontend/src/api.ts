// Typed client for the FastAPI backend. All numbers shown in the UI come from these calls.

export const FEATURES = ['Time', ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), 'Amount'] as const
export type Feature = (typeof FEATURES)[number]
export type TransactionInput = Record<Feature, number>
export type RiskLevel = 'low' | 'review' | 'high'
export type ReviewStatus = 'unreviewed' | 'confirmed_fraud' | 'legitimate' | 'escalated'
export type Source = 'api' | 'batch' | 'replay'

export interface Prediction {
  id: number | null
  model_id: string
  risk_score: number
  calibrated_probability: number | null
  risk_level: RiskLevel
  flagged: boolean
  alert_threshold: number
  review_threshold: number
  calibration_method?: string
}

export interface TxRow {
  id: number
  created_at: string
  source: Source
  batch_id: string | null
  dataset_row: number | null
  amount: number
  time_feature: number
  model_id: string
  risk_score: number
  calibrated_probability: number | null
  alert_threshold: number
  review_threshold: number
  risk_level: RiskLevel
  flagged: boolean
  dataset_label: number | null
  review_status: ReviewStatus
}

export interface TxDetail extends TxRow {
  features: TransactionInput
  analyst_note: string | null
  reviewed_at: string | null
}

export interface Thresholds {
  model_id: string
  alert_threshold: number
  review_threshold: number
  source: 'validation' | 'custom'
  validated: { alert_threshold: number; review_threshold: number }
}

export interface ThresholdStrategy {
  strategy: string
  threshold: number
  precision?: number
  recall?: number
  f1?: number
  feasible?: boolean
  target?: number
  cost?: number
  fp?: number
  fn?: number
}

export interface ModelInfo {
  id: string
  experiment: string
  algorithm: string
  imbalance_handling: string
  strategy: string
  kind: string
  threshold: number
  active: boolean
  metrics: { validation: Record<string, number>; test: Record<string, number> }
  calibration: { method: string; validated: boolean; test_ece_raw: number; test_ece_calibrated: number }
  threshold_strategies_validation: Record<string, ThresholdStrategy>
  thresholds: Thresholds
}

export interface Overview {
  total: number
  flagged: number
  review_band: number
  reviewed: number
  alert_rate: number
  by_source: { source: Source; n: number; f: number }[]
  score_histogram: { edges: number[]; counts: number[] }
  trend_by_dataset_hour: { hour: number; n: number; f: number }[]
  replay_ground_truth: { tp: number; fp: number; fn: number; n: number } | null
}

export interface Contribution { feature: string; value: number; contribution: number; anonymized_pca: boolean }
export interface Explanation {
  model_id: string
  risk_score: number
  base_value: number
  contributions: Contribution[]
  additivity_error: number
  method: string
  note: string
}

export interface BatchJob {
  id: string
  created_at: string
  filename: string
  status: 'queued' | 'running' | 'done' | 'failed'
  total_rows: number
  processed_rows: number
  flagged_rows: number
  model_id: string
  error: string | null
  warnings: string[]
  progress?: number
}

export class ApiError extends Error {
  status: number
  code: string
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

/** API origin. Empty means same origin (the Vite dev server proxies /api to port 8000). */
export const API_BASE: string = (import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '')

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(API_BASE + path, { ...init, headers: init?.body instanceof FormData ? init?.headers : { 'Content-Type': 'application/json', ...init?.headers } })
  } catch {
    throw new ApiError(0, 'network', 'Cannot reach the API. Start it with: uv run uvicorn backend.app.main:app --port 8000')
  }
  if (!res.ok) {
    let code = 'http_error'
    let message = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      code = body.error?.code ?? code
      message = body.error?.message ?? message
      if (body.error?.details?.length) message += ': ' + body.error.details.map((d: { loc: string[]; msg: string }) => `${d.loc.slice(-1)[0]} ${d.msg}`).join('; ')
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, code, message)
  }
  return res.json() as Promise<T>
}

const json = (body: unknown) => JSON.stringify(body)

export const api = {
  health: () => req<{ status: string; active_model: string }>('/health'),
  models: () => req<{ active: string; default: string; models: ModelInfo[] }>('/api/models'),
  setActiveModel: (model_id: string) => req('/api/models/active', { method: 'PUT', body: json({ model_id }) }),
  predict: (transaction: TransactionInput, model_id?: string) =>
    req<Prediction>('/api/predict', { method: 'POST', body: json({ transaction, model_id }) }),
  sample: (label?: 0 | 1) =>
    req<{ dataset_row: number; dataset_label: number; transaction: TransactionInput; note: string }>(
      `/api/sample${label === undefined ? '' : `?label=${label}`}`),
  transactions: (params: Record<string, string | number | boolean | undefined>) => {
    const q = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== '' && q.set(k, String(v)))
    return req<{ total: number; items: TxRow[] }>(`/api/transactions?${q}`)
  },
  transaction: (id: number) => req<TxDetail>(`/api/transactions/${id}`),
  review: (id: number, review_status: ReviewStatus, analyst_note?: string) =>
    req<TxDetail>(`/api/transactions/${id}/review`, { method: 'PATCH', body: json({ review_status, analyst_note }) }),
  explain: (transaction_id: number, top_k = 12) =>
    req<Explanation>('/api/explain', { method: 'POST', body: json({ transaction_id, top_k }) }),
  overview: (source?: Source) => req<Overview>(`/api/stats/overview${source ? `?source=${source}` : ''}`),
  thresholds: (model_id?: string) => req<Thresholds>(`/api/config/threshold${model_id ? `?model_id=${model_id}` : ''}`),
  setThresholds: (body: { model_id?: string; alert_threshold?: number; review_threshold?: number; reset_to_validated?: boolean }) =>
    req<Thresholds>('/api/config/threshold', { method: 'PUT', body: json(body) }),
  uploadCsv: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<{ job_id: string; rows: number; warnings: string[] }>('/api/upload/csv', { method: 'POST', body: fd })
  },
  batch: (id: string) => req<BatchJob>(`/api/batch/${id}`),
  batches: () => req<{ jobs: BatchJob[] }>('/api/batch'),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  metrics: (strategy = 'stratified') => req<any>(`/api/metrics?strategy=${strategy}`),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  experiments: () => req<any>('/api/experiments'),
  replayNext: (n: number) => req<{ note: string; items: TxRow[]; position: number; total: number }>(`/api/replay/next?n=${n}`, { method: 'POST' }),
  replayStatus: () => req<{ note: string; position: number; total: number }>('/api/replay/status'),
  replayReset: () => req('/api/replay/reset', { method: 'POST' }),
}
