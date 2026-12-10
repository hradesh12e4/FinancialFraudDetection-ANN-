import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { api, type ModelInfo, type Thresholds } from './api'

interface AppState {
  models: ModelInfo[]
  active: ModelInfo | null
  thresholds: Thresholds | null
  apiError: string | null
  refresh: () => Promise<void>
}

const Ctx = createContext<AppState>({ models: [], active: null, thresholds: null, apiError: null, refresh: async () => {} })

export function AppProvider({ children }: { children: ReactNode }) {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [thresholds, setThresholds] = useState<Thresholds | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [m, t] = await Promise.all([api.models(), api.thresholds()])
      setModels(m.models)
      setActiveId(m.active)
      setThresholds(t)
      setApiError(null)
    } catch (e) {
      setApiError((e as Error).message)
    }
  }, [])

  useEffect(() => { refresh() }, [refresh])

  const active = models.find((m) => m.id === activeId) ?? null
  return <Ctx.Provider value={{ models, active, thresholds, apiError, refresh }}>{children}</Ctx.Provider>
}

export const useApp = () => useContext(Ctx)
