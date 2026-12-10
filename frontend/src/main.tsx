import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import './index.css'
import Layout from './Layout'
import { AppProvider } from './context'
import Overview from './pages/Overview'
import Explorer from './pages/Explorer'
import Investigation from './pages/Investigation'
import Batch from './pages/Batch'
import Performance from './pages/Performance'
import Settings from './pages/Settings'
import { PageHeader } from './ui'

function NotFound() {
  return (
    <div>
      <PageHeader title="Page not found" />
      <p className="text-sm">
        This address has no page. <Link className="underline" to="/">Go to the overview</Link>.
      </p>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Overview />} />
            <Route path="transactions" element={<Explorer />} />
            <Route path="investigation" element={<Investigation />} />
            <Route path="batch" element={<Batch />} />
            <Route path="performance" element={<Performance />} />
            <Route path="settings" element={<Settings />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProvider>
  </StrictMode>,
)
