# Fraud monitoring dashboard

React 19 + TypeScript + Tailwind CSS 4 + Recharts, built with Vite. It talks only to the FastAPI service in
`../backend`; it holds no data of its own.

```bash
npm install
npm run dev        # http://localhost:5173, proxies /api and /health to http://localhost:8000
npm run build      # type-check and build to dist/
```

Start the API first (from the repository root): `uv run uvicorn backend.app.main:app --port 8000`.

`VITE_API_BASE` (in `frontend/.env`) sets the API origin when the built app is served from somewhere
other than the dev server. Leave it empty to use same-origin requests through the proxy.

## Structure

| File | Purpose |
|---|---|
| `src/api.ts` | Typed API client and response types |
| `src/context.tsx` | Active model and thresholds shared by all pages |
| `src/Layout.tsx` | Navigation and the model/threshold bar |
| `src/Rail.tsx` | Threshold rail: score histogram with draggable, keyboard-operable alert and review handles |
| `src/ui.tsx` | Formatters, badges, score cells, panels, loading and error states |
| `src/TxDetail.tsx` | Case detail: features, SHAP contributions, analyst decision |
| `src/pages/` | Overview, Transaction explorer, Fraud investigation, Batch analysis, Model performance, Settings |

Design rules: every number comes from the API; risk levels use a glyph and text as well as colour;
replayed held-out records and CSV batch rows are always tagged with their source.
