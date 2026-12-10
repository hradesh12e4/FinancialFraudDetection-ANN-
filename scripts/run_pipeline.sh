#!/usr/bin/env bash
# Rebuild every generated artifact from the raw dataset: data, models, reports, figures, notebooks.
# Runs on CPU. Pass extra seeds for the sensitivity study with SEEDS="7 123" (default).
set -euo pipefail

cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-7 123}"

echo "== dataset =="
uv run python -m fraud.data.acquire
uv run python -m fraud.data.eda

for strategy in stratified chronological; do
  echo "== experiments: ${strategy} =="
  # shellcheck disable=SC2086
  uv run python -m fraud.training.experiments --strategy "${strategy}" --fresh-prepare --seeds ${SEEDS}
  uv run python -m fraud.evaluation.report --strategy "${strategy}"
done

echo "== explainability =="
uv run python -m fraud.explainability.shap_explain --strategy stratified --model F
uv run python -m fraud.explainability.shap_explain --strategy chronological --model F

echo "== notebooks =="
uv run python scripts/build_notebooks.py --execute

echo "== tests =="
uv run pytest -q

echo "Done. Reports in reports/, figures in docs/figures/, model bundles in models/."
