# energy-forecast

Day-ahead electricity demand forecasting for ERCOT (EIA balancing authority `ERCO`).

Phase 1 status: ingestion (EIA + Open-Meteo), data-quality report, EDA. README is a stub.

```bash
bash scripts/bootstrap.sh        # install uv if missing, uv sync, create .env, run pytest
# put your EIA key in .env (EIA_API_KEY=...)
uv run python scripts/ingest.py
uv run python scripts/quality_report.py
uv run python scripts/eda.py
```
