# OpsPulse Medallion Lakehouse - Build Checklist

Track every milestone exit gate here during the mandatory 5-minute shutdown ritual before `git push`.

## Milestone 0: Repo & Colab Bootstrap (Night 1 - Dec 26)
- [x] Public GitHub repo `opspulse-medallion-lakehouse` created (MIT license) and cloned locally
- [x] Fresh Google Drive folder `opspulse_lakehouse` created and mounted in Colab
- [x] `requirements.txt`, `.gitignore`, `pyproject.toml`, `config/sources_config.json` committed
- [x] `src/paths.py` and `src/utils/config_loader.py` committed
- [x] `notebooks/00_colab_bootstrap.ipynb` passes Spark 3.5.3 + Delta 3.2.1 write/read smoke test on Drive
- [x] Local `ruff check src` passes with 0 errors

## Milestone 1: Hybrid Data Sources & Planted Defects (Nights 1-2 - Dec 26-27)
- [x] `src/ingestion/api_clients.py` fetches live Open-Meteo 2025 AU weather and Nager.Date 2025 AU holidays (+ offline cache fallback)
- [x] `src/ingestion/data_generator.py` generates deterministic 12-month sources (Seed 42, AUD + 10% GST) with all 6 planted defects
- [x] `notebooks/01_source_generation_and_apis.ipynb` completes and writes `control/planted_defects_manifest.json`

## Milestone 2: Metadata-Driven Bronze Lakehouse (Night 2 - Dec 27)
- [x] `src/utils/audit.py` and `src/ingestion/bronze_loader.py` implemented
- [x] `notebooks/02_bronze_ingestion.ipynb` populates all 5 immutable Bronze Delta tables on Drive
- [x] `control/watermarks.json` updated with SHA-256 hashes and watermarks
- [x] Simulated HTTP 429 retries and recoveries logged in `control/pipeline_run_audit`

## Milestone 3: Data Contracts, Quarantine DLQ & Idempotent Silver MERGE (Nights 3-4 - Dec 28-29)
- [x] `src/quality/contracts.py` normalizes Month 2 schema drift (`logged_hrs` -> `hours_worked`) and runs Pandera `lazy=True`
- [x] `src/transformations/silver_merge.py` deduplicates, runs Delta `MERGE INTO`, and routes invalid/orphan rows to `silver_quarantine`
- [x] `notebooks/03_silver_quarantine_merge.ipynb` 7-day overlap double-run proves `delta_rows == 0` in Silver and Quarantine
- [x] `silver_quarantine` counts match `control/planted_defects_manifest.json` 100%

## Milestone 4: Gold Star Schema, SCD Type 2 & Parquet Exports (Nights 4-5 - Dec 29-30)
- [x] `src/transformations/gold_star_schema.py` builds `dim_date`, `dim_region`, `dim_project`, `dim_crew_scd2`, `fact_job_financials`, `fact_field_timesheets`
- [x] `notebooks/04_gold_star_schema_scd2.ipynb` verifies late-arriving June timesheets join to pre-July crew rates
- [x] Coalesced `gold_exports/*.parquet` written cleanly to Drive

## Milestone 5: Walk-Forward Forecasting, Anomalies & SHAP (Nights 5-6 - Dec 30 & Jan 2)
- [x] `src/analytics/forecasting.py` uses past-only `.shift(1)` lags and 4-week walk-forward LightGBM vs. seasonal naive baseline (WAPE/MAPE)
- [x] `src/analytics/anomalies.py` flags 14-day/4-week rolling cost z-score above 2.5
- [x] `notebooks/05_forecast_anomalies_shap.ipynb` exports `gold_forecast_and_anomalies.parquet` and SHAP driver chart

## Milestone 6: DuckDB Reconciliation & GitHub Actions CI (Night 6 - Jan 2)
- [ ] `src/quality/reconciliation.py` validates Bronze-to-Gold dollar conservation within 0.01%, 0 orphan FKs, and SCD2 temporal integrity
- [ ] Compact 2-month deterministic fixture committed to `tests/fixtures/`
- [ ] `tests/` suite and `.github/workflows/ci.yml` pass automatically with green badge on `main`

## Milestone 7: Power BI Semantic Model, RLS & VertiPaq (Night 7 - Jan 3)
- [ ] `powerbi/OpsPulse_Executive.pbix` built with single-direction Star Schema, DAX KPIs, and 3 executive pages
- [ ] Regional RLS (`NSW`, `VIC`, `QLD`, `WA`) verified with "View as Role" screenshot
- [ ] DAX Studio VertiPaq Analyzer profiling screenshot captured

## Milestone 8: Governance Docs & Diagrams (Night 7 - Jan 3)
- [ ] `docs/DATA_DICTIONARY.md` finalized
- [ ] `docs/SCHEMA_DRIFT_RUNBOOK.md` finalized
- [ ] `docs/ARCHITECTURE_NOTES.md` (ADR-001 to ADR-003) finalized
- [ ] `draw.io` architecture and Star Schema ERD diagrams exported
