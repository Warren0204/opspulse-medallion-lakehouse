# OpsPulse Medallion Lakehouse - Locked Project Specification

## 1. Business Context
- **Entity:** OpsPulse Civil & Field Services (Australia)
- **Operating Hubs:** Sydney (`NSW`), Melbourne (`VIC`), Brisbane (`QLD`), Perth (`WA`)
- **Reporting Period:** Full-year 2025 (`2025-01-01` to `2025-12-31`)
- **Financial Standards:** Australian Dollars (`AUD`) with 10% Goods and Services Tax (`GST`)

## 2. Platform & Execution Boundaries
- **Compute:** Google Colab free tier running `pyspark==3.5.3` and `delta-spark==3.2.1`
- **Storage:** Persistent Google Drive root at `/content/drive/MyDrive/opspulse_lakehouse/`
- **Local Tooling:** Antigravity IDE (modular `src/` Python code and `pytest`), Power BI Desktop, DAX Studio
- **Branch Discipline:** `main` remains 100% pure Google Colab + Google Drive with zero Fabric runtime branching

## 3. Five Hybrid Data Sources (Zero API Keys, Zero PII)
1. **Open-Meteo Historical Weather Archive API:** 2025 daily precipitation, max wind speed, and max temperature for the 4 Australian hubs, with local JSON cache fallback.
2. **Nager.Date Public Holidays API:** 2025 Australian national and state-level holidays (`NSW`, `VIC`, `QLD`, `WA`).
3. **`erp_job_invoices`:** Deterministic monthly CSV batches (`SEED = 42`), AUD + 10% GST.
4. **`field_work_orders_api`:** Mock paginated JSON REST client with deterministic HTTP 429 throttling every 5th page and 7-day watermark lookback overlap.
5. **`subcontractor_timesheets`:** Deterministic monthly CSV batches (`SEED = 42`).

## 4. Six Planted Engineering Defects (Ground Truth in `control/planted_defects_manifest.json`)
1. **Month 2 Schema Drift:** Starting `2025-02`, `subcontractor_timesheets` renames `hours_worked` to `logged_hrs` and adds `field_notes`.
2. **REST API Throttling & Overlap:** Simulated HTTP 429 every 5th page requiring exponential backoff plus 7-day overlap batches.
3. **Cross-Batch Duplicates & Late Updates:** ~2% duplicate invoice/work-order lines and late status updates on existing `work_order_id`s.
4. **Orphan Foreign Keys:** Records referencing unregistered `project_id`s (`PRJ-9991`, `PRJ-9992`).
5. **Domain, Null & Timezone Corruption:** Null `invoice_id`s, negative or impossible hours (`-3.5`, `31.0`), mixed GST flags, invalid statuses (`PENDING_X`).
6. **SCD Type 2 Rate Hike & Late Arrivals:** Crew billing rates increase 8% to 12% on `2025-07-01`; 15 June timesheets arrive in July and must join to pre-July rates via `work_date BETWEEN effective_from AND effective_to`.

## 5. Quality, Analytics & Serving Gates
- **Dead-Letter Quarantine:** Pandera (`lazy=True`) routes every failing row and orphan FK to `delta/silver/silver_quarantine` with `error_rule`, `batch_id`, `raw_payload_json`, and `financial_impact_amount`.
- **Idempotency:** SHA-256 watermarks in `control/watermarks.json` + Delta `MERGE INTO`; Notebook `03` proves `delta_rows == 0` across a 7-day double-run.
- **Reconciliation & CI:** DuckDB enforces Bronze-to-Gold dollar conservation within 0.01%, zero orphan FKs, and SCD2 accuracy in GitHub Actions against a compact 2-month fixture.
- **DS Bridge:** Past-only `.shift(1)` lag features, 4-week chronological walk-forward LightGBM vs. seasonal naive (WAPE/MAPE), rolling cost z-score anomalies above 2.5, and SHAP feature drivers.
- **BI Serving:** Coalesced `gold_exports/*.parquet` feeding `powerbi/OpsPulse_Executive.pbix` with single-direction Star Schema, Regional RLS (`NSW`/`VIC`/`QLD`/`WA`), and DAX Studio VertiPaq profiling.
