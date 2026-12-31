"""Deterministic synthetic dataset generator with 6 planted pipeline defects."""

from __future__ import annotations

import calendar
import csv
import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from faker import Faker

from src.paths import LakehousePaths
from src.utils.config_loader import load_config

DEFAULT_SEED = 42
ORPHAN_PROJECT_IDS = ("PRJ-9991", "PRJ-9992")
GST_TRUE_FLAGS = ("Y", "YES", "1", "true")
GST_FALSE_FLAGS = ("N", "NO", "0", "false")
CLIENT_SECTORS = (
    "Transport",
    "Water Utilities",
    "Energy Grid",
    "Municipal Civil",
)
TRADE_SPECIALTIES = (
    "Civil Earthworks",
    "Drainage & Stormwater",
    "Asphalt & Paving",
    "Electrical Conduit",
    "Structural Concrete",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_csv(
    file_path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(file_path: Path, payload: Any) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)


def _build_projects(
    hubs: list[dict[str, Any]], rng: random.Random, fake: Faker
) -> list[dict[str, Any]]:
    """Create 24 deterministic AU civil projects (6 per hub, zero PII)."""
    projects: list[dict[str, Any]] = []
    project_num = 1001
    for hub in hubs:
        for idx in range(6):
            sector = CLIENT_SECTORS[idx % len(CLIENT_SECTORS)]
            street = fake.street_name()
            contract_val = round(rng.uniform(450_000.0, 2_850_000.0), 2)
            budget_val = round(contract_val * rng.uniform(0.76, 0.88), 2)
            projects.append(
                {
                    "project_id": f"PRJ-{project_num}",
                    "project_name": f"{hub['city']} {sector} - {street}",
                    "region_code": hub["region_code"],
                    "city": hub["city"],
                    "client_sector": sector,
                    "contract_value_aud": contract_val,
                    "budget_aud": budget_val,
                    "start_date": "2025-01-01",
                    "planned_end_date": "2025-12-31",
                    "status": "ACTIVE",
                }
            )
            project_num += 1
    return projects


def _build_crew_rate_history(
    hubs: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create 20 crews with an 8% to 12% SCD2 hourly rate hike on 2025-07-01."""
    history_rows: list[dict[str, Any]] = []
    hike_pcts: list[float] = []
    crew_num = 1

    for hub in hubs:
        for idx in range(5):
            crew_id = f"CRW-{crew_num:02d}"
            trade = TRADE_SPECIALTIES[idx % len(TRADE_SPECIALTIES)]
            base_rate = round(rng.uniform(88.0, 132.0), 2)
            hike_mult = rng.uniform(1.08, 1.12)
            hiked_rate = round(base_rate * hike_mult, 2)
            actual_pct = round(((hiked_rate / base_rate) - 1.0) * 100.0, 2)
            hike_pcts.append(actual_pct)

            history_rows.append(
                {
                    "crew_id": crew_id,
                    "crew_name": f"{hub['region_code']} {trade} Crew {idx + 1}",
                    "region_code": hub["region_code"],
                    "trade_specialty": trade,
                    "hourly_rate_aud": base_rate,
                    "effective_from": "2025-01-01",
                    "effective_to": "2025-06-30",
                    "is_current": False,
                }
            )
            history_rows.append(
                {
                    "crew_id": crew_id,
                    "crew_name": f"{hub['region_code']} {trade} Crew {idx + 1}",
                    "region_code": hub["region_code"],
                    "trade_specialty": trade,
                    "hourly_rate_aud": hiked_rate,
                    "effective_from": "2025-07-01",
                    "effective_to": "9999-12-31",
                    "is_current": True,
                }
            )
            crew_num += 1

    summary = {
        "rate_hike_effective_date": "2025-07-01",
        "crews_updated": crew_num - 1,
        "min_hike_pct": min(hike_pcts),
        "max_hike_pct": max(hike_pcts),
    }
    return history_rows, summary


def _random_date_in_month(year: int, month: int, rng: random.Random) -> date:
    days_in_month = calendar.monthrange(year, month)[1]
    return date(year, month, rng.randint(1, days_in_month))


def _generate_invoices(
    paths: LakehousePaths,
    projects: list[dict[str, Any]],
    months: list[int],
    year: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate monthly ERP job invoices with duplicates, orphans, and nulls."""
    out_dir = paths.raw_source_dir("erp_job_invoices")
    fieldnames = [
        "invoice_id",
        "project_id",
        "region_code",
        "invoice_date",
        "due_date",
        "batch_month",
        "subtotal_aud",
        "gst_flag",
        "gst_aud",
        "total_aud",
        "invoice_status",
        "updated_at_utc",
    ]

    invoice_seq = 10001
    prev_clean_rows: list[dict[str, Any]] = []
    total_rows = 0
    exact_dup_ids: list[str] = []
    updated_dup_ids: list[str] = []
    orphan_ids: list[str] = []
    orphan_impact_aud = 0.0
    null_pk_count = 0
    neg_subtotal_count = 0
    files_written: list[str] = []

    for month in months:
        batch_label = f"{year}-{month:02d}"
        month_rows: list[dict[str, Any]] = []
        clean_this_month: list[dict[str, Any]] = []
        base_count = 240

        for _ in range(base_count):
            proj = rng.choice(projects)
            inv_date = _random_date_in_month(year, month, rng)
            due_date = inv_date + timedelta(days=30)
            seasonal_factor = 1.0 + (0.08 if month in (3, 6, 9, 11) else 0.0)
            subtotal = round(rng.uniform(4200.0, 38500.0) * seasonal_factor, 2)
            is_taxable = rng.random() < 0.85
            gst_flag = rng.choice(GST_TRUE_FLAGS if is_taxable else GST_FALSE_FLAGS)
            gst_aud = round(subtotal * 0.10, 2) if is_taxable else 0.0
            total_aud = round(subtotal + gst_aud, 2)
            status = rng.choices(["ISSUED", "PAID", "APPROVED"], weights=[45, 40, 15])[
                0
            ]
            updated_ts = f"{inv_date.isoformat()}T09:{rng.randint(10, 55):02d}:00Z"

            row = {
                "invoice_id": f"INV-{year}-{invoice_seq}",
                "project_id": proj["project_id"],
                "region_code": proj["region_code"],
                "invoice_date": inv_date.isoformat(),
                "due_date": due_date.isoformat(),
                "batch_month": batch_label,
                "subtotal_aud": subtotal,
                "gst_flag": gst_flag,
                "gst_aud": gst_aud,
                "total_aud": total_aud,
                "invoice_status": status,
                "updated_at_utc": updated_ts,
            }
            invoice_seq += 1
            month_rows.append(row)
            clean_this_month.append(row)

        # Defect 3: ~2% cross-batch duplicates (exact + late-status updates)
        if prev_clean_rows:
            dup_sample = rng.sample(prev_clean_rows, k=5)
            for idx, orig in enumerate(dup_sample):
                dup_row = dict(orig)
                dup_row["batch_month"] = batch_label
                if idx < 3:
                    exact_dup_ids.append(dup_row["invoice_id"])
                else:
                    dup_row["invoice_status"] = "PAID"
                    dup_row["updated_at_utc"] = f"{year}-{month:02d}-04T14:30:00Z"
                    updated_dup_ids.append(dup_row["invoice_id"])
                month_rows.append(dup_row)

        # Defect 4: 2 orphan project FK invoices per month (PRJ-9991, PRJ-9992)
        for orphan_prj in ORPHAN_PROJECT_IDS:
            inv_date = _random_date_in_month(year, month, rng)
            subtotal = round(rng.uniform(7500.0, 24000.0), 2)
            gst_aud = round(subtotal * 0.10, 2)
            total_aud = round(subtotal + gst_aud, 2)
            inv_id = f"INV-{year}-{invoice_seq}"
            invoice_seq += 1
            orphan_ids.append(inv_id)
            orphan_impact_aud = round(orphan_impact_aud + total_aud, 2)
            month_rows.append(
                {
                    "invoice_id": inv_id,
                    "project_id": orphan_prj,
                    "region_code": rng.choice(["NSW", "VIC", "QLD", "WA"]),
                    "invoice_date": inv_date.isoformat(),
                    "due_date": (inv_date + timedelta(days=30)).isoformat(),
                    "batch_month": batch_label,
                    "subtotal_aud": subtotal,
                    "gst_flag": "Y",
                    "gst_aud": gst_aud,
                    "total_aud": total_aud,
                    "invoice_status": "ISSUED",
                    "updated_at_utc": f"{inv_date.isoformat()}T11:00:00Z",
                }
            )

        # Defect 5a: 1 null invoice_id and 1 negative subtotal per month
        inv_date = _random_date_in_month(year, month, rng)
        proj = rng.choice(projects)
        month_rows.append(
            {
                "invoice_id": "",
                "project_id": proj["project_id"],
                "region_code": proj["region_code"],
                "invoice_date": inv_date.isoformat(),
                "due_date": (inv_date + timedelta(days=30)).isoformat(),
                "batch_month": batch_label,
                "subtotal_aud": 6400.0,
                "gst_flag": "Y",
                "gst_aud": 640.0,
                "total_aud": 7040.0,
                "invoice_status": "ISSUED",
                "updated_at_utc": f"{inv_date.isoformat()}T12:00:00Z",
            }
        )
        null_pk_count += 1

        neg_sub = round(-rng.uniform(1200.0, 4800.0), 2)
        neg_gst = round(neg_sub * 0.10, 2)
        month_rows.append(
            {
                "invoice_id": f"INV-{year}-{invoice_seq}",
                "project_id": proj["project_id"],
                "region_code": proj["region_code"],
                "invoice_date": inv_date.isoformat(),
                "due_date": (inv_date + timedelta(days=30)).isoformat(),
                "batch_month": batch_label,
                "subtotal_aud": neg_sub,
                "gst_flag": "Y",
                "gst_aud": neg_gst,
                "total_aud": round(neg_sub + neg_gst, 2),
                "invoice_status": "ISSUED",
                "updated_at_utc": f"{inv_date.isoformat()}T12:15:00Z",
            }
        )
        invoice_seq += 1
        neg_subtotal_count += 1

        out_file = out_dir / f"invoices_{year}_{month:02d}.csv"
        _write_csv(out_file, fieldnames, month_rows)
        files_written.append(out_file.name)
        total_rows += len(month_rows)
        prev_clean_rows = clean_this_month

    return {
        "total_rows": total_rows,
        "files_written": files_written,
        "defect_3": {
            "exact_duplicates": len(exact_dup_ids),
            "updated_duplicates": len(updated_dup_ids),
            "total_duplicates": len(exact_dup_ids) + len(updated_dup_ids),
            "sample_invoice_ids": (exact_dup_ids + updated_dup_ids)[:10],
        },
        "defect_4": {
            "orphan_project_ids": list(ORPHAN_PROJECT_IDS),
            "orphan_invoice_count": len(orphan_ids),
            "orphan_financial_impact_aud": orphan_impact_aud,
            "orphan_invoice_ids": orphan_ids,
        },
        "defect_5_invoices": {
            "null_invoice_id_count": null_pk_count,
            "negative_invoice_subtotal_count": neg_subtotal_count,
        },
    }


def _generate_work_orders(
    paths: LakehousePaths,
    projects: list[dict[str, Any]],
    crew_ids_by_region: dict[str, list[str]],
    months: list[int],
    year: int,
    rng: random.Random,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Generate paginated work order JSON pages with 429 flags and 7-day overlap."""
    out_dir = paths.raw_source_dir("field_work_orders_api")
    page_size = 50
    wo_seq = 50001
    global_page_num = 0
    http_429_pages: list[str] = []
    overlap_emitted = 0
    late_status_updates = 0
    invalid_status_ids: list[str] = []
    planted_anomalies: list[dict[str, Any]] = []
    work_orders_by_month: dict[int, list[dict[str, Any]]] = {}
    prev_month_tail: list[dict[str, Any]] = []
    total_records = 0

    anomaly_targets = {
        (2, "QLD", 14),
        (4, "NSW", 19),
        (6, "VIC", 11),
        (8, "WA", 22),
        (10, "NSW", 8),
        (11, "QLD", 25),
    }

    for month in months:
        batch_label = f"{year}-{month:02d}"
        days_in_month = calendar.monthrange(year, month)[1]
        month_records: list[dict[str, Any]] = []
        clean_month_orders: list[dict[str, Any]] = []

        # Defect 2b: 7-day watermark overlap re-emitted from previous month
        if prev_month_tail:
            for idx, orig in enumerate(prev_month_tail):
                overlap_row = dict(orig)
                overlap_row["batch_month"] = batch_label
                if idx % 3 == 0 and overlap_row["work_status"] != "COMPLETED":
                    overlap_row["work_status"] = "COMPLETED"
                    overlap_row["completed_date"] = f"{year}-{month:02d}-02"
                    overlap_row["updated_at_utc"] = f"{year}-{month:02d}-02T16:45:00Z"
                    late_status_updates += 1
                month_records.append(overlap_row)
                overlap_emitted += 1

        for _ in range(260):
            proj = rng.choice(projects)
            region = proj["region_code"]
            crew_id = rng.choice(crew_ids_by_region[region])
            sched_date = _random_date_in_month(year, month, rng)
            weekday_mult = 1.12 if sched_date.weekday() in (1, 2, 3) else 0.90
            est_cost = round(rng.uniform(2200.0, 14500.0) * weekday_mult, 2)
            weather_delay = rng.random() < 0.14
            variance = rng.uniform(1.08, 1.24) if weather_delay else rng.uniform(
                0.92, 1.10
            )
            actual_cost = round(est_cost * variance, 2)
            status = rng.choices(
                ["COMPLETED", "IN_PROGRESS", "SCHEDULED"], weights=[72, 18, 10]
            )[0]
            comp_date = (
                (sched_date + timedelta(days=rng.randint(0, 3))).isoformat()
                if status == "COMPLETED"
                else None
            )
            wo_id = f"WO-{year}-{wo_seq}"
            wo_seq += 1

            record = {
                "work_order_id": wo_id,
                "project_id": proj["project_id"],
                "crew_id": crew_id,
                "region_code": region,
                "scheduled_date": sched_date.isoformat(),
                "completed_date": comp_date,
                "work_status": status,
                "estimated_cost_aud": est_cost,
                "actual_cost_aud": actual_cost,
                "weather_delay_flag": weather_delay,
                "updated_at_utc": f"{sched_date.isoformat()}T17:00:00Z",
                "batch_month": batch_label,
            }
            month_records.append(record)
            clean_month_orders.append(record)

        # Plant interpretable cost spikes for Milestone 5 anomaly detection
        for target_month, target_region, target_day in sorted(anomaly_targets):
            if target_month != month:
                continue
            region_projects = [
                p for p in projects if p["region_code"] == target_region
            ]
            proj = rng.choice(region_projects)
            crew_id = rng.choice(crew_ids_by_region[target_region])
            spike_date = date(year, month, min(target_day, days_in_month))
            est_cost = round(rng.uniform(10000.0, 14000.0), 2)
            actual_cost = round(est_cost * rng.uniform(3.0, 3.6), 2)
            wo_id = f"WO-{year}-{wo_seq}"
            wo_seq += 1
            record = {
                "work_order_id": wo_id,
                "project_id": proj["project_id"],
                "crew_id": crew_id,
                "region_code": target_region,
                "scheduled_date": spike_date.isoformat(),
                "completed_date": spike_date.isoformat(),
                "work_status": "COMPLETED",
                "estimated_cost_aud": est_cost,
                "actual_cost_aud": actual_cost,
                "weather_delay_flag": True,
                "updated_at_utc": f"{spike_date.isoformat()}T19:00:00Z",
                "batch_month": batch_label,
            }
            month_records.append(record)
            clean_month_orders.append(record)
            planted_anomalies.append(
                {
                    "work_order_id": wo_id,
                    "region_code": target_region,
                    "scheduled_date": spike_date.isoformat(),
                    "actual_cost_aud": actual_cost,
                }
            )

        # Defect 5b: Invalid work_status ("PENDING_X")
        invalid_per_month = 2 if month % 2 == 0 else 1
        for _ in range(invalid_per_month):
            proj = rng.choice(projects)
            region = proj["region_code"]
            sched_date = _random_date_in_month(year, month, rng)
            wo_id = f"WO-{year}-{wo_seq}"
            wo_seq += 1
            invalid_status_ids.append(wo_id)
            month_records.append(
                {
                    "work_order_id": wo_id,
                    "project_id": proj["project_id"],
                    "crew_id": rng.choice(crew_ids_by_region[region]),
                    "region_code": region,
                    "scheduled_date": sched_date.isoformat(),
                    "completed_date": None,
                    "work_status": "PENDING_X",
                    "estimated_cost_aud": 5200.0,
                    "actual_cost_aud": 5100.0,
                    "weather_delay_flag": False,
                    "updated_at_utc": f"{sched_date.isoformat()}T10:00:00Z",
                    "batch_month": batch_label,
                }
            )

        # Paginate into JSON pages; flag every 5th global page for HTTP 429
        month_dir = out_dir / batch_label
        total_pages = (len(month_records) + page_size - 1) // page_size
        for page_idx in range(total_pages):
            global_page_num += 1
            page_records = month_records[
                page_idx * page_size : (page_idx + 1) * page_size
            ]
            simulate_429 = global_page_num % 5 == 0
            page_rel = f"{batch_label}/page_{page_idx + 1:03d}.json"
            if simulate_429:
                http_429_pages.append(page_rel)

            payload = {
                "batch_month": batch_label,
                "page": page_idx + 1,
                "total_pages": total_pages,
                "global_page_number": global_page_num,
                "simulate_http_429": simulate_429,
                "record_count": len(page_records),
                "records": page_records,
            }
            _write_json(month_dir / f"page_{page_idx + 1:03d}.json", payload)

        total_records += len(month_records)
        work_orders_by_month[month] = clean_month_orders

        # Capture last 7 days of current month for next month's overlap
        cutoff = date(year, month, days_in_month) - timedelta(days=6)
        tail = [
            r
            for r in clean_month_orders
            if date.fromisoformat(r["scheduled_date"]) >= cutoff
        ]
        prev_month_tail = tail[:20]

    summary = {
        "total_records": total_records,
        "total_pages": global_page_num,
        "defect_2": {
            "http_429_every_nth_page": 5,
            "http_429_page_count": len(http_429_pages),
            "http_429_pages": http_429_pages,
            "overlap_window_days": 7,
            "overlap_rows_emitted": overlap_emitted,
            "late_status_updates": late_status_updates,
        },
        "defect_5_work_orders": {
            "invalid_status_value": "PENDING_X",
            "invalid_status_count": len(invalid_status_ids),
            "sample_work_order_ids": invalid_status_ids[:10],
        },
        "planted_cost_anomalies": planted_anomalies,
    }
    return work_orders_by_month, summary


def _generate_timesheets(
    paths: LakehousePaths,
    work_orders_by_month: dict[int, list[dict[str, Any]]],
    months: list[int],
    year: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate monthly timesheets with Month 2 drift, bad hours, and late June rows."""
    out_dir = paths.raw_source_dir("subcontractor_timesheets")
    ts_seq = 80001
    total_rows = 0
    drift_files: list[str] = []
    drift_rows = 0
    neg_hours_count = 0
    impossible_hours_count = 0
    late_june_ids: list[str] = []
    files_written: list[str] = []

    for month in months:
        batch_label = f"{year}-{month:02d}"
        use_drift = month >= 2
        hours_col = "logged_hrs" if use_drift else "hours_worked"
        fieldnames = [
            "timesheet_id",
            "work_order_id",
            "project_id",
            "crew_id",
            "region_code",
            "work_date",
            hours_col,
            "overtime_hours",
            "batch_month",
            "submitted_at_utc",
        ]
        if use_drift:
            fieldnames.append("field_notes")

        month_orders = work_orders_by_month[month]
        month_rows: list[dict[str, Any]] = []

        for _ in range(420):
            wo = rng.choice(month_orders)
            hours = round(rng.uniform(6.0, 10.5), 2)
            overtime = round(max(0.0, hours - 8.0), 2)
            row: dict[str, Any] = {
                "timesheet_id": f"TS-{year}-{ts_seq}",
                "work_order_id": wo["work_order_id"],
                "project_id": wo["project_id"],
                "crew_id": wo["crew_id"],
                "region_code": wo["region_code"],
                "work_date": wo["scheduled_date"],
                hours_col: hours,
                "overtime_hours": overtime,
                "batch_month": batch_label,
                "submitted_at_utc": f"{wo['scheduled_date']}T18:30:00Z",
            }
            if use_drift:
                row["field_notes"] = rng.choice(
                    ["Routine shift", "Site safety check OK", "Wet ground prep", ""]
                )
            ts_seq += 1
            month_rows.append(row)

        # Defect 5c: 1 negative hour (-3.5) and 1 impossible hour (31.0) per month
        for bad_hours in (-3.5, 31.0):
            wo = rng.choice(month_orders)
            row = {
                "timesheet_id": f"TS-{year}-{ts_seq}",
                "work_order_id": wo["work_order_id"],
                "project_id": wo["project_id"],
                "crew_id": wo["crew_id"],
                "region_code": wo["region_code"],
                "work_date": wo["scheduled_date"],
                hours_col: bad_hours,
                "overtime_hours": 0.0,
                "batch_month": batch_label,
                "submitted_at_utc": f"{wo['scheduled_date']}T19:00:00Z",
            }
            if use_drift:
                row["field_notes"] = "Manual adjustment entry"
            ts_seq += 1
            month_rows.append(row)
            if bad_hours < 0:
                neg_hours_count += 1
            else:
                impossible_hours_count += 1

        # Defect 6b: 15 late-arriving June timesheets landed in July batch
        if month == 7 and 6 in work_orders_by_month:
            june_orders = work_orders_by_month[6]
            for idx in range(15):
                wo = june_orders[idx % len(june_orders)]
                june_day = 20 + (idx % 10)
                late_work_date = f"{year}-06-{june_day:02d}"
                ts_id = f"TS-{year}-{ts_seq}"
                ts_seq += 1
                late_june_ids.append(ts_id)
                row = {
                    "timesheet_id": ts_id,
                    "work_order_id": wo["work_order_id"],
                    "project_id": wo["project_id"],
                    "crew_id": wo["crew_id"],
                    "region_code": wo["region_code"],
                    "work_date": late_work_date,
                    hours_col: 8.5,
                    "overtime_hours": 0.5,
                    "batch_month": batch_label,
                    "submitted_at_utc": f"{year}-07-04T08:15:00Z",
                    "field_notes": "Late June contractor docket",
                }
                month_rows.append(row)

        out_file = out_dir / f"timesheets_{year}_{month:02d}.csv"
        _write_csv(out_file, fieldnames, month_rows)
        files_written.append(out_file.name)
        total_rows += len(month_rows)
        if use_drift:
            drift_files.append(out_file.name)
            drift_rows += len(month_rows)

    return {
        "total_rows": total_rows,
        "files_written": files_written,
        "defect_1": {
            "drift_start_month": f"{year}-02",
            "renamed_column": {"from": "hours_worked", "to": "logged_hrs"},
            "added_column": "field_notes",
            "affected_file_count": len(drift_files),
            "affected_row_count": drift_rows,
        },
        "defect_5_timesheets": {
            "negative_hours_value": -3.5,
            "negative_hours_count": neg_hours_count,
            "impossible_hours_value": 31.0,
            "impossible_hours_count": impossible_hours_count,
        },
        "defect_6_late_june": {
            "late_june_timesheets_in_july_count": len(late_june_ids),
            "late_june_timesheet_ids": late_june_ids,
        },
    }


def generate_all_sources(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    months: list[int] | None = None,
) -> dict[str, Any]:
    """Generate all deterministic raw synthetic sources and defects manifest."""
    cfg = config if config is not None else load_config()
    hubs = cfg["hubs"]
    start_date = cfg.get("project", {}).get("start_date", "2025-01-01")
    year = int(start_date[:4])
    active_months = list(months) if months is not None else list(range(1, 13))

    rng = random.Random(seed)
    fake = Faker("en_AU")
    fake.seed_instance(seed)

    # Write reference tables for Silver FK validation and Gold SCD2 dimension
    ref_dir = paths.raw_source_dir("reference")
    projects = _build_projects(hubs, rng, fake)
    _write_csv(ref_dir / "projects.csv", list(projects[0].keys()), projects)

    crew_history, scd2_summary = _build_crew_rate_history(hubs, rng)
    _write_csv(
        ref_dir / "crew_rate_history.csv",
        list(crew_history[0].keys()),
        crew_history,
    )

    crew_ids_by_region: dict[str, list[str]] = {}
    for row in crew_history:
        if row["is_current"]:
            crew_ids_by_region.setdefault(row["region_code"], []).append(row["crew_id"])

    inv_summary = _generate_invoices(paths, projects, active_months, year, rng)
    wo_by_month, wo_summary = _generate_work_orders(
        paths, projects, crew_ids_by_region, active_months, year, rng
    )
    ts_summary = _generate_timesheets(paths, wo_by_month, active_months, year, rng)

    manifest: dict[str, Any] = {
        "generated_at_utc": _utc_now_iso(),
        "seed": seed,
        "year": year,
        "months_generated": active_months,
        "reference_counts": {
            "projects": len(projects),
            "crews": scd2_summary["crews_updated"],
            "crew_rate_history_rows": len(crew_history),
        },
        "source_counts": {
            "erp_job_invoices": inv_summary["total_rows"],
            "field_work_orders_api": wo_summary["total_records"],
            "subcontractor_timesheets": ts_summary["total_rows"],
        },
        "planted_defects": {
            "1_schema_drift": ts_summary["defect_1"],
            "2_api_429_and_overlap": wo_summary["defect_2"],
            "3_cross_batch_duplicates": inv_summary["defect_3"],
            "4_orphan_foreign_keys": inv_summary["defect_4"],
            "5_domain_null_status_corruption": {
                **inv_summary["defect_5_invoices"],
                **wo_summary["defect_5_work_orders"],
                **ts_summary["defect_5_timesheets"],
            },
            "6_scd2_rate_hike_and_late_june": {
                **scd2_summary,
                **ts_summary["defect_6_late_june"],
            },
        },
        "planted_cost_anomalies": wo_summary["planted_cost_anomalies"],
    }

    manifest_path = paths.control / "planted_defects_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest
