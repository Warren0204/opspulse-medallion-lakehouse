"""Live public REST API clients with retry backoff and offline cache fallback."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.paths import LakehousePaths
from src.utils.config_loader import load_config

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _request_json_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    timeout_seconds: int = 30,
    max_retries: int = 4,
    backoff_base_seconds: float = 1.0,
) -> tuple[Any, int]:
    """Execute GET request with exponential backoff and return (json_payload, retry_count)."""
    retries = 0
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout_seconds)
            if response.status_code in RETRYABLE_STATUS_CODES:
                raise requests.HTTPError(
                    f"Retryable HTTP {response.status_code} from {url}",
                    response=response,
                )
            response.raise_for_status()
            return response.json(), retries
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            retries += 1
            time.sleep(backoff_base_seconds * (2**attempt))

    raise RuntimeError(f"Failed GET {url} after {max_retries + 1} attempts") from last_error


def _read_cache(cache_path: Path) -> list[dict[str, Any]]:
    with cache_path.open("r", encoding="utf-8") as handle:
        data: list[dict[str, Any]] = json.load(handle)
    return data


def _write_cache(cache_path: Path, records: list[dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(records, handle, indent=2)


def fetch_open_meteo_weather(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    prefer_cache: bool = False,
) -> dict[str, Any]:
    """Fetch 2025 daily weather for all 4 Australian hubs with offline cache fallback."""
    cfg = config if config is not None else load_config()
    api_cfg = cfg["apis"]["open_meteo"]
    project_cfg = cfg["project"]
    cache_path = paths.raw_source_dir("api_cache") / api_cfg["cache_filename"]

    if prefer_cache and cache_path.exists():
        records = _read_cache(cache_path)
        return {
            "source": "open_meteo_weather",
            "mode": "cache",
            "record_count": len(records),
            "retries": 0,
            "cache_path": str(cache_path),
        }

    records: list[dict[str, Any]] = []
    total_retries = 0
    ingested_at = _utc_now_iso()

    try:
        for hub in cfg["hubs"]:
            params = {
                "latitude": hub["latitude"],
                "longitude": hub["longitude"],
                "start_date": project_cfg["start_date"],
                "end_date": project_cfg["end_date"],
                "daily": ",".join(api_cfg["daily_variables"]),
                "timezone": hub["timezone"],
            }
            payload, retries = _request_json_with_retry(
                url=api_cfg["base_url"],
                params=params,
                timeout_seconds=api_cfg["timeout_seconds"],
                max_retries=api_cfg["max_retries"],
                backoff_base_seconds=api_cfg["backoff_base_seconds"],
            )
            total_retries += retries

            daily = payload.get("daily", {})
            dates = daily.get("time", [])
            precips = daily.get("precipitation_sum", [])
            winds = daily.get("wind_speed_10m_max", [])
            temps = daily.get("temperature_2m_max", [])

            for idx, weather_date in enumerate(dates):
                records.append(
                    {
                        "weather_date": weather_date,
                        "region_code": hub["region_code"],
                        "city": hub["city"],
                        "state_iso": hub["state_iso"],
                        "precipitation_mm": precips[idx] if idx < len(precips) else None,
                        "wind_speed_max_kmh": winds[idx] if idx < len(winds) else None,
                        "temp_max_c": temps[idx] if idx < len(temps) else None,
                        "ingested_at_utc": ingested_at,
                        "source_mode": "live",
                    }
                )

        _write_cache(cache_path, records)
        return {
            "source": "open_meteo_weather",
            "mode": "live",
            "record_count": len(records),
            "retries": total_retries,
            "cache_path": str(cache_path),
        }
    except Exception:
        if cache_path.exists():
            cached = _read_cache(cache_path)
            return {
                "source": "open_meteo_weather",
                "mode": "cache_fallback",
                "record_count": len(cached),
                "retries": total_retries,
                "cache_path": str(cache_path),
            }
        raise


def fetch_nager_holidays(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    prefer_cache: bool = False,
) -> dict[str, Any]:
    """Fetch 2025 AU national and state public holidays mapped to the 4 hubs."""
    cfg = config if config is not None else load_config()
    api_cfg = cfg["apis"]["nager_date"]
    cache_path = paths.raw_source_dir("api_cache") / api_cfg["cache_filename"]

    if prefer_cache and cache_path.exists():
        records = _read_cache(cache_path)
        return {
            "source": "nager_au_holidays",
            "mode": "cache",
            "record_count": len(records),
            "retries": 0,
            "cache_path": str(cache_path),
        }

    ingested_at = _utc_now_iso()
    hubs = cfg["hubs"]

    try:
        payload, retries = _request_json_with_retry(
            url=api_cfg["base_url"],
            timeout_seconds=api_cfg["timeout_seconds"],
            max_retries=api_cfg["max_retries"],
            backoff_base_seconds=api_cfg["backoff_base_seconds"],
        )

        records: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for item in payload:
            holiday_date = item["date"]
            holiday_name = item.get("localName") or item.get("name", "")
            is_national = bool(item.get("global", False))
            counties = item.get("counties") or []
            holiday_types = ",".join(item.get("types") or [])

            target_hubs = (
                hubs
                if is_national or not counties
                else [h for h in hubs if h["state_iso"] in counties]
            )

            for hub in target_hubs:
                pk = (holiday_date, hub["region_code"], holiday_name)
                if pk in seen_keys:
                    continue
                seen_keys.add(pk)
                records.append(
                    {
                        "holiday_date": holiday_date,
                        "region_code": hub["region_code"],
                        "state_iso": hub["state_iso"],
                        "holiday_name": holiday_name,
                        "is_national": is_national,
                        "holiday_types": holiday_types,
                        "ingested_at_utc": ingested_at,
                        "source_mode": "live",
                    }
                )

        _write_cache(cache_path, records)
        return {
            "source": "nager_au_holidays",
            "mode": "live",
            "record_count": len(records),
            "retries": retries,
            "cache_path": str(cache_path),
        }
    except Exception:
        if cache_path.exists():
            cached = _read_cache(cache_path)
            return {
                "source": "nager_au_holidays",
                "mode": "cache_fallback",
                "record_count": len(cached),
                "retries": 0,
                "cache_path": str(cache_path),
            }
        raise


def fetch_all_public_apis(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    prefer_cache: bool = False,
) -> list[dict[str, Any]]:
    """Fetch both live public REST APIs and return run summaries."""
    cfg = config if config is not None else load_config()
    return [
        fetch_open_meteo_weather(paths=paths, config=cfg, prefer_cache=prefer_cache),
        fetch_nager_holidays(paths=paths, config=cfg, prefer_cache=prefer_cache),
    ]
