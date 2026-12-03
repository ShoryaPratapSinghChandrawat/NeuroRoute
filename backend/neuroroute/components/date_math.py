"""Deterministic date arithmetic tool (Phase 1 Task 6)."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Any


def _parse_iso(date_str: str) -> date:
    return date.fromisoformat(date_str.strip())


def today_iso() -> dict[str, Any]:
    """Return today's date in ISO format and weekday name."""
    d = date.today()
    return {"date": d.isoformat(), "weekday": d.strftime("%A")}


def days_between(start_date: str, end_date: str) -> dict[str, Any]:
    """Return the signed and absolute number of days between two ISO dates."""
    d1 = _parse_iso(start_date)
    d2 = _parse_iso(end_date)
    delta = (d2 - d1).days
    return {
        "start_date": d1.isoformat(),
        "end_date": d2.isoformat(),
        "days": delta,
        "abs_days": abs(delta),
    }


def add_days(base_date: str, days: int) -> dict[str, Any]:
    """Add (or subtract if negative) days from an ISO date."""
    d = _parse_iso(base_date)
    out = d + timedelta(days=days)
    return {
        "base_date": d.isoformat(),
        "days_added": days,
        "result_date": out.isoformat(),
        "weekday": out.strftime("%A"),
    }


def add_months(base_date: str, months: int) -> dict[str, Any]:
    """Add (or subtract if negative) calendar months to an ISO date."""
    d = _parse_iso(base_date)
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = calendar.monthrange(year, month)[1]
    out = date(year, month, min(d.day, last_day))
    return {
        "base_date": d.isoformat(),
        "months_added": months,
        "result_date": out.isoformat(),
        "weekday": out.strftime("%A"),
    }


def weekday_of(date_str: str) -> dict[str, Any]:
    """Return the weekday name for an ISO date."""
    d = _parse_iso(date_str)
    return {"date": d.isoformat(), "weekday": d.strftime("%A")}
