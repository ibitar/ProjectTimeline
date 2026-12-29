"""Pure date, working-day calendar, and formatting helpers."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def days_between(d0, d1, inclusive: bool = True) -> int:
    """Return duration in days between two python dates."""
    delta = (d1 - d0).days
    return delta + 1 if inclusive else delta


def weeks_between(d0, d1, inclusive: bool = True) -> float:
    d = days_between(d0, d1, inclusive=inclusive)
    return d / 7.0


def to_date(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if pd.isna(x):
        return None

    if isinstance(x, pd.Timestamp):
        try:
            if x.tzinfo is not None:
                x = x.tz_convert("UTC").tz_localize(None)
        except AttributeError:
            pass
        return x.date()

    if isinstance(x, datetime):
        if x.tzinfo is not None:
            x = x.astimezone(timezone.utc).replace(tzinfo=None)
        return x.date()

    if isinstance(x, date):
        return x

    try:
        parsed = pd.to_datetime(x, errors="coerce")
    except Exception:
        try:
            parsed = pd.to_datetime(str(x), errors="coerce")
        except Exception:
            return None

    if pd.isna(parsed):
        return None

    if isinstance(parsed, datetime):
        return parsed.date()
    if isinstance(parsed, date):
        return parsed

    try:
        return pd.to_datetime(parsed, errors="coerce").date()
    except Exception:
        return None


def _ensure_busdaycalendar(busdaycal):
    """Return a numpy.busdaycalendar from a variety of inputs or None."""
    if busdaycal is None:
        return None

    if isinstance(busdaycal, np.busdaycalendar):
        return busdaycal

    if isinstance(busdaycal, dict):
        holidays_source = busdaycal.get("holidays")
    else:
        holidays_source = busdaycal

    try:
        holidays = pd.to_datetime(holidays_source, errors="coerce")
    except Exception:
        return None

    if hasattr(holidays, "dropna"):
        holidays = holidays.dropna()
    else:
        holidays = pd.Series(holidays).dropna()

    if len(holidays) == 0:
        return None

    try:
        holidays_np = holidays.to_numpy(dtype="datetime64[D]")
    except AttributeError:
        holidays_np = np.array(holidays, dtype="datetime64[D]")

    if holidays_np.size == 0:
        return None

    try:
        return np.busdaycalendar(holidays=holidays_np)
    except Exception:
        return None


def business_days_between(d0, d1, inclusive: bool = True, busdaycal=None) -> int:
    """Return number of working days between two dates, excluding weekends/holidays."""
    start = to_date(d0)
    end = to_date(d1)
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return 0

    d0_np = np.datetime64(start, "D")
    d1_np = np.datetime64(end, "D")
    if d1_np < d0_np:
        d0_np, d1_np = d1_np, d0_np

    normalized_calendar = _ensure_busdaycalendar(busdaycal)

    if normalized_calendar is None:
        bd = np.busday_count(d0_np, d1_np)
        if inclusive and np.is_busday(d1_np):
            bd += 1
    else:
        bd = np.busday_count(d0_np, d1_np, busdaycal=normalized_calendar)
        if inclusive and np.is_busday(d1_np, busdaycal=normalized_calendar):
            bd += 1

    return int(bd)


def leave_zones_to_holidays(zones):
    """Convert configured leave zones to business-day holidays for NumPy calendars."""
    if not zones:
        return None

    holidays = []
    for zone in zones:
        start = to_date(zone.get("start")) if isinstance(zone, dict) else None
        end = to_date(zone.get("end")) if isinstance(zone, dict) else None
        if start is None or end is None:
            continue
        if end < start:
            start, end = end, start
        rng = pd.bdate_range(start=start, end=end)
        if not rng.empty:
            holidays.append(rng.to_numpy(dtype="datetime64[D]"))

    if not holidays:
        return None

    return np.unique(np.concatenate(holidays))


def _safe_strftime(dt_obj, fmt: str, fallback: str = "%d/%m") -> str:
    """Format a date/datetime safely without crashing on bad user strftime patterns."""
    try:
        return dt_obj.strftime(fmt)
    except Exception:
        return dt_obj.strftime(fallback)


def _safe_date_formatter(fmt: str, fallback: str = "%d %b %Y") -> mdates.DateFormatter:
    """Return a Matplotlib DateFormatter, falling back if user format is invalid."""
    try:
        date(2025, 1, 15).strftime(fmt)
        return mdates.DateFormatter(fmt)
    except Exception:
        return mdates.DateFormatter(fallback)


def _safe_format_duration(dur_fmt: str, dur_unit: str, duration_days: int, duration_weeks: float) -> str:
    """Format task duration safely without crashing on invalid format strings."""
    try:
        if dur_unit == "Jours":
            return dur_fmt.format(d=duration_days, w=duration_weeks)
        return dur_fmt.format(w=duration_weeks, d=duration_days)
    except Exception:
        return f"{duration_days} j" if dur_unit == "Jours" else f"{duration_weeks:.1f} sem"


def _first_date_or_none(series):
    try:
        if series is None or len(series) == 0:
            return None
        s = pd.to_datetime(series, errors="coerce").dropna()
        return s.min().date() if not s.empty else None
    except Exception:
        return None


def _last_date_or_none(series):
    try:
        if series is None or len(series) == 0:
            return None
        s = pd.to_datetime(series, errors="coerce").dropna()
        return s.max().date() if not s.empty else None
    except Exception:
        return None


def _parse_date_or(default, value):
    try:
        return pd.to_datetime(value if value else default)
    except Exception:
        return pd.to_datetime(default)
