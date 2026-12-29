"""Pure API service layer for ProjectTimeline v2 (no FastAPI/Streamlit dependency).

All business rules delegate directly to `core.*` and `render.*`.
"""

from __future__ import annotations

import io
import math
import os
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from core.dates import (
    _first_date_or_none,
    _last_date_or_none,
    _safe_date_formatter,
    business_days_between,
    leave_zones_to_holidays,
    to_date,
)
from core.io import build_excel_bytes, demo_dataframe, parse_combined_file
from core.planning import (
    _apply_planning_filters,
    _compute_kpi_metrics,
    _stable_color_index,
)
from core.validation import (
    _build_df_all_from_editors,
    _norm,
    _normalize_leave_zones_dataframe,
    _safe_int_series,
    _validate_editors,
    editor_dataframes_from_df,
)
from render.gantt import _safe_marker, export_figure_bytes

API_VERSION = "2.0.0"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
ALLOWED_IMAGE_FORMATS = {"png", "svg", "pdf"}
ALLOWED_DPI = {150, 200, 300}

IMAGE_MEDIA_TYPES = {
    "png": "image/png",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
}

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class ApiError(Exception):
    """Structured error raised by service helpers with an HTTP status code."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = int(status_code)
        self.message = str(message)


class _BytesUpload(io.BytesIO):
    """In-memory upload wrapper exposing `.name` and `.getvalue()` for `core.io`."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _iso_date(value: Any) -> str | None:
    d = to_date(value)
    return d.isoformat() if d is not None else None


def _relative_luminance(color: str) -> float:
    """Return approximate WCAG relative luminance (0..1) for a color string."""
    try:
        r, g, b = mcolors.to_rgb(color)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    except ValueError:
        return 0.0


def _darken_hex(color: str, factor: float = 0.55) -> str:
    """Darken a color string if needed for crisp contrast on white backgrounds."""
    try:
        r, g, b = mcolors.to_rgb(color)
        return mcolors.to_hex((r * factor, g * factor, b * factor))
    except ValueError:
        return "#333333"


def _default_group_colors(groups: list[str], existing: dict[str, str] | None = None) -> dict[str, str]:
    palette = plt.get_cmap("tab20").colors
    out: dict[str, str] = {}
    src = existing or {}
    for i, g in enumerate(groups):
        if not g:
            continue
        raw = src.get(g)
        if raw:
            try:
                out[g] = mcolors.to_hex(mcolors.to_rgba(raw))
                continue
            except ValueError:
                pass
        out[g] = mcolors.to_hex(palette[i % len(palette)])
    return out


def _df_to_task_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if df is None or df.empty:
        return records
    for row in df.to_dict(orient="records"):
        rec: dict[str, Any] = {
            "id": "" if pd.isna(row.get("id")) else str(row.get("id", "")).strip(),
            "title": "" if pd.isna(row.get("title")) else str(row.get("title", "")),
            "start": _iso_date(row.get("start")) or "",
            "end": _iso_date(row.get("end")) or "",
            "group": "" if pd.isna(row.get("group")) else str(row.get("group", "")).strip(),
            "progress": float(pd.to_numeric(row.get("progress", 0), errors="coerce") or 0.0),
            "depends_on": "" if pd.isna(row.get("depends_on")) else str(row.get("depends_on", "")),
        }
        if "duration_workdays" in row:
            rec["duration_workdays"] = int(row.get("duration_workdays") or 0)
        if "color" in row:
            rec["color"] = str(row.get("color") or "#808080")
        records.append(rec)
    return records


def _df_to_milestone_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if df is None or df.empty:
        return records
    for row in df.to_dict(orient="records"):
        start_val = row.get("date") if "date" in row else row.get("start")
        rec: dict[str, Any] = {
            "id": "" if pd.isna(row.get("id")) else str(row.get("id", "")).strip(),
            "title": "" if pd.isna(row.get("title")) else str(row.get("title", "")),
            "start": _iso_date(start_val) or "",
            "group": "" if pd.isna(row.get("group")) else str(row.get("group", "")).strip(),
            "depends_on": "" if pd.isna(row.get("depends_on")) else str(row.get("depends_on", "")),
            "marker": _safe_marker(row.get("marker", "v")),
        }
        if "color" in row:
            rec["color"] = str(row.get("color") or "#1f77b4")
        records.append(rec)
    return records


def _df_to_input_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if df is None or df.empty:
        return records
    for row in df.to_dict(orient="records"):
        d = _iso_date(row.get("date"))
        if not d:
            continue
        records.append({
            "date": d,
            "label": "" if pd.isna(row.get("label")) else str(row.get("label", "")),
        })
    return records


def _df_to_leave_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if df is None or df.empty:
        return records
    for row in df.to_dict(orient="records"):
        s = _iso_date(row.get("start"))
        e = _iso_date(row.get("end"))
        if not s or not e:
            continue
        lbl = row.get("label", "Congés")
        lbl_str = "Congés" if (pd.isna(lbl) or not str(lbl).strip()) else str(lbl).strip()
        records.append({"start": s, "end": e, "label": lbl_str})
    return records


def _df_to_holiday_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if df is None or df.empty:
        return records
    for row in df.to_dict(orient="records"):
        d = _iso_date(row.get("date"))
        if not d:
            continue
        records.append({"date": d})
    return records


def health_payload() -> dict[str, str]:
    """Return API health status and version."""
    return {"status": "ok", "version": API_VERSION}


def demo_payload() -> dict[str, Any]:
    """Return the demo project dataset matching the API JSON contract."""
    df_all = demo_dataframe()
    df_inputs = pd.DataFrame([
        {"date": "2025-09-10", "label": "Données A1 - EDV"},
        {"date": "2025-10-05", "label": "Données A2 - EDV"},
    ])
    tasks_df, ms_df, inputs_df = editor_dataframes_from_df(df_all, df_inputs)
    groups = list(dict.fromkeys([g for g in tasks_df["group"].tolist() if str(g).strip()]))
    return {
        "tasks": _df_to_task_records(tasks_df),
        "milestones": _df_to_milestone_records(ms_df),
        "inputs": _df_to_input_records(inputs_df),
        "leave_zones": [],
        "holidays": [],
        "group_colors": _default_group_colors(groups),
        "meta": {"source_name": "demo"},
    }


def parse_upload_payload(filename: str, content: bytes) -> dict[str, Any]:
    """Validate and parse an uploaded CSV/XLSX/XLS file into the API JSON contract."""
    safe_name = os.path.basename(filename or "").strip()
    if not safe_name:
        raise ApiError(400, "Nom de fichier manquant.")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ApiError(
            400,
            f"Extension non supportée ({ext or 'aucune'}). Extensions autorisées : .csv, .xlsx, .xls.",
        )
    if content is None or len(content) == 0:
        raise ApiError(400, "Le fichier importé est vide.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ApiError(
            413,
            f"Fichier trop volumineux ({len(content)} octets). Limite : {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo.",
        )

    warnings: list[str] = []
    try:
        df_all, extras = parse_combined_file(_BytesUpload(content, safe_name))
    except ValueError as e:
        raise ApiError(400, str(e)) from e
    except Exception as e:
        raise ApiError(400, f"Erreur lors de la lecture du fichier : {e}") from e

    df_all["start"] = pd.to_datetime(df_all["start"], errors="coerce").dt.date
    df_all["end"] = pd.to_datetime(df_all["end"], errors="coerce").dt.date
    bad_rows = int(df_all[["start", "end"]].isna().any(axis=1).sum())
    if bad_rows:
        warnings.append(f"{bad_rows} ligne(s) avec dates start/end invalides détectée(s).")

    # Warn (non-blocking) when a milestone has start > end
    ms_mask_all = _safe_int_series(df_all["milestone"], default=0) == 1 if "milestone" in df_all else pd.Series(False, index=df_all.index)
    inverted_ms: list[str] = []
    for row in df_all[ms_mask_all].itertuples(index=False):
        sd, ed = getattr(row, "start", None), getattr(row, "end", None)
        if sd is not None and ed is not None and not pd.isna(sd) and not pd.isna(ed) and sd > ed:
            inverted_ms.append(f"{row.id} ({sd.isoformat()} > {ed.isoformat()})")
    if inverted_ms:
        warnings.append(f"Jalon(s) avec date de début > date de fin : {', '.join(inverted_ms)}.")

    # Clamp out-of-range progress values (e.g. Excel TODAY() formulas > 100%)
    if "progress" in df_all.columns:
        raw_prog = pd.to_numeric(df_all["progress"], errors="coerce").fillna(0.0)
        clamped_notes: list[str] = []
        new_prog: list[float] = []
        for idx, val in raw_prog.items():
            fval = float(val)
            if fval < 0.0 or fval > 100.0:
                item_id = str(df_all.at[idx, "id"]).strip() or f"ligne {idx + 2}"
                clamped_notes.append(f"{item_id} ({fval:g}%)")
                new_prog.append(max(0.0, min(100.0, fval)))
            else:
                new_prog.append(fval)
        df_all["progress"] = new_prog
        if clamped_notes:
            warnings.append(f"Avancement borné dans [0, 100]% pour : {', '.join(clamped_notes)}.")

    # Disambiguate duplicate IDs on import so the planning still renders immediately
    seen_ids: set[str] = set()
    renamed_ids: list[str] = []
    new_ids: list[str] = []
    for raw_id in df_all["id"].fillna("").astype(str).str.strip().tolist():
        if not raw_id:
            new_ids.append(raw_id)
            continue
        if raw_id not in seen_ids:
            seen_ids.add(raw_id)
            new_ids.append(raw_id)
        else:
            suffix = 2
            while f"{raw_id}_{suffix}" in seen_ids:
                suffix += 1
            unique_id = f"{raw_id}_{suffix}"
            seen_ids.add(unique_id)
            new_ids.append(unique_id)
            renamed_ids.append(f"{raw_id} → {unique_id}")
    if renamed_ids:
        df_all["id"] = new_ids
        warnings.append(f"IDs dupliqués renommés à l'import : {', '.join(renamed_ids)}.")

    df_inputs = extras.get("inputs", pd.DataFrame(columns=["date", "label"]))
    df_leave = extras.get("leave_zones", pd.DataFrame(columns=["start", "end", "label"]))
    df_holidays = extras.get("holidays", pd.DataFrame(columns=["date"]))
    df_gc = extras.get("group_colors", pd.DataFrame(columns=["group", "color"]))

    tasks_df, ms_df, inputs_df = editor_dataframes_from_df(df_all, df_inputs)
    groups = list(dict.fromkeys([g for g in tasks_df["group"].tolist() if str(g).strip()]))
    existing_gc = (
        dict(zip(df_gc["group"].astype(str), df_gc["color"].astype(str)))
        if not df_gc.empty
        else {}
    )
    meta: dict[str, Any] = {"source_name": safe_name}
    if "planning_sheet" in extras:
        meta["planning_sheet"] = extras["planning_sheet"]

    return {
        "tasks": _df_to_task_records(tasks_df),
        "milestones": _df_to_milestone_records(ms_df),
        "inputs": _df_to_input_records(inputs_df),
        "leave_zones": _df_to_leave_records(df_leave),
        "holidays": _df_to_holiday_records(df_holidays),
        "group_colors": _default_group_colors(groups, existing_gc),
        "meta": meta,
        "warnings": warnings,
    }


def _records_to_editor_frames(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_tasks = payload.get("tasks") or []
    raw_ms = payload.get("milestones") or []
    raw_inputs = payload.get("inputs") or []
    raw_leaves = payload.get("leave_zones") or []
    raw_holidays = payload.get("holidays") or []

    task_cols = ["id", "title", "start", "end", "group", "progress", "depends_on"]
    df_tasks = pd.DataFrame(raw_tasks) if raw_tasks else pd.DataFrame(columns=task_cols)
    for col in task_cols:
        if col not in df_tasks:
            df_tasks[col] = 0 if col == "progress" else ""
    df_tasks = df_tasks[task_cols].copy()

    ms_cols = ["id", "title", "date", "group", "depends_on", "marker"]
    ms_rows = []
    for item in raw_ms:
        if isinstance(item, dict):
            row = dict(item)
            if "date" not in row or not row.get("date"):
                row["date"] = row.get("start")
            ms_rows.append(row)
    df_ms = pd.DataFrame(ms_rows) if ms_rows else pd.DataFrame(columns=ms_cols)
    for col in ms_cols:
        if col not in df_ms:
            df_ms[col] = "v" if col == "marker" else ""
    df_ms = df_ms[ms_cols].copy()

    df_inputs = pd.DataFrame(raw_inputs) if raw_inputs else pd.DataFrame(columns=["date", "label"])
    for col in ("date", "label"):
        if col not in df_inputs:
            df_inputs[col] = ""
    df_inputs = df_inputs[["date", "label"]].copy()

    df_leaves = pd.DataFrame(raw_leaves) if raw_leaves else pd.DataFrame(columns=["start", "end", "label"])
    for col in ("start", "end", "label"):
        if col not in df_leaves:
            df_leaves[col] = "Congés" if col == "label" else None
    df_leaves = df_leaves[["start", "end", "label"]].copy()

    df_holidays = pd.DataFrame(raw_holidays) if raw_holidays else pd.DataFrame(columns=["date"])
    if "date" not in df_holidays:
        df_holidays["date"] = None
    df_holidays = df_holidays[["date"]].copy()

    return df_tasks, df_ms, df_inputs, df_leaves, df_holidays


def compute_planning(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate, compute workdays, filter, KPIs, colors, dependencies, and axis range."""
    opts = payload.get("options") or {}
    inclusive_duration = bool(opts.get("inclusive_duration", True))
    selected_groups = [str(g).strip() for g in (opts.get("selected_groups") or []) if str(g).strip()]
    search_query = str(opts.get("search_query") or "").strip()
    show_today_line = bool(opts.get("show_today_line", True))
    today_date_raw = opts.get("today_date") or date.today().isoformat()
    today_date_obj = to_date(today_date_raw) or date.today()
    today_label = str(opts.get("today_label") if opts.get("today_label") is not None else "Aujourd'hui")
    today_color = str(opts.get("today_color") or "#dc2626")

    df_tasks_ed, df_ms_ed, df_inputs, df_leaves_raw, df_holidays = _records_to_editor_frames(payload)

    errors = _validate_editors(df_tasks_ed.copy(), df_ms_ed.copy())
    warnings: list[str] = []

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "kpis": _compute_kpi_metrics(pd.DataFrame(), pd.DataFrame(), [], inclusive_duration, None),
            "tasks": [],
            "milestones": [],
            "inputs": _df_to_input_records(df_inputs),
            "leave_zones": _df_to_leave_records(df_leaves_raw),
            "holidays": _df_to_holiday_records(df_holidays),
            "dependencies": [],
            "group_colors": dict(payload.get("group_colors") or {}),
            "available_groups": [],
            "x_range": {"min": None, "max": None},
            "today": {
                "visible": False,
                "date": today_date_obj.isoformat(),
                "label": today_label,
                "color": today_color,
            },
        }

    # Build combined normalized planning DataFrame
    df_all = _build_df_all_from_editors(df_tasks_ed, df_ms_ed)
    df_all["start"] = pd.to_datetime(df_all["start"], errors="coerce").dt.date
    df_all["end"] = pd.to_datetime(df_all["end"], errors="coerce").dt.date
    df_all["milestone"] = _safe_int_series(df_all["milestone"], default=0)
    df_all = df_all.sort_values("start").reset_index(drop=True)

    df_ms = df_all[df_all["milestone"] == 1].copy().reset_index(drop=True)
    df_tasks = df_all[df_all["milestone"] != 1].copy().reset_index(drop=True)

    # Clean inputs & holidays
    if not df_inputs.empty:
        df_inputs["date"] = pd.to_datetime(df_inputs["date"], errors="coerce").dt.date
        bad_in = int(df_inputs["date"].isna().sum())
        if bad_in:
            warnings.append(f"{bad_in} ligne(s) d'inputs ignorée(s) (date invalide).")
            df_inputs = df_inputs.dropna(subset=["date"]).copy()
    if not df_holidays.empty:
        df_holidays["date"] = pd.to_datetime(df_holidays["date"], errors="coerce").dt.date
        bad_h = int(df_holidays["date"].isna().sum())
        if bad_h:
            warnings.append(f"{bad_h} jour(s) férié(s) ignoré(s) (date invalide).")
            df_holidays = df_holidays.dropna(subset=["date"]).copy()

    # Leave zones & working day calendar
    df_leaves = _normalize_leave_zones_dataframe(df_leaves_raw)
    leave_zones_list = _df_to_leave_records(df_leaves)
    leave_holidays_np = leave_zones_to_holidays([
        {"start": to_date(z["start"]), "end": to_date(z["end"])}
        for z in leave_zones_list
    ])
    holiday_arrays: list[np.ndarray] = []
    if leave_holidays_np is not None and len(leave_holidays_np) > 0:
        holiday_arrays.append(leave_holidays_np)
    if not df_holidays.empty:
        official_np = pd.to_datetime(df_holidays["date"], errors="coerce").dropna().to_numpy(dtype="datetime64[D]")
        if official_np.size > 0:
            holiday_arrays.append(official_np)

    working_day_calendar = None
    if holiday_arrays:
        combined_holidays = np.unique(np.concatenate(holiday_arrays))
        if combined_holidays.size > 0:
            working_day_calendar = np.busdaycalendar(holidays=combined_holidays)

    # Compute working days per task before filtering
    if not df_tasks.empty:
        df_tasks["duration_workdays"] = [
            business_days_between(
                row.start,
                row.end,
                inclusive=inclusive_duration,
                busdaycal=working_day_calendar,
            )
            for row in df_tasks.itertuples(index=False)
        ]
    else:
        df_tasks["duration_workdays"] = pd.Series(dtype="int64")

    # Available groups (tasks + milestones)
    t_groups = [g for g in df_tasks["group"].dropna().astype(str).unique().tolist() if g.strip()] if not df_tasks.empty else []
    m_groups = [g for g in df_ms["group"].dropna().astype(str).unique().tolist() if g.strip()] if not df_ms.empty else []
    available_groups = list(dict.fromkeys(t_groups + m_groups))

    group_colors = _default_group_colors(available_groups, payload.get("group_colors") or {})

    # Apply filters (preserving linked milestones)
    df_tasks_f, df_ms_f = _apply_planning_filters(
        df_tasks, df_ms, selected_groups, search_query, _norm
    )
    if (selected_groups or search_query) and df_tasks_f.empty and df_ms_f.empty:
        warnings.append("Aucune activité ni jalon ne correspond aux filtres sélectionnés.")

    # Assign colors
    if not df_tasks_f.empty:
        df_tasks_f = df_tasks_f.copy().reset_index(drop=True)
        df_tasks_f["color"] = [
            group_colors.get(str(g).strip(), "#808080") for g in df_tasks_f["group"].tolist()
        ]
    ms_palette = plt.get_cmap("tab10").colors
    if not df_ms_f.empty:
        df_ms_f = df_ms_f.copy().reset_index(drop=True)
        ms_colors: list[str] = []
        for row in df_ms_f.itertuples(index=False):
            g_name = str(getattr(row, "group", "") or "").strip()
            if g_name and g_name in group_colors:
                ms_colors.append(group_colors[g_name])
            else:
                ms_colors.append(
                    mcolors.to_hex(ms_palette[_stable_color_index(row.id, row.title, len(ms_palette))])
                )
        df_ms_f["color"] = ms_colors

    # KPIs on filtered view
    kpis = _compute_kpi_metrics(
        df_tasks_f,
        df_ms_f,
        leave_zones_list,
        inclusive_duration=inclusive_duration,
        busdaycal=working_day_calendar,
    )

    # X range from filtered tasks/milestones (+ inputs & leave zones)
    visible_parts = [p[["start", "end"]] for p in (df_tasks_f, df_ms_f) if not p.empty]
    df_visible_range = pd.concat(visible_parts, ignore_index=True) if visible_parts else df_all
    data_min = _first_date_or_none(df_visible_range["start"]) or _first_date_or_none(df_visible_range["end"])
    data_max = _last_date_or_none(df_visible_range["end"]) or _last_date_or_none(df_visible_range["start"])

    if not df_inputs.empty:
        in_min = _first_date_or_none(df_inputs["date"])
        in_max = _last_date_or_none(df_inputs["date"])
        if in_min and (data_min is None or in_min < data_min):
            data_min = in_min
        if in_max and (data_max is None or in_max > data_max):
            data_max = in_max

    for z in leave_zones_list:
        zs, ze = to_date(z["start"]), to_date(z["end"])
        if zs and (data_min is None or zs < data_min):
            data_min = zs
        if ze and (data_max is None or ze > data_max):
            data_max = ze

    if data_min is None or data_max is None:
        today_fallback = date.today()
        data_min = today_fallback
        data_max = today_fallback

    if data_max <= data_min:
        data_max = data_min + timedelta(days=1)

    total_span = (data_max - data_min).days
    margin_days = max(1, int(round(total_span * 0.05)))
    x_min_date = data_min - timedelta(days=margin_days)
    x_max_date = data_max + timedelta(days=margin_days)

    today_visible = bool(show_today_line and (x_min_date <= today_date_obj <= x_max_date))

    # Build dependency edges with deterministic Y coordinates
    node_map: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(df_tasks_f.itertuples(index=False), start=1):
        nid = str(row.id).strip()
        if nid:
            node_map[nid] = {
                "start": row.start.isoformat(),
                "end": row.end.isoformat(),
                "y": float(idx),
            }
    for row in df_ms_f.itertuples(index=False):
        nid = str(row.id).strip()
        if nid:
            node_map[nid] = {
                "start": row.start.isoformat(),
                "end": row.start.isoformat(),
                "y": 0.0,
            }

    dependencies: list[dict[str, Any]] = []
    combined_nodes = pd.concat([df_tasks_f, df_ms_f], ignore_index=True) if (not df_tasks_f.empty or not df_ms_f.empty) else pd.DataFrame()
    if not combined_nodes.empty:
        for row in combined_nodes.itertuples(index=False):
            to_id = str(getattr(row, "id", "")).strip()
            raw_deps = getattr(row, "depends_on", "")
            if not to_id or pd.isna(raw_deps):
                continue
            cur = node_map.get(to_id)
            if not cur:
                continue
            for tok in str(raw_deps).split(","):
                from_id = tok.strip()
                if not from_id:
                    continue
                prev = node_map.get(from_id)
                if not prev:
                    continue
                dependencies.append({
                    "from_id": from_id,
                    "to_id": to_id,
                    "from_date": prev["end"],
                    "to_date": cur["start"],
                    "from_y": prev["y"],
                    "to_y": cur["y"],
                })

    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "kpis": kpis,
        "tasks": _df_to_task_records(df_tasks_f),
        "milestones": _df_to_milestone_records(df_ms_f),
        "inputs": _df_to_input_records(df_inputs),
        "leave_zones": leave_zones_list,
        "holidays": _df_to_holiday_records(df_holidays),
        "dependencies": dependencies,
        "group_colors": group_colors,
        "available_groups": available_groups,
        "x_range": {"min": x_min_date.isoformat(), "max": x_max_date.isoformat()},
        "today": {
            "visible": today_visible,
            "date": today_date_obj.isoformat(),
            "label": today_label,
            "color": today_color,
        },
    }


def export_excel_payload(payload: dict[str, Any]) -> tuple[bytes, str, str]:
    """Generate donnees.xlsx bytes matching the Streamlit multi-sheet workbook."""
    df_tasks_ed, df_ms_ed, df_inputs, df_leaves, df_holidays = _records_to_editor_frames(payload)
    df_all = _build_df_all_from_editors(df_tasks_ed, df_ms_ed)
    xlsx_bytes = build_excel_bytes(
        df_all,
        df_inputs,
        group_colors_map=payload.get("group_colors") or {},
        df_leave_zones=df_leaves,
        df_holidays=df_holidays,
    )
    return xlsx_bytes, "donnees.xlsx", XLSX_MEDIA_TYPE


def export_csv_payload(payload: dict[str, Any]) -> tuple[bytes, str, str]:
    """Generate planning.csv bytes (UTF-8-SIG for Excel compatibility)."""
    df_tasks_ed, df_ms_ed, _, _, _ = _records_to_editor_frames(payload)
    df_all = _build_df_all_from_editors(df_tasks_ed, df_ms_ed)
    csv_bytes = df_all.to_csv(index=False).encode("utf-8-sig")
    return csv_bytes, "planning.csv", "text/csv; charset=utf-8"


def export_image_payload(payload: dict[str, Any]) -> tuple[bytes, str, str]:
    """Render the HD Matplotlib Gantt chart and return (bytes, filename, media_type)."""
    fmt = str(payload.get("format") or "png").strip().lower()
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise ApiError(400, f"Format d'export non supporté : {fmt}. Formats autorisés : png, svg, pdf.")

    try:
        dpi = int(payload.get("dpi") or 200)
    except (TypeError, ValueError):
        dpi = 200
    if dpi not in ALLOWED_DPI:
        dpi = 200

    computed = compute_planning(payload)
    if not computed["valid"]:
        raise ApiError(400, " ; ".join(computed["errors"]))

    opts = payload.get("options") or {}
    title = str(opts.get("title") or "Planning")
    tasks = computed["tasks"]
    milestones = computed["milestones"]
    inputs = computed["inputs"]
    leave_zones = computed["leave_zones"]
    holidays = computed["holidays"]
    group_colors = computed["group_colors"]
    today_info = computed["today"]

    x_min_d = to_date(computed["x_range"]["min"]) or date.today()
    x_max_d = to_date(computed["x_range"]["max"]) or (x_min_d + timedelta(days=1))
    x_min_num = mdates.date2num(x_min_d)
    x_max_num = mdates.date2num(x_max_d)

    # Compute figure geometry (optional compact milestone decoding table underneath)
    sorted_ms = sorted(
        [m for m in milestones if to_date(m.get("start")) is not None],
        key=lambda m: (to_date(m["start"]), str(m.get("id", ""))),
    )
    n_ms_table = len(sorted_ms)
    n_leg_cols = 3 if n_ms_table > 8 else 2
    n_leg_rows = math.ceil(n_ms_table / n_leg_cols) if n_ms_table > 0 else 0
    gantt_h = max(6.2, 2.8 + len(tasks) * 0.55)
    leg_h = (0.55 + n_leg_rows * 0.34) if n_ms_table > 0 else 0.0
    fig_h = gantt_h + leg_h

    if n_ms_table > 0:
        fig, (ax, ax_leg) = plt.subplots(
            2,
            1,
            figsize=(16, fig_h),
            gridspec_kw={"height_ratios": [gantt_h, leg_h], "hspace": 0.28},
        )
    else:
        fig, ax = plt.subplots(figsize=(16, fig_h))
        ax_leg = None

    try:
        y_positions = range(1, len(tasks) + 1)
        ax.set_yticks(list(y_positions))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False, labelleft=False)

        # Leave zones
        if leave_zones:
            blended_zone = transforms.blended_transform_factory(ax.transData, ax.transAxes)
            for z in leave_zones:
                zs, ze = to_date(z["start"]), to_date(z["end"])
                if not zs or not ze:
                    continue
                zn0 = mdates.date2num(zs)
                zn1 = mdates.date2num(ze + timedelta(days=1))
                ax.axvspan(zn0, zn1, facecolor="#B0B0B0", edgecolor="#707070", alpha=0.25, hatch="//", zorder=1.4)
                if z.get("label"):
                    ax.text(
                        (zn0 + zn1) / 2.0,
                        0.9,
                        z["label"],
                        ha="center",
                        va="center",
                        fontsize=11,
                        transform=blended_zone,
                        zorder=1.6,
                    )

        # Holidays shading
        if holidays:
            for h in holidays:
                hd = to_date(h["date"])
                if hd:
                    hn = mdates.date2num(hd)
                    ax.axvspan(hn, hn + 1, color="0.9", zorder=1)

        # Tasks
        task_positions: dict[str, tuple[float, float, int]] = {}
        bar_height = 0.4
        row_bg_height = 0.6
        for i, t in enumerate(tasks, start=1):
            sd, ed = to_date(t["start"]), to_date(t["end"])
            if not sd or not ed:
                continue
            s_n, e_n = mdates.date2num(sd), mdates.date2num(ed)
            dur_n = max(0.0, e_n - s_n)
            task_positions[t["id"]] = (s_n, e_n, i)
            color = t.get("color") or group_colors.get(t.get("group", ""), "#808080")
            edge_c = _darken_hex(color, 0.62) if _relative_luminance(color) > 0.7 else color
            prog = max(0.0, min(float(t.get("progress", 0)) / 100.0, 1.0))

            ax.barh(i, dur_n, left=s_n, height=bar_height, align="center", color=color, edgecolor=edge_c, linewidth=0.6, alpha=0.35, zorder=2)
            if prog > 0:
                ax.barh(i, dur_n * prog, left=s_n, height=bar_height, align="center", color=color, edgecolor=edge_c, linewidth=0.6, zorder=3)
            ax.text(s_n + dur_n / 2.0, i + row_bg_height / 2.0 + 0.12, t["title"], ha="center", va="center", fontsize=10, zorder=6)
            if dur_n > 0:
                ax.text(s_n + dur_n / 2.0, i, f"{t.get('duration_workdays', 0)} j", ha="center", va="center", fontsize=8, zorder=5)
            ax.text(s_n - 0.2, i, sd.strftime("%d/%m"), ha="right", va="center", fontsize=9, zorder=5)
            ax.text(e_n + 0.2, i, ed.strftime("%d/%m"), ha="left", va="center", fontsize=9, zorder=5)

        # Milestones (lollipop stems + group color + contrasted border + anti-collision lanes)
        blended = transforms.blended_transform_factory(ax.transData, ax.transAxes)
        ms_positions: dict[str, tuple[float, float]] = {}
        ms_markersize = 12 if n_ms_table > 6 else 14
        use_id_labels = n_ms_table > 6
        lane_step = 0.075 if use_id_labels else 0.06
        max_lanes = 4 if use_id_labels else 2
        span_days = max(1.0, x_max_num - x_min_num)
        min_gap_days = max(2.0, span_days * (0.055 if use_id_labels else 0.035))
        lane_last_x: list[float] = []

        for m in sorted_ms:
            md = to_date(m["start"])
            if not md:
                continue
            x_ms = mdates.date2num(md)
            chosen_lane = None
            for lane_i, last_x in enumerate(lane_last_x):
                if x_ms - last_x >= min_gap_days:
                    chosen_lane = lane_i
                    lane_last_x[lane_i] = x_ms
                    break
            if chosen_lane is None:
                if len(lane_last_x) < max_lanes:
                    chosen_lane = len(lane_last_x)
                    lane_last_x.append(x_ms)
                else:
                    # Pick the lane with the earliest last marker
                    chosen_lane = min(range(len(lane_last_x)), key=lambda idx: lane_last_x[idx])
                    lane_last_x[chosen_lane] = x_ms

            y_af = 0.045 + chosen_lane * lane_step
            ms_positions[m["id"]] = (x_ms, y_af)

            c = m.get("color") or "#1f77b4"
            edge_c = _darken_hex(c, 0.52) if _relative_luminance(c) > 0.7 else _darken_hex(c, 0.85)
            stem_c = _darken_hex(c, 0.58) if _relative_luminance(c) > 0.7 else c
            mk = _safe_marker(m.get("marker", "v"))

            # Vertical lollipop stem anchoring marker to X axis
            ax.plot(
                [x_ms, x_ms],
                [0.0, y_af],
                linestyle=":",
                linewidth=0.95,
                color=stem_c,
                alpha=0.55,
                transform=blended,
                zorder=5,
            )
            ax.plot(
                [x_ms],
                [y_af],
                marker=mk,
                markersize=ms_markersize,
                markerfacecolor=c,
                markeredgecolor=edge_c,
                markeredgewidth=1.0,
                transform=blended,
                zorder=7,
            )

            lbl_txt = (str(m.get("id") or "").strip() or md.strftime("%d/%m")) if use_id_labels else md.strftime("%d/%m")
            clearance_pts = (ms_markersize / 2.0) + (5.0 if use_id_labels else 7.4)
            ax.annotate(
                lbl_txt,
                xy=(x_ms, y_af),
                xycoords=blended,
                xytext=(0, clearance_pts),
                textcoords="offset points",
                rotation=0 if use_id_labels else 90,
                va="bottom",
                ha="center",
                fontsize=8 if use_id_labels else 9,
                fontweight="semibold" if use_id_labels else "normal",
                color="#1f2937",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
                zorder=9,
                clip_on=True,
            )

        # Dependencies
        node_ep: dict[str, tuple[tuple[float, float], tuple[float, float], Any]] = {}
        for nid, (sn, en, yi) in task_positions.items():
            node_ep[nid] = ((sn, float(yi)), (en, float(yi)), ax.transData)
        for nid, (xm, ya) in ms_positions.items():
            node_ep[nid] = ((xm, ya), (xm, ya), blended)
        for dep in computed["dependencies"]:
            prev = node_ep.get(dep["from_id"])
            cur = node_ep.get(dep["to_id"])
            if prev and cur:
                ax.annotate(
                    "",
                    xy=cur[0],
                    xycoords=cur[2],
                    xytext=prev[1],
                    textcoords=prev[2],
                    annotation_clip=True,
                    arrowprops=dict(arrowstyle="-|>", color="#333333", alpha=0.75, lw=1.0, connectionstyle="arc3,rad=0.2"),
                    zorder=3,
                )

        # Inputs band strictly above tasks
        y_tasks_top = len(tasks) + max(row_bg_height / 2.0, bar_height / 2.0) + 0.45
        input_top_max = None
        for inp in inputs:
            ind = to_date(inp["date"])
            if not ind:
                continue
            xd = mdates.date2num(ind)
            y1 = y_tasks_top + 0.25
            y0 = y1 + 0.8
            input_top_max = y0 if input_top_max is None else max(input_top_max, y0)
            ax.annotate("", xy=(xd, y1), xytext=(xd, y0), xycoords="data", textcoords="data", arrowprops=dict(arrowstyle="-|>", lw=1.5), zorder=6)
            ax.text(
                xd,
                y0 + 0.12,
                inp.get("label", ""),
                rotation=90,
                va="bottom",
                ha="center",
                fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
                zorder=8,
                clip_on=False,
            )

        # Today line (strictly guarded)
        if today_info.get("visible"):
            td = to_date(today_info["date"])
            if td:
                tn = mdates.date2num(td)
                if x_min_num <= tn <= x_max_num:
                    tc = today_info.get("color") or "#dc2626"
                    ax.axvline(tn, color=tc, linestyle="--", alpha=0.65, linewidth=1.5, zorder=2)
                    if (today_info.get("label") or "").strip():
                        blended_today = transforms.blended_transform_factory(ax.transData, ax.transAxes)
                        ax.text(tn, 1.005, today_info["label"].strip(), color=tc, fontsize=8, ha="center", va="bottom", transform=blended_today, clip_on=True, zorder=8)

        # Limits & axes
        max_lbl_len = max((len(str(inp.get("label", ""))) for inp in inputs), default=0)
        label_headroom = min(4.5, max(1.8, max_lbl_len * 0.22)) if max_lbl_len > 0 else 0.4
        y_max = max(2.0, len(tasks) + 1.8)
        if input_top_max is not None:
            y_max = max(y_max, input_top_max + 0.15 + label_headroom)
        ax.set_xlim(x_min_num, x_max_num)
        ax.set_ylim(-0.5, y_max)
        ax.xaxis_date()
        step = max(1, int(math.ceil(max(1.0, x_max_num - x_min_num) / 10.0)))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=step))
        ax.xaxis.set_major_formatter(_safe_date_formatter("%d %b %Y"))
        sec_ax = ax.secondary_xaxis("top")
        sec_ax.set_xlim(x_min_num, x_max_num)
        sec_ax.xaxis.set_major_locator(mdates.MonthLocator())
        sec_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.annotate(
            "",
            xy=(x_max_num, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(x_min_num, 0.0),
            textcoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", color="#FF0000", lw=8.0, shrinkA=0, shrinkB=0, mutation_scale=30),
            zorder=6,
        )
        ax.set_title(title, fontsize=28, color="#000000", pad=28)

        # Group legend on the right (milestones are decoded in ax_leg underneath)
        legend_groups = [Line2D([0], [0], color=c, linewidth=6, label=g) for g, c in group_colors.items()]
        if legend_groups:
            ax.legend(handles=legend_groups, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, title="Groupes", title_fontsize=9)

        # Compact multi-column milestone decoding table beneath the Gantt
        if ax_leg is not None and n_ms_table > 0:
            ax_leg.set_axis_off()
            ax_leg.set_xlim(0.0, 1.0)
            ax_leg.set_ylim(0.0, 1.0)
            ax_leg.text(
                0.0,
                0.96,
                f"Jalons ({n_ms_table})",
                fontsize=10,
                fontweight="bold",
                color="#111827",
                va="top",
                ha="left",
                transform=ax_leg.transAxes,
            )
            col_w = 1.0 / n_leg_cols
            top_y = 0.76
            row_step = top_y / max(1, n_leg_rows)
            for idx, m in enumerate(sorted_ms):
                col_i = idx % n_leg_cols
                row_i = idx // n_leg_cols
                x0 = col_i * col_w
                y0 = top_y - row_i * row_step - row_step * 0.45
                md = to_date(m["start"])
                date_str = md.strftime("%d/%m/%y") if md else ""
                mid = str(m.get("id") or "").strip()
                mtitle = str(m.get("title") or "").strip()
                if len(mtitle) > 42:
                    mtitle = mtitle[:41].rstrip() + "…"
                mgroup = str(m.get("group") or "").strip()
                grp_suffix = f" ({mgroup})" if mgroup else ""
                entry = f"{mid} — {date_str} — {mtitle}{grp_suffix}"

                c = m.get("color") or "#1f77b4"
                edge_c = _darken_hex(c, 0.52) if _relative_luminance(c) > 0.7 else _darken_hex(c, 0.85)
                mk = _safe_marker(m.get("marker", "v"))
                ax_leg.plot(
                    [x0 + 0.012],
                    [y0],
                    marker=mk,
                    markersize=7.5,
                    markerfacecolor=c,
                    markeredgecolor=edge_c,
                    markeredgewidth=0.9,
                    linestyle="None",
                    transform=ax_leg.transAxes,
                    clip_on=False,
                )
                ax_leg.text(
                    x0 + 0.026,
                    y0,
                    entry,
                    fontsize=7.8,
                    color="#1f2937",
                    va="center",
                    ha="left",
                    transform=ax_leg.transAxes,
                    clip_on=True,
                )

        png_b, svg_b, pdf_b = export_figure_bytes(fig, png_dpi=dpi, close_fig=False)
    finally:
        plt.close(fig)

    out_bytes = {"png": png_b, "svg": svg_b, "pdf": pdf_b}[fmt]
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return out_bytes, f"planning_{ts}.{fmt}", IMAGE_MEDIA_TYPES[fmt]
