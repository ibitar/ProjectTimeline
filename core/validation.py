"""Pure schema normalization, validation, and editor DataFrame helpers."""

from __future__ import annotations

import hashlib
import unicodedata
from datetime import date

import matplotlib.colors as mcolors
import pandas as pd


def _normalize_column_name(name: str) -> str:
    """Return a lowercase, accent-free version of a column/sheet name."""
    if not isinstance(name, str):
        name = "" if name is None else str(name)
    normalized = unicodedata.normalize("NFD", name)
    stripped = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    return stripped.lower().strip()


def _norm(s: str) -> str:
    """Return a lowercase, accent-free version of a string (for search/filtering)."""
    return "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn").lower()


def _find_column(cols: dict, *candidates: str) -> str | None:
    for candidate in candidates:
        key = _normalize_column_name(candidate)
        if key in cols:
            return cols[key]
    return None


def _safe_int_series(values, default: int = 0) -> pd.Series:
    """Safely convert a Series/iterable to integer values, filling invalid entries."""
    return pd.to_numeric(values, errors="coerce").fillna(default).astype(int)


def _file_signature(uploaded_file) -> str:
    """Build a content-based signature (name + sha256) for an uploaded file."""
    if uploaded_file is None:
        return ""
    name = getattr(uploaded_file, "name", "")
    try:
        raw = uploaded_file.getvalue()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        return f"{name}:{digest}"
    except Exception:
        return name


def _normalize_planning_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cols = {_normalize_column_name(c): c for c in df.columns}
    required = {"id", "title", "start", "end"}
    missing = [r for r in required if r not in cols]
    if missing:
        raise ValueError(
            "Fichier combiné attendu avec colonnes au minimum: id,title,start,end[,group,milestone,progress,depends_on]"
        )

    rename_map = {}
    for key in ["id", "title", "start", "end", "group", "milestone", "progress", "depends_on", "marker"]:
        src = cols.get(key)
        if src:
            rename_map[src] = key

    df_norm = df.rename(columns=rename_map).copy()
    if "group" not in df_norm:
        df_norm["group"] = ""
    if "milestone" not in df_norm:
        df_norm["milestone"] = 0
    if "progress" not in df_norm:
        df_norm["progress"] = 0
    if "depends_on" not in df_norm:
        df_norm["depends_on"] = ""
    if "marker" not in df_norm:
        df_norm["marker"] = ""

    df_norm["id"] = df_norm["id"].fillna("").astype(str).str.strip()
    df_norm["title"] = df_norm["title"].fillna("").astype(str)
    df_norm["group"] = df_norm["group"].fillna("").astype(str)
    df_norm["depends_on"] = df_norm["depends_on"].fillna("").astype(str)
    df_norm["marker"] = df_norm["marker"].fillna("").astype(str)
    df_norm["milestone"] = _safe_int_series(df_norm["milestone"], default=0)
    df_norm["progress"] = pd.to_numeric(df_norm["progress"], errors="coerce").fillna(0)

    return df_norm


def _normalize_inputs_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "label"])

    cols = {_normalize_column_name(c): c for c in df.columns}
    date_col = _find_column(cols, "date")
    label_col = _find_column(cols, "label", "libelle", "titre")
    if not date_col or not label_col:
        raise ValueError("Le fichier inputs doit contenir: date,label")

    df_norm = df.rename(columns={date_col: "date", label_col: "label"})
    return df_norm[["date", "label"]]


def _normalize_leave_zones_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["start", "end", "label"])

    cols = {_normalize_column_name(c): c for c in df.columns}
    start_col = _find_column(cols, "start", "debut", "début", "date_debut")
    end_col = _find_column(cols, "end", "fin", "date_fin")
    label_col = _find_column(cols, "label", "titre", "libelle", "libellé")
    if not start_col or not end_col:
        raise ValueError("Le fichier congés doit contenir: start,end[,label]")

    rename_map = {start_col: "start", end_col: "end"}
    if label_col:
        rename_map[label_col] = "label"
    df_norm = df.rename(columns=rename_map)

    for col in ("start", "end"):
        df_norm[col] = pd.to_datetime(df_norm[col], errors="coerce")

    df_norm = df_norm.dropna(subset=["start", "end"])
    if df_norm.empty:
        return pd.DataFrame(columns=["start", "end", "label"])

    df_norm["start"] = df_norm["start"].dt.date
    df_norm["end"] = df_norm["end"].dt.date

    if "label" not in df_norm:
        df_norm["label"] = "Congés"
    else:
        df_norm["label"] = df_norm["label"].apply(
            lambda v: "Congés" if (pd.isna(v) or not str(v).strip()) else str(v)
        )

    return df_norm[["start", "end", "label"]]


def _normalize_holidays_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date"])

    cols = {_normalize_column_name(c): c for c in df.columns}
    date_col = _find_column(cols, "date")
    if not date_col:
        raise ValueError("Le fichier jours_feries doit contenir: date")

    df_norm = df.rename(columns={date_col: "date"})
    return df_norm[["date"]]


def _normalize_group_colors_dataframe(
    df: pd.DataFrame, known_groups: list[str] | None = None
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["group", "color"])

    cols = {_normalize_column_name(c): c for c in df.columns}
    group_col = _find_column(cols, "group", "groupe")
    color_col = _find_column(cols, "color", "colour", "couleur", "hex", "code")
    if not group_col or not color_col:
        raise ValueError("Le fichier group_colors doit contenir: group,color")

    df_norm = df.rename(columns={group_col: "group", color_col: "color"})
    df_norm = df_norm.dropna(subset=["group", "color"])
    if df_norm.empty:
        return pd.DataFrame(columns=["group", "color"])

    df_norm["group"] = df_norm["group"].astype(str).str.strip()
    df_norm["color"] = df_norm["color"].astype(str).str.strip()
    df_norm = df_norm[df_norm["group"] != ""]

    known = {g for g in (known_groups or []) if isinstance(g, str) and g}

    def _clean_color(value: str) -> str | None:
        if value is None:
            return None
        value = str(value).strip()
        if not value:
            return None
        candidates = [value]
        if not value.startswith("#"):
            candidates.append(f"#{value}")
        for cand in candidates:
            try:
                return mcolors.to_hex(mcolors.to_rgba(cand))
            except ValueError:
                continue
        return None

    cleaned: list[dict[str, str]] = []
    for _, row in df_norm.iterrows():
        group = row.get("group", "")
        color = row.get("color", "")
        if not group:
            continue
        if known and group not in known:
            continue
        color_hex = _clean_color(color)
        if not color_hex:
            continue
        cleaned.append({"group": group, "color": color_hex})

    if not cleaned:
        return pd.DataFrame(columns=["group", "color"])

    df_clean = pd.DataFrame(cleaned)
    df_clean = df_clean.drop_duplicates(subset=["group"], keep="last").reset_index(drop=True)
    return df_clean[["group", "color"]]


def normalize_leave_zones_df(raw_value) -> pd.DataFrame:
    """Return a clean leave_zones DataFrame from arbitrary session state input."""
    today = pd.Timestamp(date.today())
    default_row = {"start": today, "end": today, "label": "Congés"}

    if raw_value is None:
        df = pd.DataFrame([default_row])
    elif isinstance(raw_value, pd.DataFrame):
        df = raw_value.copy()
    elif isinstance(raw_value, dict):
        df = pd.DataFrame([raw_value])
    elif isinstance(raw_value, (list, tuple)):
        try:
            df = pd.DataFrame(raw_value)
        except (TypeError, ValueError):
            df = pd.DataFrame()
    else:
        df = pd.DataFrame()

    if df.empty:
        df = pd.DataFrame([default_row])

    for col in ("start", "end"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce").fillna(today)
        else:
            df[col] = today

    if "label" in df:
        def _clean_label(value):
            if isinstance(value, str):
                return value.strip() or "Congés"
            if pd.isna(value):
                return "Congés"
            return str(value)

        df["label"] = df["label"].apply(_clean_label)
    else:
        df["label"] = "Congés"

    return df[["start", "end", "label"]]


def default_editor_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return default (tasks, milestones, inputs) DataFrames for the inline editor."""
    tasks = pd.DataFrame([
        {
            "id": "T1",
            "title": "Cadrage",
            "start": date(2025, 9, 1),
            "end": date(2025, 9, 5),
            "group": "Pilotage",
            "progress": 0,
            "depends_on": "",
        },
        {
            "id": "T2",
            "title": "Spécifications",
            "start": date(2025, 9, 8),
            "end": date(2025, 9, 19),
            "group": "Conception",
            "progress": 0,
            "depends_on": "T1",
        },
    ], columns=["id", "title", "start", "end", "group", "progress", "depends_on"])

    milestones = pd.DataFrame([
        {
            "id": "M1",
            "title": "Specs validées",
            "date": date(2025, 9, 22),
            "group": "Jalons",
            "depends_on": "",
            "marker": "v",
        },
    ], columns=["id", "title", "date", "group", "depends_on", "marker"])

    inputs = pd.DataFrame([
        {"date": date(2025, 9, 10), "label": "Input A"},
    ], columns=["date", "label"])

    return tasks, milestones, inputs


def editor_dataframes_from_df(
    df_all: pd.DataFrame, df_inputs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split normalized planning/inputs DataFrames into editor tables."""
    ms_mask = (
        _safe_int_series(df_all["milestone"], default=0) == 1
        if "milestone" in df_all
        else pd.Series(False, index=df_all.index)
    )
    tasks = df_all[~ms_mask].copy()
    tasks["progress"] = pd.to_numeric(tasks.get("progress", 0), errors="coerce").fillna(0)
    for col in ("group", "depends_on"):
        if col not in tasks:
            tasks[col] = ""
    tasks = tasks[["id", "title", "start", "end", "group", "progress", "depends_on"]]
    tasks["id"] = tasks["id"].fillna("").astype(str).str.strip()
    tasks["title"] = tasks["title"].fillna("").astype(str)
    tasks["group"] = tasks["group"].fillna("").astype(str)
    tasks["depends_on"] = tasks["depends_on"].fillna("").astype(str)
    tasks["start"] = pd.to_datetime(tasks["start"], errors="coerce").dt.date
    tasks["end"] = pd.to_datetime(tasks["end"], errors="coerce").dt.date

    ms = df_all[ms_mask].copy()
    ms = ms.rename(columns={"start": "date"})
    if "marker" not in ms:
        ms["marker"] = "v"
    if "group" not in ms:
        ms["group"] = ""
    if "depends_on" not in ms:
        ms["depends_on"] = ""
    ms = ms[["id", "title", "date", "group", "depends_on", "marker"]]
    ms["id"] = ms["id"].fillna("").astype(str).str.strip()
    ms["title"] = ms["title"].fillna("").astype(str)
    ms["group"] = ms["group"].fillna("").astype(str)
    ms["depends_on"] = ms["depends_on"].fillna("").astype(str)
    ms["marker"] = ms["marker"].replace("", "v").fillna("v").astype(str)
    ms["date"] = pd.to_datetime(ms["date"], errors="coerce").dt.date

    inputs = df_inputs.copy()
    if "date" in inputs:
        inputs["date"] = pd.to_datetime(inputs["date"], errors="coerce").dt.date

    return tasks, ms, inputs


def _validate_editors(df_tasks: pd.DataFrame, df_ms: pd.DataFrame) -> list[str]:
    errors = []
    req_t = {"id", "title", "start", "end"}
    if not req_t.issubset(set(map(str.lower, df_tasks.columns))):
        errors.append("Activités: colonnes requises manquantes (id,title,start,end).")
    req_m = {"id", "title", "date"}
    if not req_m.issubset(set(map(str.lower, df_ms.columns))):
        errors.append("Jalons: colonnes requises manquantes (id,title,date).")
    if errors:
        return errors

    for col in ["start", "end"]:
        df_tasks[col] = pd.to_datetime(df_tasks[col], errors="coerce").dt.date
    df_ms["date"] = pd.to_datetime(df_ms["date"], errors="coerce").dt.date
    if "progress" in df_tasks:
        df_tasks["progress"] = pd.to_numeric(df_tasks["progress"], errors="coerce")

    if df_tasks[["start", "end"]].isna().any().any():
        errors.append("Activités: certaines dates start/end sont invalides.")
    if "progress" in df_tasks and df_tasks["progress"].isna().any():
        errors.append("Activités: certaines valeurs de progress sont invalides.")
    if "progress" in df_tasks and ((df_tasks["progress"] < 0) | (df_tasks["progress"] > 100)).any():
        errors.append("Activités: progress doit être entre 0 et 100.")
    valid_dates = df_tasks["start"].notna() & df_tasks["end"].notna()
    bad = df_tasks.loc[valid_dates & (df_tasks["start"] > df_tasks["end"])]
    if not bad.empty:
        errors.append(f"Activités: {len(bad)} ligne(s) avec start > end.")
    if df_ms["date"].isna().any():
        errors.append("Jalons: certaines dates sont invalides.")
    ids = [
        str(x).strip()
        for x in list(df_tasks.get("id", [])) + list(df_ms.get("id", []))
        if pd.notna(x) and str(x).strip()
    ]
    if len(ids) != len(set(ids)):
        errors.append("IDs dupliqués entre activités/jalons.")

    return errors


def _build_df_all_from_editors(df_tasks: pd.DataFrame, df_ms: pd.DataFrame) -> pd.DataFrame:
    df_tasks = df_tasks.copy()
    df_ms = df_ms.copy()
    df_tasks["milestone"] = 0
    df_tasks["id"] = df_tasks.get("id", "").fillna("").astype(str).str.strip() if "id" in df_tasks else ""
    df_tasks["title"] = df_tasks.get("title", "").fillna("").astype(str) if "title" in df_tasks else ""
    df_tasks["group"] = df_tasks.get("group", "")
    df_tasks["group"] = df_tasks["group"].fillna("").astype(str) if hasattr(df_tasks["group"], "fillna") else ""
    df_tasks["depends_on"] = df_tasks.get("depends_on", "")
    df_tasks["depends_on"] = df_tasks["depends_on"].fillna("").astype(str) if hasattr(df_tasks["depends_on"], "fillna") else ""
    df_tasks["marker"] = df_tasks.get("marker", "")
    df_tasks["marker"] = df_tasks["marker"].fillna("").astype(str) if hasattr(df_tasks["marker"], "fillna") else ""
    df_tasks["progress"] = pd.to_numeric(df_tasks.get("progress", 0), errors="coerce").fillna(0)
    df_ms = df_ms.rename(columns={"date": "start"})
    df_ms["end"] = df_ms["start"]
    df_ms["id"] = df_ms["id"].fillna("").astype(str).str.strip() if "id" in df_ms else ""
    df_ms["title"] = df_ms["title"].fillna("").astype(str) if "title" in df_ms else ""
    df_ms["group"] = df_ms["group"].fillna("").astype(str) if "group" in df_ms else ""
    df_ms["depends_on"] = df_ms["depends_on"].fillna("").astype(str) if "depends_on" in df_ms else ""
    df_ms["milestone"] = 1
    df_ms["marker"] = df_ms["marker"].replace("", "v").fillna("v").astype(str) if "marker" in df_ms else "v"
    df_ms["progress"] = 0
    df_ms = df_ms[["id", "title", "start", "end", "group", "milestone", "progress", "depends_on", "marker"]]
    df_tasks = df_tasks[["id", "title", "start", "end", "group", "milestone", "progress", "depends_on", "marker"]]
    return pd.concat([df_tasks, df_ms], ignore_index=True)
