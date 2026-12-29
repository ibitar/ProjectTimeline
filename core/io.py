"""Pure CSV/Excel import, demo dataset, and Excel export helpers."""

from __future__ import annotations

import io

import matplotlib.colors as mcolors
import pandas as pd

from core.validation import (
    _normalize_column_name,
    _normalize_group_colors_dataframe,
    _normalize_holidays_dataframe,
    _normalize_inputs_dataframe,
    _normalize_leave_zones_dataframe,
    _normalize_planning_dataframe,
)


def demo_dataframe() -> pd.DataFrame:
    return pd.DataFrame([
        ["T1", "Cadrage du projet", "2025-09-01", "2025-09-05", "Pilotage", 0, 20, ""],
        ["T2", "Spécifications fonctionnelles", "2025-09-08", "2025-09-19", "Conception", 0, 0, "T1"],
        ["T3", "Architecture technique", "2025-09-15", "2025-09-26", "Conception", 0, 0, "T1"],
        ["M1", "Milestone: Specs validées", "2025-09-22", "2025-09-22", "Jalons", 1, 0, "T2,T3"],
        ["T4", "Développement sprint 1", "2025-09-23", "2025-10-10", "Dév", 0, 0, "M1"],
        ["T5", "Développement sprint 2", "2025-10-13", "2025-10-31", "Dév", 0, 0, "T4"],
        ["T6", "Tests & Recette", "2025-11-03", "2025-11-14", "Qualité", 0, 0, "T5"],
        ["M2", "Milestone: Go/No-Go", "2025-11-17", "2025-11-17", "Jalons", 1, 0, "T6"],
    ], columns=["id", "title", "start", "end", "group", "milestone", "progress", "depends_on"])


def _detect_sep(text_sample: str) -> str:
    """Detect CSV delimiter from the first non-empty line among ';', ',', and tab."""
    first_line = next((ln for ln in text_sample.splitlines() if ln.strip()), "")
    counts = {sep: first_line.count(sep) for sep in (";", ",", "\t")}
    best_sep, best_count = max(counts.items(), key=lambda kv: kv[1])
    return best_sep if best_count > 0 else ","


def _read_table(file) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file with encoding and delimiter auto-detection."""
    name = getattr(file, "name", "").lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)

    raw_bytes = None
    if hasattr(file, "getvalue"):
        try:
            raw_bytes = file.getvalue()
        except Exception:
            raw_bytes = None

    def _reset():
        if hasattr(file, "seek"):
            try:
                file.seek(0)
            except Exception:
                pass

    last_err = None
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            if raw_bytes is not None:
                sample = raw_bytes[:4096].decode(enc)
                sep = _detect_sep(sample)
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, sep=sep)
            _reset()
            return pd.read_csv(file, encoding=enc, sep=",")
        except UnicodeDecodeError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue
    raise last_err if last_err is not None else ValueError("Impossible de lire le fichier CSV.")


def _detect_excel_percent_progress(file, sheet_name: str) -> bool:
    """Return True if the 'progress' column in an XLSX sheet uses a percentage format."""
    if not hasattr(file, "seek"):
        return False
    try:
        import openpyxl

        file.seek(0)
        wb = openpyxl.load_workbook(file, data_only=True, read_only=True)
        try:
            if sheet_name not in wb.sheetnames:
                return False
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=False)
            header_row = next(rows_iter, None)
            if not header_row:
                return False
            progress_idx = None
            for idx, cell in enumerate(header_row):
                if _normalize_column_name(cell.value) == "progress":
                    progress_idx = idx
                    break
            if progress_idx is None:
                return False
            for row in rows_iter:
                if progress_idx < len(row):
                    c = row[progress_idx]
                    if c.value is not None and isinstance(c.number_format, str) and "%" in c.number_format:
                        return True
            return False
        finally:
            wb.close()
            try:
                file.seek(0)
            except Exception:
                pass
    except Exception:
        try:
            file.seek(0)
        except Exception:
            pass
        return False


def parse_combined_file(file) -> tuple[pd.DataFrame, dict]:
    name = getattr(file, "name", "").lower()
    extras: dict[str, pd.DataFrame] = {}

    if name.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(file, sheet_name=None)
        planning_df = None
        for sheet_name, sheet_df in sheets.items():
            try:
                planning_df = _normalize_planning_dataframe(sheet_df)
                extras["planning_sheet"] = sheet_name
                break
            except ValueError:
                continue
        if planning_df is None:
            raise ValueError(
                "Impossible de trouver une feuille avec les colonnes id,title,start,end dans le fichier combiné."
            )

        if name.endswith(".xlsx") and _detect_excel_percent_progress(file, extras["planning_sheet"]):
            planning_df["progress"] = (
                pd.to_numeric(planning_df["progress"], errors="coerce").fillna(0.0) * 100.0
            ).round(1)
            extras["progress_is_percent_format"] = True

        sheet_lookup = {_normalize_column_name(s_name): (s_name, df) for s_name, df in sheets.items()}
        planning_groups = []
        if "group" in planning_df:
            planning_groups = [
                g for g in planning_df["group"].astype(str).fillna("").unique().tolist() if g
            ]
        for _, aliases, normalizer, store_key in [
            ("inputs", ("inputs", "annotations"), _normalize_inputs_dataframe, "inputs"),
            ("leave_zones", ("leave_zones", "conges", "congés", "vacances"), _normalize_leave_zones_dataframe, "leave_zones"),
            ("holidays", ("jours_feries", "joursferies", "holidays"), _normalize_holidays_dataframe, "holidays"),
            (
                "group_colors",
                ("group_colors", "groupes_couleurs", "couleurs_groupes"),
                lambda df, groups=planning_groups: _normalize_group_colors_dataframe(df, groups),
                "group_colors",
            ),
        ]:
            for alias in aliases:
                alias_key = _normalize_column_name(alias)
                if alias_key in sheet_lookup:
                    raw_df = sheet_lookup[alias_key][1]
                    try:
                        extras[store_key] = normalizer(raw_df)
                    except ValueError:
                        pass
                    break

        return planning_df, extras

    df = _read_table(file)
    planning_df = _normalize_planning_dataframe(df)
    return planning_df, extras


def parse_activities_file(file) -> pd.DataFrame:
    df = _read_table(file)
    df = df.rename(columns={c: _normalize_column_name(c) for c in df.columns})
    needed = {"id", "title", "start", "end"}
    if not needed.issubset(set(df.columns)):
        raise ValueError(
            "Le fichier activities doit contenir: id,title,start,end[,group,progress,depends_on]"
        )
    if "progress" not in df:
        df["progress"] = 0
    df["id"] = df["id"].fillna("").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str)
    df["progress"] = pd.to_numeric(df["progress"], errors="coerce").fillna(0)
    return df


def parse_milestones_file(file) -> pd.DataFrame:
    df = _read_table(file)
    df = df.rename(columns={c: _normalize_column_name(c) for c in df.columns})
    if {"id", "title", "date"}.issubset(df.columns):
        df["start"] = df["date"]
        df["end"] = df["date"]
    elif {"id", "title", "start", "end"}.issubset(df.columns):
        pass
    else:
        raise ValueError(
            "Le fichier milestones doit contenir: id,title,date OU id,title,start,end (start=end)."
        )
    df["id"] = df["id"].fillna("").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str)
    if "marker" not in df:
        df["marker"] = "v"
    df["marker"] = df["marker"].replace("", "v").fillna("v").astype(str)
    if "group" not in df:
        df["group"] = ""
    df["group"] = df["group"].fillna("").astype(str)
    if "depends_on" not in df:
        df["depends_on"] = ""
    df["depends_on"] = df["depends_on"].fillna("").astype(str)
    df["milestone"] = 1
    return df


def parse_inputs_file(file) -> pd.DataFrame:
    df = _read_table(file)
    return _normalize_inputs_dataframe(df)


def parse_holidays_file(file) -> pd.DataFrame:
    df = _read_table(file)
    return _normalize_holidays_dataframe(df)


def build_excel_bytes(
    df_planning: pd.DataFrame,
    df_inputs: pd.DataFrame,
    group_colors_map: dict[str, str] | None = None,
    df_leave_zones: pd.DataFrame | None = None,
    df_holidays: pd.DataFrame | None = None,
) -> bytes:
    """Serialize planning data and optional sheets into an in-memory XLSX workbook."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_planning.to_excel(writer, sheet_name="planning", index=False)
        df_inputs.to_excel(writer, sheet_name="inputs", index=False)

        export_group_series = (
            df_planning["group"] if "group" in df_planning else pd.Series(dtype=str)
        )
        export_groups = (
            pd.Series(export_group_series).fillna("").astype(str).str.strip()
        )
        export_groups = export_groups[export_groups != ""].unique().tolist()
        state_group_colors = group_colors_map or {}
        group_color_rows = []
        for group_name in export_groups:
            raw_color = state_group_colors.get(group_name, "")
            color_value = ""
            if raw_color:
                try:
                    color_value = mcolors.to_hex(mcolors.to_rgba(raw_color))
                except ValueError:
                    color_value = raw_color
            group_color_rows.append({"group": group_name, "color": color_value})
        group_colors_export = (
            pd.DataFrame(group_color_rows)
            if group_color_rows
            else pd.DataFrame(columns=["group", "color"])
        )
        group_colors_export.to_excel(writer, sheet_name="group_colors", index=False)

        leave_zones_export = _normalize_leave_zones_dataframe(
            df_leave_zones
            if df_leave_zones is not None
            else pd.DataFrame(columns=["start", "end", "label"])
        )
        leave_zones_export.to_excel(writer, sheet_name="leave_zones", index=False)

        holidays_export = _normalize_holidays_dataframe(
            df_holidays if df_holidays is not None else pd.DataFrame(columns=["date"])
        )
        holidays_export.to_excel(writer, sheet_name="jours_feries", index=False)
    buffer.seek(0)
    return buffer.getvalue()
