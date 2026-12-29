"""Pure planning logic: filtering, KPI computation, and stable milestone coloring."""

from __future__ import annotations

import zlib

import pandas as pd

from core.dates import business_days_between


def _stable_color_index(identifier, fallback_label, palette_len: int) -> int:
    """Return a deterministic palette index independent of sort order."""
    if palette_len <= 0:
        return 0
    key = "" if (identifier is None or pd.isna(identifier)) else str(identifier).strip()
    if not key:
        key = "" if (fallback_label is None or pd.isna(fallback_label)) else str(fallback_label).strip()
    return zlib.crc32(key.encode("utf-8")) % palette_len


def _is_linked_to_kept_tasks(row, kept_task_ids: set[str], task_dep_ids: set[str]) -> bool:
    """Return True if a milestone is referenced by or depends on any kept task."""
    mid = str(getattr(row, "id", "")).strip()
    if mid and mid in task_dep_ids:
        return True
    raw_deps = getattr(row, "depends_on", "")
    if pd.notna(raw_deps):
        for tok in str(raw_deps).split(","):
            if tok.strip() in kept_task_ids:
                return True
    return False


def _apply_planning_filters(
    tasks_df: pd.DataFrame,
    ms_df: pd.DataFrame,
    selected_groups: list[str],
    search_query: str,
    norm_fn,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter tasks and milestones while keeping milestones linked to kept tasks."""
    if not selected_groups and not search_query:
        return tasks_df, ms_df

    q_norm = norm_fn(search_query)
    filtered_tasks = tasks_df
    if not tasks_df.empty:
        t_mask = pd.Series(True, index=tasks_df.index)
        if selected_groups:
            t_mask &= tasks_df["group"].isin(selected_groups)
        if q_norm:
            t_mask &= (
                tasks_df["id"].astype(str).map(norm_fn).str.contains(q_norm, regex=False)
                | tasks_df["title"].astype(str).map(norm_fn).str.contains(q_norm, regex=False)
            )
        filtered_tasks = tasks_df[t_mask].copy()

    filtered_ms = ms_df
    if not ms_df.empty:
        kept_task_ids = (
            set(filtered_tasks["id"].astype(str).str.strip().tolist())
            if not filtered_tasks.empty
            else set()
        )
        task_dep_ids: set[str] = set()
        if not filtered_tasks.empty and "depends_on" in filtered_tasks.columns:
            for raw in filtered_tasks["depends_on"].dropna().astype(str):
                for tok in raw.split(","):
                    if tok.strip():
                        task_dep_ids.add(tok.strip())

        m_mask = pd.Series(True, index=ms_df.index)
        if selected_groups:
            in_group = (
                ms_df["group"].isin(selected_groups)
                if "group" in ms_df.columns
                else pd.Series(False, index=ms_df.index)
            )
            linked = pd.Series(
                [_is_linked_to_kept_tasks(r, kept_task_ids, task_dep_ids) for r in ms_df.itertuples(index=False)],
                index=ms_df.index,
            )
            m_mask &= in_group | linked
        if q_norm:
            q_hit = (
                ms_df["id"].astype(str).map(norm_fn).str.contains(q_norm, regex=False)
                | ms_df["title"].astype(str).map(norm_fn).str.contains(q_norm, regex=False)
            )
            linked_only = pd.Series(
                [_is_linked_to_kept_tasks(r, kept_task_ids, task_dep_ids) for r in ms_df.itertuples(index=False)],
                index=ms_df.index,
            )
            m_mask &= q_hit | linked_only
        filtered_ms = ms_df[m_mask].copy()

    return filtered_tasks, filtered_ms


def _compute_kpi_metrics(
    df_tasks: pd.DataFrame,
    df_ms: pd.DataFrame,
    leave_zones: list[dict],
    inclusive_duration: bool,
    busdaycal=None,
) -> dict:
    """Compute compact KPI summary metrics for the displayed planning."""
    n_tasks = len(df_tasks)
    n_ms = len(df_ms)
    n_leaves = len(leave_zones)

    date_starts = []
    date_ends = []
    if not df_tasks.empty:
        date_starts.extend(d for d in df_tasks["start"].tolist() if d is not None and not pd.isna(d))
        date_ends.extend(d for d in df_tasks["end"].tolist() if d is not None and not pd.isna(d))
    if not df_ms.empty:
        date_starts.extend(d for d in df_ms["start"].tolist() if d is not None and not pd.isna(d))
        date_ends.extend(d for d in df_ms["end"].tolist() if d is not None and not pd.isna(d))

    if date_starts and date_ends:
        p_min = min(date_starts)
        p_max = max(date_ends)
        total_workdays = business_days_between(
            p_min, p_max, inclusive=inclusive_duration, busdaycal=busdaycal
        )
        if p_min.year == p_max.year:
            period_label = f"Période ({p_min.year})"
            period_str = f"{p_min.strftime('%d/%m')} → {p_max.strftime('%d/%m')}"
        else:
            period_label = "Période"
            period_str = f"{p_min.strftime('%d/%m/%y')} → {p_max.strftime('%d/%m/%y')}"
    else:
        total_workdays = 0
        period_label = "Période"
        period_str = "—"

    weighted_progress = 0.0
    if not df_tasks.empty and "progress" in df_tasks.columns:
        prog = pd.to_numeric(df_tasks["progress"], errors="coerce").fillna(0.0).clip(0.0, 100.0)
        weights = (
            pd.to_numeric(df_tasks["duration_workdays"], errors="coerce").fillna(0.0).clip(lower=0.0)
            if "duration_workdays" in df_tasks.columns
            else pd.Series(1.0, index=df_tasks.index)
        )
        w_sum = float(weights.sum())
        weighted_progress = float((prog * weights).sum() / w_sum) if w_sum > 0 else float(prog.mean())

    return {
        "n_tasks": n_tasks,
        "n_ms": n_ms,
        "n_leaves": n_leaves,
        "period_label": period_label,
        "period_str": period_str,
        "total_workdays": total_workdays,
        "weighted_progress": weighted_progress,
    }
