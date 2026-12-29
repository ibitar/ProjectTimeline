"""Non-regression unit tests for ProjectTimeline pure modules (core/ and render/).

Compatible with both `python3 -m unittest -v` and `pytest -v`.
"""

from __future__ import annotations

import io
import os
import struct
import unittest
from datetime import date, datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd

from core.dates import (
    _ensure_busdaycalendar,
    _first_date_or_none,
    _last_date_or_none,
    _parse_date_or,
    _safe_date_formatter,
    _safe_format_duration,
    _safe_strftime,
    business_days_between,
    days_between,
    leave_zones_to_holidays,
    to_date,
    weeks_between,
)
from core.io import (
    _detect_sep,
    _read_table,
    build_excel_bytes,
    demo_dataframe,
    parse_activities_file,
    parse_combined_file,
    parse_holidays_file,
    parse_inputs_file,
    parse_milestones_file,
)
from core.planning import (
    _apply_planning_filters,
    _compute_kpi_metrics,
    _stable_color_index,
)
from core.validation import (
    _build_df_all_from_editors,
    _file_signature,
    _norm,
    _normalize_column_name,
    _normalize_group_colors_dataframe,
    _normalize_holidays_dataframe,
    _normalize_inputs_dataframe,
    _normalize_leave_zones_dataframe,
    _normalize_planning_dataframe,
    _safe_int_series,
    _validate_editors,
    default_editor_dataframes,
    editor_dataframes_from_df,
    normalize_leave_zones_df,
)
from render.gantt import _safe_marker, export_figure_bytes


class _FakeUpload(io.BytesIO):
    """Minimal Streamlit UploadedFile stand-in exposing `.name` and `.getvalue()`."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_CSV = os.path.join(REPO_ROOT, "example_tasks.csv")


class TestCoreDates(unittest.TestCase):
    def test_days_and_weeks_between(self):
        d0, d1 = date(2025, 9, 1), date(2025, 9, 7)
        self.assertEqual(days_between(d0, d1, inclusive=True), 7)
        self.assertEqual(days_between(d0, d1, inclusive=False), 6)
        self.assertAlmostEqual(weeks_between(d0, d1, inclusive=True), 1.0)

    def test_business_days_weekends_holidays_and_leave_zones(self):
        # Mon 2025-09-01 to Sun 2025-09-07 => 5 business days (inclusive)
        self.assertEqual(business_days_between(date(2025, 9, 1), date(2025, 9, 7), inclusive=True), 5)
        self.assertEqual(business_days_between(date(2025, 9, 1), date(2025, 9, 5), inclusive=False), 4)
        # Reversed dates handled gracefully
        self.assertEqual(business_days_between(date(2025, 9, 5), date(2025, 9, 1), inclusive=True), 5)
        # Holiday exclusion
        cal = _ensure_busdaycalendar([date(2025, 9, 3)])
        self.assertEqual(business_days_between(date(2025, 9, 1), date(2025, 9, 5), inclusive=True, busdaycal=cal), 4)
        # Leave zones converted to holidays (includes inverted range)
        hz = leave_zones_to_holidays([{"start": date(2025, 9, 4), "end": date(2025, 9, 2)}])
        self.assertIsNotNone(hz)
        self.assertEqual(len(hz), 3)
        cal_z = _ensure_busdaycalendar(hz)
        self.assertEqual(business_days_between(date(2025, 9, 1), date(2025, 9, 5), inclusive=True, busdaycal=cal_z), 2)

    def test_to_date_variants(self):
        self.assertIsNone(to_date(None))
        self.assertIsNone(to_date(float("nan")))
        self.assertIsNone(to_date("not-a-date"))
        self.assertEqual(to_date(date(2025, 9, 1)), date(2025, 9, 1))
        self.assertEqual(to_date(datetime(2025, 9, 1, 12, 0, tzinfo=timezone.utc)), date(2025, 9, 1))
        self.assertEqual(to_date("2025-09-15"), date(2025, 9, 15))

    def test_safe_formatters(self):
        self.assertEqual(_safe_strftime(date(2025, 9, 1), "%d/%m"), "01/09")
        self.assertEqual(_safe_strftime(date(2025, 9, 1), object(), fallback="%d/%m"), "01/09")
        fmt = _safe_date_formatter("%d %b %Y")
        self.assertIsInstance(fmt, mdates.DateFormatter)
        self.assertEqual(_safe_format_duration("{d} j", "Jours", 5, 1.0), "5 j")
        self.assertEqual(_safe_format_duration("{w:.1f} sem", "Semaines", 5, 1.0), "1.0 sem")
        self.assertEqual(_safe_format_duration("{bad_key}", "Jours", 5, 1.0), "5 j")
        self.assertEqual(_safe_format_duration("{bad_key}", "Semaines", 5, 1.0), "1.0 sem")

    def test_date_range_helpers(self):
        s = pd.Series(["2025-09-01", "invalid", "2025-11-17"])
        self.assertEqual(_first_date_or_none(s), date(2025, 9, 1))
        self.assertEqual(_last_date_or_none(s), date(2025, 11, 17))
        self.assertIsNone(_first_date_or_none(pd.Series(dtype=str)))
        self.assertEqual(_parse_date_or(date(2025, 9, 1), None).date(), date(2025, 9, 1))


class TestCoreIO(unittest.TestCase):
    def test_detect_sep(self):
        self.assertEqual(_detect_sep("id;title;start;end\n"), ";")
        self.assertEqual(_detect_sep("id,title,start,end\n"), ",")
        self.assertEqual(_detect_sep("id\ttitle\tstart\tend\n"), "\t")
        self.assertEqual(_detect_sep("date\n2025-01-01\n"), ",")

    def test_read_table_encodings_and_delimiters(self):
        df_semi_utf8 = _read_table(
            _FakeUpload("id;title;start;end\nT1;Développement;2025-09-01;2025-09-05\n".encode("utf-8-sig"), "fr.csv")
        )
        self.assertEqual(list(df_semi_utf8.columns), ["id", "title", "start", "end"])
        self.assertEqual(df_semi_utf8.loc[0, "title"], "Développement")

        df_cp1252 = _read_table(
            _FakeUpload("id;title;start;end\nT1;Réunion d\u2019équipe;2025-09-01;2025-09-05\n".encode("cp1252"), "cp1252.csv")
        )
        self.assertEqual(list(df_cp1252.columns), ["id", "title", "start", "end"])
        self.assertIn("Réunion", df_cp1252.loc[0, "title"])

        df_comma = _read_table(_FakeUpload(b"id,title,start,end\nT1,Alpha,2025-09-01,2025-09-05\n", "en.csv"))
        self.assertEqual(list(df_comma.columns), ["id", "title", "start", "end"])

        df_single = _read_table(_FakeUpload(b"date\n2025-01-01\n2025-05-01\n", "holidays.csv"))
        self.assertEqual(list(df_single.columns), ["date"])
        self.assertEqual(len(df_single), 2)

    def test_example_tasks_csv_and_demo_dataframe(self):
        with open(EXAMPLE_CSV, "rb") as f:
            raw = f.read()
        df, meta = parse_combined_file(_FakeUpload(raw, "example_tasks.csv"))
        self.assertEqual(len(df), 8)
        self.assertEqual(meta, {})
        self.assertEqual(df[df["milestone"] == 1]["id"].tolist(), ["M1", "M2"])

        df_demo = demo_dataframe()
        self.assertEqual(len(df_demo), 8)
        self.assertIn("progress", df_demo.columns)

    def test_parse_separated_files(self):
        df_a = parse_activities_file(_FakeUpload(b" ID , Title , Start , End \nT1,A,2025-09-01,2025-09-02\n", "a.csv"))
        self.assertEqual(df_a["id"].tolist(), ["T1"])

        df_m = parse_milestones_file(_FakeUpload(b" ID , Title , Date , Depends_On , Group \nM1,Go,2025-09-05,T1,Jalons\n", "m.csv"))
        self.assertEqual(df_m["id"].tolist(), ["M1"])
        self.assertEqual(df_m["depends_on"].tolist(), ["T1"])
        self.assertEqual(df_m["group"].tolist(), ["Jalons"])

        df_i = parse_inputs_file(_FakeUpload(b"date,libelle\n2025-09-10,Doc A\n", "i.csv"))
        self.assertEqual(list(df_i.columns), ["date", "label"])

        df_h = parse_holidays_file(_FakeUpload(b"date\n2025-12-25\n", "h.csv"))
        self.assertEqual(len(df_h), 1)

    def test_excel_multisheet_roundtrip(self):
        df_plan = _normalize_planning_dataframe(demo_dataframe())
        df_inp = pd.DataFrame([{"date": date(2025, 9, 10), "label": "Input A"}])
        df_lz = pd.DataFrame([{"start": date(2025, 10, 20), "end": date(2025, 10, 24), "label": "Vacances"}])
        df_hol = pd.DataFrame([{"date": date(2025, 11, 1)}])
        xlsx_bytes = build_excel_bytes(
            df_plan,
            df_inp,
            group_colors_map={"Pilotage": "#1f77b4", "Dév": "ff7f0e"},
            df_leave_zones=df_lz,
            df_holidays=df_hol,
        )
        self.assertTrue(len(xlsx_bytes) > 0)

        parsed_plan, extras = parse_combined_file(_FakeUpload(xlsx_bytes, "donnees.xlsx"))
        self.assertEqual(len(parsed_plan), 8)
        self.assertIn("inputs", extras)
        self.assertIn("leave_zones", extras)
        self.assertIn("holidays", extras)
        self.assertIn("group_colors", extras)
        self.assertEqual(extras["leave_zones"].iloc[0]["label"], "Vacances")
        self.assertEqual(len(extras["holidays"]), 1)
        gc_map = dict(zip(extras["group_colors"]["group"], extras["group_colors"]["color"]))
        self.assertEqual(gc_map["Pilotage"], "#1f77b4")
        self.assertEqual(gc_map["Dév"], "#ff7f0e")


class TestCoreValidation(unittest.TestCase):
    def test_normalization_and_safe_int(self):
        self.assertEqual(_normalize_column_name(" Début "), "debut")
        self.assertEqual(_norm("Dév Équipe"), "dev equipe")
        self.assertEqual(_safe_int_series(pd.Series([1, "0", None, "abc"])).tolist(), [1, 0, 0, 0])

        df_1d = pd.DataFrame([{"id": None, "title": "Audit 1j", "start": "2025-09-05", "end": "2025-09-05", "milestone": 0}])
        df_norm = _normalize_planning_dataframe(df_1d)
        self.assertEqual(df_norm["id"].tolist(), [""])
        self.assertEqual(df_norm["milestone"].tolist(), [0])

        self.assertEqual(len(_normalize_inputs_dataframe(pd.DataFrame())), 0)
        self.assertEqual(len(_normalize_leave_zones_dataframe(pd.DataFrame())), 0)
        self.assertEqual(len(_normalize_holidays_dataframe(pd.DataFrame())), 0)
        self.assertEqual(len(_normalize_group_colors_dataframe(pd.DataFrame())), 0)
        self.assertFalse(normalize_leave_zones_df(None).empty)

    def test_validate_editors(self):
        # Missing columns => early return without KeyError
        errs_missing = _validate_editors(pd.DataFrame({"foo": [1]}), pd.DataFrame({"bar": [1]}))
        self.assertEqual(len(errs_missing), 2)

        # Invalid dates & start > end
        t_bad = pd.DataFrame([
            {"id": "T1", "title": "A", "start": date(2025, 9, 10), "end": date(2025, 9, 5), "progress": 120},
            {"id": "T1", "title": "B", "start": "bad", "end": date(2025, 9, 6), "progress": 10},
        ])
        m_bad = pd.DataFrame([{"id": "M1", "title": "M", "date": "bad"}])
        errs_bad = _validate_editors(t_bad, m_bad)
        self.assertGreaterEqual(len(errs_bad), 4)

        # Valid
        t_ok = pd.DataFrame([{"id": "T1", "title": "A", "start": date(2025, 9, 1), "end": date(2025, 9, 1), "progress": 50}])
        m_ok = pd.DataFrame([{"id": "M1", "title": "M", "date": date(2025, 9, 2), "group": "Jalons", "depends_on": "T1", "marker": "o"}])
        self.assertEqual(_validate_editors(t_ok.copy(), m_ok.copy()), [])

    def test_build_df_all_preserves_milestone_fields(self):
        t_ok, m_ok, i_ok = default_editor_dataframes()
        m_ok = m_ok.copy()
        m_ok["depends_on"] = "T2"
        m_ok["group"] = "Jalons"
        df_all = _build_df_all_from_editors(t_ok, m_ok)
        m_row = df_all[df_all["id"] == "M1"].iloc[0]
        self.assertEqual(m_row["depends_on"], "T2")
        self.assertEqual(m_row["group"], "Jalons")
        self.assertEqual(int(m_row["milestone"]), 1)

        t2, m2, i2 = editor_dataframes_from_df(df_all, i_ok)
        self.assertEqual(t2["id"].tolist(), ["T1", "T2"])
        self.assertEqual(m2["depends_on"].tolist(), ["T2"])
        self.assertEqual(len(i2), 1)

    def test_file_signature_changes_on_content(self):
        self.assertNotEqual(
            _file_signature(_FakeUpload(b"abc", "same.xlsx")),
            _file_signature(_FakeUpload(b"abd", "same.xlsx")),
        )
        self.assertEqual(_file_signature(None), "")


class TestCorePlanning(unittest.TestCase):
    def _load_example(self):
        df = _normalize_planning_dataframe(pd.read_csv(EXAMPLE_CSV))
        df["start"] = pd.to_datetime(df["start"]).dt.date
        df["end"] = pd.to_datetime(df["end"]).dt.date
        return df[df["milestone"] != 1].copy(), df[df["milestone"] == 1].copy()

    def test_apply_planning_filters(self):
        df_tasks, df_ms = self._load_example()

        ft_dev, fm_dev = _apply_planning_filters(df_tasks, df_ms, ["Dév"], "", _norm)
        self.assertEqual(ft_dev["id"].tolist(), ["T4", "T5"])
        self.assertIn("M1", fm_dev["id"].tolist())

        ft_q, fm_q = _apply_planning_filters(df_tasks, df_ms, ["Qualité"], "", _norm)
        self.assertEqual(ft_q["id"].tolist(), ["T6"])
        self.assertIn("M2", fm_q["id"].tolist())

        ft_j, fm_j = _apply_planning_filters(df_tasks, df_ms, ["Jalons"], "", _norm)
        self.assertTrue(ft_j.empty)
        self.assertEqual(set(fm_j["id"].tolist()), {"M1", "M2"})

        # Accent-insensitive search
        ft_s, _ = _apply_planning_filters(df_tasks, df_ms, [], "specifications", _norm)
        self.assertEqual(ft_s["id"].tolist(), ["T2"])

    def test_compute_kpi_metrics(self):
        df_t = pd.DataFrame([
            {"id": "T1", "start": date(2025, 9, 1), "end": date(2025, 9, 5), "progress": 100, "duration_workdays": 5},
            {"id": "T2", "start": date(2025, 9, 8), "end": date(2025, 9, 19), "progress": 0, "duration_workdays": 10},
        ])
        df_m = pd.DataFrame([{"id": "M1", "start": date(2025, 9, 22), "end": date(2025, 9, 22)}])
        k = _compute_kpi_metrics(df_t, df_m, [{"start": date(2025, 9, 10), "end": date(2025, 9, 11)}], True)
        self.assertEqual(k["n_tasks"], 2)
        self.assertEqual(k["n_ms"], 1)
        self.assertEqual(k["n_leaves"], 1)
        self.assertEqual(k["period_label"], "Période (2025)")
        self.assertEqual(k["period_str"], "01/09 → 22/09")
        self.assertAlmostEqual(k["weighted_progress"], 500.0 / 15.0)

        # Cross-year formatting
        df_xy = pd.DataFrame([
            {"id": "T1", "start": date(2025, 12, 1), "end": date(2026, 1, 15), "progress": 0, "duration_workdays": 20},
        ])
        k_xy = _compute_kpi_metrics(df_xy, pd.DataFrame(columns=["start", "end"]), [], True)
        self.assertEqual(k_xy["period_label"], "Période")
        self.assertEqual(k_xy["period_str"], "01/12/25 → 15/01/26")

    def test_stable_color_index(self):
        self.assertEqual(
            _stable_color_index("M1", "Titre A", 10),
            _stable_color_index("M1", "Titre B", 10),
        )
        idx = _stable_color_index("", "Go/No-Go", 10)
        self.assertTrue(0 <= idx < 10)
        self.assertEqual(_stable_color_index("M1", "A", 0), 0)


class TestRenderGantt(unittest.TestCase):
    def test_safe_marker(self):
        self.assertEqual(_safe_marker("o"), "o")
        self.assertEqual(_safe_marker("INVALID_XYZ"), "v")
        self.assertEqual(_safe_marker(""), "v")
        self.assertEqual(_safe_marker(float("nan")), "v")

    def test_export_figure_bytes_and_out_of_range_guard(self):
        x_min = mdates.date2num(date(2025, 9, 1))
        x_max = mdates.date2num(date(2025, 11, 17))
        today_num = mdates.date2num(date(2026, 12, 29))

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh([1], [x_max - x_min], left=[x_min])
        ax.set_xlim(x_min, x_max)
        if x_min <= today_num <= x_max:
            blended = transforms.blended_transform_factory(ax.transData, ax.transAxes)
            ax.axvline(today_num, color="#dc2626", linestyle="--")
            ax.text(today_num, 1.005, "Aujourd'hui", transform=blended, clip_on=True)

        png_b, svg_b, pdf_b = export_figure_bytes(fig, png_dpi=100, close_fig=True)
        self.assertTrue(len(png_b) > 0)
        self.assertIn(b"<svg", svg_b)
        self.assertTrue(pdf_b.startswith(b"%PDF"))
        w, h = struct.unpack(">II", png_b[16:24])
        self.assertLess(w, 1200, f"Figure unexpectedly stretched horizontally: {w}x{h}")


if __name__ == "__main__":
    unittest.main()
