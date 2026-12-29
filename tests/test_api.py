"""Tests for ProjectTimeline v2 API service layer (and conditional FastAPI TestClient).

Compatible with both `python3 -m unittest -v` and `pytest -v`.
"""

from __future__ import annotations

import importlib.util
import io
import os
import struct
import sys
import unittest

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_APP_DIR = os.path.join(REPO_ROOT, "web_app")
if WEB_APP_DIR not in sys.path:
    sys.path.insert(0, WEB_APP_DIR)

from api.service import (
    API_VERSION,
    MAX_UPLOAD_BYTES,
    ApiError,
    compute_planning,
    demo_payload,
    export_csv_payload,
    export_excel_payload,
    export_image_payload,
    health_payload,
    parse_upload_payload,
)

EXAMPLE_CSV = os.path.join(REPO_ROOT, "example_tasks.csv")
HAS_FASTAPI = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


class TestApiService(unittest.TestCase):
    def test_health_payload(self):
        h = health_payload()
        self.assertEqual(h, {"status": "ok", "version": API_VERSION})

    def test_demo_payload_contract(self):
        d = demo_payload()
        for key in ("tasks", "milestones", "inputs", "leave_zones", "holidays", "group_colors", "meta"):
            self.assertIn(key, d)
        self.assertEqual(len(d["tasks"]), 6)
        self.assertEqual(len(d["milestones"]), 2)
        self.assertEqual(len(d["inputs"]), 2)
        self.assertEqual(d["meta"]["source_name"], "demo")
        self.assertTrue(all(t["color"] if "color" in t else True for t in d["tasks"]))
        self.assertEqual(d["milestones"][0]["depends_on"], "T2,T3")

    def test_parse_upload_csv_and_excel(self):
        with open(EXAMPLE_CSV, "rb") as f:
            raw = f.read()
        parsed = parse_upload_payload("example_tasks.csv", raw)
        self.assertEqual(len(parsed["tasks"]), 6)
        self.assertEqual(len(parsed["milestones"]), 2)
        self.assertEqual(parsed["warnings"], [])

        # French semicolon UTF-8-SIG
        fr_bytes = "id;title;start;end;group;milestone;progress;depends_on\nT1;Étude préliminaire;2025-09-01;2025-09-05;Pilotage;0;25;\n".encode("utf-8-sig")
        p_fr = parse_upload_payload("fr.csv", fr_bytes)
        self.assertEqual(p_fr["tasks"][0]["title"], "Étude préliminaire")

        # cp1252 semicolon
        cp_bytes = "id;title;start;end;group\nT1;Réunion d\u2019équipe;2025-09-01;2025-09-05;Pilotage\n".encode("cp1252")
        p_cp = parse_upload_payload("cp.csv", cp_bytes)
        self.assertIn("Réunion", p_cp["tasks"][0]["title"])

        # Extension guard
        with self.assertRaises(ApiError) as ctx_ext:
            parse_upload_payload("notes.txt", b"hello")
        self.assertEqual(ctx_ext.exception.status_code, 400)

        # Empty file guard
        with self.assertRaises(ApiError) as ctx_empty:
            parse_upload_payload("empty.csv", b"")
        self.assertEqual(ctx_empty.exception.status_code, 400)

        # Size limit guard (> 10 MiB)
        with self.assertRaises(ApiError) as ctx_big:
            parse_upload_payload("huge.csv", b"x" * (MAX_UPLOAD_BYTES + 1))
        self.assertEqual(ctx_big.exception.status_code, 413)

    def test_compute_planning_parity_and_dependencies(self):
        demo = demo_payload()
        demo["options"] = {
            "inclusive_duration": True,
            "selected_groups": [],
            "search_query": "",
            "show_today_line": True,
            "today_date": "2026-12-29",  # out of range!
            "today_label": "Aujourd'hui",
            "today_color": "#dc2626",
            "title": "Planning Démo",
        }
        res = compute_planning(demo)
        self.assertTrue(res["valid"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["kpis"]["n_tasks"], 6)
        self.assertEqual(res["kpis"]["n_ms"], 2)
        self.assertEqual(res["kpis"]["period_label"], "Période (2025)")
        self.assertFalse(res["today"]["visible"])  # guarded out of range
        # Verify dependencies include task->milestone and milestone->task links
        edge_pairs = {(d["from_id"], d["to_id"]) for d in res["dependencies"]}
        self.assertIn(("T2", "M1"), edge_pairs)
        self.assertIn(("T3", "M1"), edge_pairs)
        self.assertIn(("M1", "T4"), edge_pairs)
        self.assertIn(("T6", "M2"), edge_pairs)
        # Every task has duration_workdays & color
        for t in res["tasks"]:
            self.assertIn("duration_workdays", t)
            self.assertTrue(t["color"].startswith("#"))

    def test_compute_planning_filter_keeps_linked_milestone(self):
        demo = demo_payload()
        demo["options"] = {"selected_groups": ["Dév"], "search_query": ""}
        res = compute_planning(demo)
        self.assertTrue(res["valid"])
        self.assertEqual([t["id"] for t in res["tasks"]], ["T4", "T5"])
        self.assertIn("M1", [m["id"] for m in res["milestones"]])

    def test_compute_planning_validation_errors(self):
        bad_payload = {
            "tasks": [{"id": "T1", "title": "A", "start": "2025-09-10", "end": "2025-09-05", "progress": 150}],
            "milestones": [{"id": "T1", "title": "Dup", "start": "bad-date"}],
        }
        res = compute_planning(bad_payload)
        self.assertFalse(res["valid"])
        self.assertGreaterEqual(len(res["errors"]), 3)

    def test_export_excel_and_csv(self):
        demo = demo_payload()
        xlsx_b, xlsx_name, xlsx_mime = export_excel_payload(demo)
        self.assertEqual(xlsx_name, "donnees.xlsx")
        self.assertIn("spreadsheetml", xlsx_mime)
        self.assertTrue(len(xlsx_b) > 0)
        # Round-trip through parse_upload_payload
        reparsed = parse_upload_payload(xlsx_name, xlsx_b)
        self.assertEqual(len(reparsed["tasks"]), 6)

        csv_b, csv_name, csv_mime = export_csv_payload(demo)
        self.assertEqual(csv_name, "planning.csv")
        self.assertIn("text/csv", csv_mime)
        df_csv = pd.read_csv(io.BytesIO(csv_b), encoding="utf-8-sig")
        self.assertEqual(len(df_csv), 8)

    def test_export_image_png_svg_pdf(self):
        demo = demo_payload()
        demo["options"] = {"title": "Export HD", "show_today_line": True, "today_date": "2026-12-29"}

        png_b, png_name, png_mime = export_image_payload({**demo, "format": "png", "dpi": 150})
        self.assertTrue(png_name.endswith(".png"))
        self.assertEqual(png_mime, "image/png")
        self.assertTrue(len(png_b) > 0)
        w, h = struct.unpack(">II", png_b[16:24])
        self.assertLess(w, 3000, f"Unexpected stretched PNG width: {w}x{h}")

        svg_b, svg_name, svg_mime = export_image_payload({**demo, "format": "svg"})
        self.assertTrue(svg_name.endswith(".svg"))
        self.assertEqual(svg_mime, "image/svg+xml")
        self.assertIn(b"<svg", svg_b)

        pdf_b, pdf_name, pdf_mime = export_image_payload({**demo, "format": "pdf"})
        self.assertTrue(pdf_name.endswith(".pdf"))
        self.assertEqual(pdf_mime, "application/pdf")
        self.assertTrue(pdf_b.startswith(b"%PDF"))

        with self.assertRaises(ApiError) as ctx_fmt:
            export_image_payload({**demo, "format": "bmp"})
        self.assertEqual(ctx_fmt.exception.status_code, 400)

    def test_real_world_excel_percent_progress_duplicate_id_and_inverted_milestone(self):
        """Regression test for real user XLSX: % progress >100%, duplicate EIND6, N6 start>end."""
        from datetime import date
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "planning"
        ws.append(["ID", "title", "start", "end", "group", "milestone", "progress", "depends_on", "marker"])
        rows = [
            ("T1", "Lancement", date(2025, 9, 1), date(2025, 9, 15), "Pilotage", 0, 2.49, "", ""),
            ("T2", "Études", date(2025, 9, 16), date(2025, 10, 10), "EGEO", 0, 1.0, "T1", ""),
            ("EIND3", "Modélisation", date(2025, 10, 1), date(2025, 10, 2), "EIND", 0, 50.57, "T1", ""),
            ("EIND6", "Analyse des données d'entrée", date(2025, 10, 5), date(2025, 10, 20), "EIND", 0, 0.0, "EIND3", ""),
            ("EIND6", "Mise en forme des effets externes", date(2025, 10, 21), date(2025, 11, 5), "EIND", 0, 0.5, "EIND6", ""),
            ("N6", "Jalon N6", date(2026, 2, 27), date(2026, 2, 9), "Jalons", 1, 0.0, "EIND6", "o"),
        ]
        for r_idx, r in enumerate(rows, start=2):
            ws.append(list(r))
            ws.cell(row=r_idx, column=7).number_format = "0%"

        ws_inp = wb.create_sheet("inputs")
        ws_inp.append(["date", "label"])

        ws_gc = wb.create_sheet("group_colors")
        ws_gc.append(["group", "color"])
        ws_gc.append(["Pilotage", "#1f77b4"])
        ws_gc.append(["EIND", "#ff7f0e"])

        ws_lz = wb.create_sheet("leave_zones")
        ws_lz.append(["start", "end", "label"])
        ws_lz.append([date(2025, 12, 19), date(2026, 1, 3), "Congés Noël"])

        ws_hol = wb.create_sheet("jours_feries")
        ws_hol.append(["date"])
        ws_hol.append([date(2025, 12, 25)])
        ws_hol.append([date(2026, 1, 1)])

        buf = io.BytesIO()
        wb.save(buf)
        xlsx_bytes = buf.getvalue()

        parsed = parse_upload_payload("planning_reel.xlsx", xlsx_bytes)
        self.assertEqual(len(parsed["tasks"]), 5)
        self.assertEqual(len(parsed["milestones"]), 1)
        # Percent conversion & clamping
        by_id = {t["id"]: t for t in parsed["tasks"]}
        self.assertEqual(by_id["T1"]["progress"], 100.0)
        self.assertEqual(by_id["T2"]["progress"], 100.0)
        self.assertEqual(by_id["EIND3"]["progress"], 100.0)
        self.assertEqual(by_id["EIND6"]["progress"], 0.0)
        self.assertEqual(by_id["EIND6_2"]["progress"], 50.0)
        # Partial group_colors still provides EGEO default color
        self.assertIn("EGEO", parsed["group_colors"])
        self.assertEqual(parsed["group_colors"]["Pilotage"], "#1f77b4")
        # Warnings surfaced clearly
        joined_w = " | ".join(parsed["warnings"])
        self.assertIn("T1 (249%)", joined_w)
        self.assertIn("EIND3 (5057%)", joined_w)
        self.assertIn("EIND6 → EIND6_2", joined_w)
        self.assertIn("N6", joined_w)

        # End-to-end compute succeeds with valid == True
        computed = compute_planning({**parsed, "options": {"inclusive_duration": True, "title": "Réel"}})
        self.assertTrue(computed["valid"], computed["errors"])
        self.assertEqual(len(computed["tasks"]), 5)
        self.assertEqual(len(computed["milestones"]), 1)
        self.assertEqual(computed["milestones"][0]["id"], "N6")

    def test_milestone_inherits_group_color_and_15_milestones_export(self):
        payload = {
            "tasks": [
                {"id": "T1", "title": "Calcul thermique", "start": "2025-09-01", "end": "2025-10-15", "group": "ITASCA", "progress": 60, "depends_on": ""},
                {"id": "T2", "title": "Analyse EIND", "start": "2025-10-01", "end": "2025-12-15", "group": "EIND", "progress": 30, "depends_on": "T1"},
                {"id": "T3", "title": "Synthèse EGEO", "start": "2025-12-01", "end": "2026-03-01", "group": "EGEO", "progress": 10, "depends_on": "T2"},
            ],
            "milestones": [
                {
                    "id": f"MI{i}",
                    "title": f"Transmission résultats lot {i} pour revue",
                    "start": f"{2025 + ((8 + (i // 3)) // 12)}-{((8 + (i // 3)) % 12) + 1:02d}-{min(28, 3 + (i % 3) * 8):02d}",
                    "group": "ITASCA" if i % 2 == 0 else "EIND",
                    "depends_on": "",
                    "marker": "o" if i % 3 == 0 else ("x" if i % 3 == 1 else "s"),
                }
                for i in range(15)
            ],
            "group_colors": {"ITASCA": "#e8f104", "EIND": "#1f77b4", "EGEO": "#2ca02c"},
            "options": {"title": "Export 15 Jalons", "show_today_line": False},
            "format": "png",
            "dpi": 150,
        }
        computed = compute_planning(payload)
        self.assertTrue(computed["valid"])
        ms_map = {m["id"]: m for m in computed["milestones"]}
        self.assertEqual(ms_map["MI0"]["color"], "#e8f104")
        self.assertEqual(ms_map["MI1"]["color"], "#1f77b4")

        png_b, png_name, png_mime = export_image_payload(payload)
        self.assertTrue(png_name.endswith(".png"))
        self.assertEqual(png_mime, "image/png")
        self.assertTrue(len(png_b) > 10000)


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx non installés dans cet environnement")
class TestFastApiEndpoints(unittest.TestCase):
    def test_health_and_demo_http(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_demo = client.get("/api/demo")
        self.assertEqual(r_demo.status_code, 200)
        self.assertEqual(len(r_demo.json()["tasks"]), 6)


if __name__ == "__main__":
    unittest.main()
