"""FastAPI application for ProjectTimeline v2 (serves API + web/ static SPA).

Run: uvicorn api.main:app --reload
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.service import (
    API_VERSION,
    ApiError,
    compute_planning,
    demo_payload,
    export_csv_payload,
    export_excel_payload,
    export_image_payload,
    health_payload,
    parse_upload_payload,
)


def _model_to_dict(model: BaseModel) -> Dict[str, Any]:
    """Compatible serializer for both Pydantic v1 (.dict) and v2 (.model_dump)."""
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


class ComputeOptions(BaseModel):
    inclusive_duration: bool = True
    selected_groups: List[str] = Field(default_factory=list)
    search_query: str = ""
    show_today_line: bool = True
    today_date: Optional[str] = None
    today_label: str = "Aujourd'hui"
    today_color: str = "#dc2626"
    title: str = "Planning"


class PlanningPayload(BaseModel):
    tasks: List[Dict[str, Any]] = Field(default_factory=list)
    milestones: List[Dict[str, Any]] = Field(default_factory=list)
    inputs: List[Dict[str, Any]] = Field(default_factory=list)
    leave_zones: List[Dict[str, Any]] = Field(default_factory=list)
    holidays: List[Dict[str, Any]] = Field(default_factory=list)
    group_colors: Dict[str, str] = Field(default_factory=dict)
    options: ComputeOptions = Field(default_factory=ComputeOptions)


class ExportImagePayload(PlanningPayload):
    format: str = "png"
    dpi: int = 200


app = FastAPI(title="ProjectTimeline API", version=API_VERSION)


@app.get("/api/health")
def get_health() -> Dict[str, str]:
    return health_payload()


@app.get("/api/demo")
def get_demo() -> Dict[str, Any]:
    return demo_payload()


@app.post("/api/parse")
async def post_parse(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        content = await file.read()
        return parse_upload_payload(file.filename or "", content)
    except ApiError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/compute")
def post_compute(payload: PlanningPayload) -> Dict[str, Any]:
    try:
        return compute_planning(_model_to_dict(payload))
    except ApiError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/export/excel")
def post_export_excel(payload: PlanningPayload) -> Response:
    try:
        data, filename, media_type = export_excel_payload(_model_to_dict(payload))
        return Response(
            content=data,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ApiError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/export/csv")
def post_export_csv(payload: PlanningPayload) -> Response:
    try:
        data, filename, media_type = export_csv_payload(_model_to_dict(payload))
        return Response(
            content=data,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ApiError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/export/image")
def post_export_image(payload: ExportImagePayload) -> Response:
    try:
        data, filename, media_type = export_image_payload(_model_to_dict(payload))
        return Response(
            content=data,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ApiError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


_WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
if os.path.isdir(_WEB_DIR):
    app.mount("/", StaticFiles(directory=_WEB_DIR, html=True), name="web")
