"""Pure Matplotlib Gantt geometry and export helpers (no Streamlit dependency)."""

from __future__ import annotations

import io
import math

import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle


def _safe_marker(marker, default: str = "v") -> str:
    """Validate a Matplotlib marker symbol, falling back to default if invalid."""
    cand = default if (marker is None or (isinstance(marker, float) and math.isnan(marker))) else str(marker).strip()
    if not cand:
        return default
    try:
        MarkerStyle(cand)
        return cand
    except ValueError:
        return default


def _data_width_in_pixels(ax, x_left, x_right) -> float:
    p0 = ax.transData.transform((x_left, 0))
    p1 = ax.transData.transform((x_right, 0))
    return float(abs(p1[0] - p0[0]))


def _px_to_data_y(ax, px: float) -> float:
    fig = ax.figure
    fig.canvas.draw()
    p0 = ax.transData.transform((0, 0))
    p1 = ax.transData.transform((0, 1))
    py_per_data = abs(p1[1] - p0[1])
    return 0.0 if py_per_data == 0 else float(px / py_per_data)


def _fit_text_in_span(
    ax,
    text_str: str,
    x_center,
    y,
    x_left,
    x_right,
    max_font_size: int = 10,
    min_font_size: int = 6,
    padding_px: int = 6,
    zorder: int = 6,
    ha: str = "center",
    va: str = "center",
    clip_on: bool = False,
):
    """Place text at (x_center, y) and shrink font to fit within [x_left, x_right]."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    available_px = max(_data_width_in_pixels(ax, x_left, x_right) - padding_px, 0)

    for fs in range(max_font_size, min_font_size - 1, -1):
        txt = ax.text(
            x_center,
            y,
            text_str,
            va=va,
            ha=ha,
            fontsize=fs,
            clip_on=clip_on,
            zorder=zorder,
        )
        bbox = txt.get_window_extent(renderer=renderer)
        if bbox.width <= available_px:
            return fs, txt
        txt.remove()
    return None, None


def export_figure_bytes(fig, png_dpi: int = 200, close_fig: bool = False) -> tuple[bytes, bytes, bytes]:
    """Export a Matplotlib figure to (png, svg, pdf) bytes, optionally closing it."""
    try:
        png_buf = io.BytesIO()
        fig.savefig(png_buf, format="png", dpi=png_dpi, bbox_inches="tight")
        svg_buf = io.BytesIO()
        fig.savefig(svg_buf, format="svg", bbox_inches="tight")
        pdf_buf = io.BytesIO()
        fig.savefig(pdf_buf, format="pdf", bbox_inches="tight")
        return png_buf.getvalue(), svg_buf.getvalue(), pdf_buf.getvalue()
    finally:
        if close_fig:
            plt.close(fig)
