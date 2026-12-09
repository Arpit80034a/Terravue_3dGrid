"""Publication-quality vector (PDF + SVG) and high-DPI PNG plotting utilities
built on pycairo (since matplotlib is absent in the offline venv).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import pathlib

import cairo
import numpy as np


PALETTE = [
    (0.12, 0.47, 0.71),  # blue
    (0.84, 0.37, 0.00),  # vermilion
    (0.00, 0.62, 0.45),  # bluish green
    (0.80, 0.47, 0.65),  # reddish purple
    (0.90, 0.62, 0.00),  # orange
    (0.35, 0.70, 0.90),  # sky blue
]


@dataclass
class LineSeries:
    label: str
    x: Sequence[float]
    y: Sequence[float]
    y_low: Optional[Sequence[float]] = None
    y_high: Optional[Sequence[float]] = None
    color: Optional[Tuple[float, float, float]] = None
    dashed: bool = False


def _draw_line_chart(
    ctx: cairo.Context,
    width: int,
    height: int,
    title: str,
    xlabel: str,
    ylabel: str,
    series_list: List[LineSeries],
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    ml, mr, mt, mb = 78.0, 26.0, 44.0, 56.0
    pw = width - ml - mr
    ph = height - mt - mb

    xs_all, ys_all = [], []
    for s in series_list:
        for xi, yi in zip(s.x, s.y):
            if math.isfinite(xi) and math.isfinite(yi):
                xs_all.append(math.log10(xi) if log_x and xi > 0 else xi)
                ys_all.append(math.log10(yi) if log_y and yi > 0 else yi)
        if s.y_low is not None and s.y_high is not None:
            for lo, hi in zip(s.y_low, s.y_high):
                if math.isfinite(lo):
                    ys_all.append(math.log10(lo) if log_y and lo > 0 else lo)
                if math.isfinite(hi):
                    ys_all.append(math.log10(hi) if log_y and hi > 0 else hi)

    if not xs_all or not ys_all:
        return
    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(ys_all), max(ys_all)
    if abs(xmax - xmin) < 1e-9:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-9:
        ymax = ymin + 1.0
    ypad = 0.08 * (ymax - ymin)
    ymin -= ypad
    ymax += ypad

    def tx(v: float) -> float:
        vv = math.log10(v) if log_x and v > 0 else v
        return ml + (vv - xmin) / (xmax - xmin) * pw

    def ty(v: float) -> float:
        vv = math.log10(v) if log_y and v > 0 else v
        return mt + ph - (vv - ymin) / (ymax - ymin) * ph

    # Grid lines
    ctx.set_line_width(0.8)
    for k in range(5):
        frac = k / 4.0
        gx = ml + frac * pw
        gy = mt + ph - frac * ph
        ctx.set_source_rgb(0.90, 0.91, 0.93)
        ctx.move_to(ml, gy)
        ctx.line_to(ml + pw, gy)
        ctx.stroke()
        ctx.move_to(gx, mt)
        ctx.line_to(gx, mt + ph)
        ctx.stroke()

        # Ticks & labels
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(10.5)
        ctx.set_source_rgb(0.25, 0.28, 0.33)
        yv = ymin + frac * (ymax - ymin)
        y_disp = (10.0 ** yv) if log_y else yv
        ytxt = f"{y_disp:.3g}"
        ext = ctx.text_extents(ytxt)
        ctx.move_to(ml - 8.0 - ext.width, gy + ext.height * 0.4)
        ctx.show_text(ytxt)

        xv = xmin + frac * (xmax - xmin)
        x_disp = (10.0 ** xv) if log_x else xv
        xtxt = f"{x_disp:.3g}"
        extx = ctx.text_extents(xtxt)
        ctx.move_to(gx - extx.width * 0.5, mt + ph + 16.0)
        ctx.show_text(xtxt)

    # Axes frame
    ctx.set_source_rgb(0.15, 0.18, 0.22)
    ctx.set_line_width(1.2)
    ctx.rectangle(ml, mt, pw, ph)
    ctx.stroke()

    # Uncertainty bands first
    for idx, s in enumerate(series_list):
        col = s.color or PALETTE[idx % len(PALETTE)]
        if s.y_low is not None and s.y_high is not None:
            pts_top, pts_bot = [], []
            for xi, lo, hi in zip(s.x, s.y_low, s.y_high):
                if math.isfinite(xi) and math.isfinite(lo) and math.isfinite(hi):
                    pts_top.append((tx(xi), ty(hi)))
                    pts_bot.append((tx(xi), ty(lo)))
            if len(pts_top) >= 2:
                ctx.set_source_rgba(col[0], col[1], col[2], 0.16)
                ctx.move_to(*pts_top[0])
                for p in pts_top[1:]:
                    ctx.line_to(*p)
                for p in reversed(pts_bot):
                    ctx.line_to(*p)
                ctx.close_path()
                ctx.fill()

    # Lines & markers
    for idx, s in enumerate(series_list):
        col = s.color or PALETTE[idx % len(PALETTE)]
        pts = [(tx(xi), ty(yi)) for xi, yi in zip(s.x, s.y) if math.isfinite(xi) and math.isfinite(yi)]
        if not pts:
            continue
        ctx.set_source_rgb(*col)
        ctx.set_line_width(2.2)
        if s.dashed:
            ctx.set_dash([6.0, 4.0])
        else:
            ctx.set_dash([])
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.stroke()
        ctx.set_dash([])
        for px, py in pts:
            ctx.arc(px, py, 3.3, 0, 2 * math.pi)
            ctx.fill()

    # Title & axis labels
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(13.0)
    ctx.set_source_rgb(0.10, 0.12, 0.15)
    te = ctx.text_extents(title)
    ctx.move_to(ml + (pw - te.width) * 0.5, 24.0)
    ctx.show_text(title)

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(11.5)
    xe = ctx.text_extents(xlabel)
    ctx.move_to(ml + (pw - xe.width) * 0.5, height - 14.0)
    ctx.show_text(xlabel)

    ctx.save()
    ye = ctx.text_extents(ylabel)
    ctx.translate(18.0, mt + (ph + ye.width) * 0.5)
    ctx.rotate(-math.pi / 2.0)
    ctx.move_to(0, 0)
    ctx.show_text(ylabel)
    ctx.restore()

    # Legend box (top-right)
    leg_x = ml + pw - 190.0
    leg_y = mt + 10.0
    leg_h = 18.0 * len(series_list) + 10.0
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.88)
    ctx.rectangle(leg_x, leg_y, 180.0, leg_h)
    ctx.fill()
    ctx.set_source_rgb(0.75, 0.77, 0.80)
    ctx.set_line_width(0.8)
    ctx.rectangle(leg_x, leg_y, 180.0, leg_h)
    ctx.stroke()

    ctx.set_font_size(10.0)
    for idx, s in enumerate(series_list):
        col = s.color or PALETTE[idx % len(PALETTE)]
        ry = leg_y + 15.0 + idx * 18.0
        ctx.set_source_rgb(*col)
        ctx.set_line_width(2.2)
        if s.dashed:
            ctx.set_dash([5.0, 3.0])
        ctx.move_to(leg_x + 8.0, ry - 4.0)
        ctx.line_to(leg_x + 30.0, ry - 4.0)
        ctx.stroke()
        ctx.set_dash([])
        ctx.set_source_rgb(0.12, 0.14, 0.18)
        ctx.move_to(leg_x + 36.0, ry)
        ctx.show_text(s.label[:24])


def save_line_plot(
    out_stem: pathlib.Path,
    title: str,
    xlabel: str,
    ylabel: str,
    series_list: List[LineSeries],
    width: int = 720,
    height: int = 440,
    log_x: bool = False,
    log_y: bool = False,
) -> Dict[str, str]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")

    with cairo.PDFSurface(str(pdf_path), width, height) as surf:
        ctx = cairo.Context(surf)
        _draw_line_chart(ctx, width, height, title, xlabel, ylabel, series_list, log_x, log_y)

    with cairo.SVGSurface(str(svg_path), width, height) as surf:
        ctx = cairo.Context(surf)
        _draw_line_chart(ctx, width, height, title, xlabel, ylabel, series_list, log_x, log_y)

    img = cairo.ImageSurface(cairo.FORMAT_ARGB32, width * 2, height * 2)
    ctx = cairo.Context(img)
    ctx.scale(2.0, 2.0)
    _draw_line_chart(ctx, width, height, title, xlabel, ylabel, series_list, log_x, log_y)
    img.write_to_png(str(png_path))

    return {"pdf": str(pdf_path), "svg": str(svg_path), "png": str(png_path)}
