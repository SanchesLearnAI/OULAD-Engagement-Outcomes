#!/usr/bin/env python3
"""
Build Official HKUST(GZ) AIAA 3111 Data Mining Course Poster (80 cm x 100 cm)
English revision of the original Group 09 poster, with the supplied template,
figure generators and data tables. Run with Python, pandas, pypdf, PyMuPDF and
an installed Microsoft Edge or Google Chrome browser.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import math
import os
import tempfile
import re
import shutil
import subprocess
from pathlib import Path

import pymupdf as fitz
import pandas as pd
from pypdf import PdfReader, PdfWriter

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parent
DATA_DIR = OUT_DIR / "data_twoline"
ASSETS_DIR = OUT_DIR / "assets"
SVG_DIR = OUT_DIR / "svg_figures"

# Official HKUST(GZ) Template & Two-Line Semantic Palette
C_PURPLE_DARK = "#5B0F78"
C_PURPLE_MID = "#7A1FA2"
C_PURPLE_SOFT = "#8641A8"
C_PURPLE_LIGHT = "#B389CA"
C_PURPLE_BG = "#F8F4FC"
C_PURPLE_BORDER = "#D9C6EC"

C_PASS = "#0D7A75"
C_TEAL_DARK = "#065F5B"
C_TEAL_BG = "#F2FAF9"
C_TEAL_BORDER = "#A7DFD8"

C_FAIL = "#C83E3B"
C_FAIL_BG = "#FEF2F2"
C_AMBER = "#C97A10"
C_INK = "#1F2937"
C_BODY = "#374151"
C_MUTED = "#6B7280"
C_GRID = "#E5E7EB"

FONT_SERIF = "Georgia, 'Times New Roman', serif"
FONT_SANS = "'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'SFMono-Regular', Menlo, Consolas, monospace"


def esc(s: str) -> str:
    return html_lib.escape(str(s), quote=True)


def save_svg(name: str, content: str) -> str:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    (SVG_DIR / name).write_text(content, encoding="utf-8")
    return content


# ==============================================================================
# Official HKUST(GZ) Vector Campus Archway (Extracted from Template PDF)
# ==============================================================================
def make_campus_arch_svg() -> str:
    return '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="1575 48 525 162" width="100%" height="100%" preserveAspectRatio="xMaxYMax meet">
  <g fill="none" stroke="#FFFFFF" stroke-opacity="0.46" stroke-width="1.8" stroke-linejoin="round">
    <path d="M1601.6 137.3 L1836.3 53.9 L2071.0 137.3 Z"/>
    <path d="M1617.2 121.7 L1836.3 69.5 L2055.3 121.7"/>
    <rect x="1591.1" y="137.3" width="490.3" height="20.9"/>
    <line x1="1605.5" y1="158.2" x2="1605.5" y2="210"/>
    <line x1="1629.0" y1="158.2" x2="1629.0" y2="210"/>
    <line x1="1657.6" y1="158.2" x2="1657.6" y2="210"/>
    <line x1="1681.1" y1="158.2" x2="1681.1" y2="210"/>
    <line x1="1709.8" y1="158.2" x2="1709.8" y2="210"/>
    <line x1="1733.3" y1="158.2" x2="1733.3" y2="210"/>
    <line x1="1939.3" y1="158.2" x2="1939.3" y2="210"/>
    <line x1="1962.8" y1="158.2" x2="1962.8" y2="210"/>
    <line x1="1991.5" y1="158.2" x2="1991.5" y2="210"/>
    <line x1="2014.9" y1="158.2" x2="2014.9" y2="210"/>
    <line x1="2043.6" y1="158.2" x2="2043.6" y2="210"/>
    <line x1="2067.1" y1="158.2" x2="2067.1" y2="210"/>
    <path d="M1752.8 210 V206 A83.5 53 0 0 1 1919.7 206 V210"/>
  </g>
</svg>'''


# ==============================================================================
# Left Column Visual Pipeline Infographics (Large Crisp Diagram Typography!)
# ==============================================================================
def make_intro_timeline_svg() -> str:
    """Shared d±14 Timeline & As-Of Masking Strip inside Introduction (670 x 136 -> large crisp labels)."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 670 136" width="100%" height="100%">
  <!-- Timeline Row -->
  <rect x="2" y="4" width="128" height="74" rx="8" fill="#F8FAFC" stroke="#94A3B8" stroke-width="2"/>
  <text x="66" y="35" fill="{C_INK}" font-family="{FONT_SANS}" font-size="18.5" font-weight="800" text-anchor="middle">Registered</text>
  <text x="66" y="61" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="15.8" font-weight="700" text-anchor="middle">19 offerings</text>

  <rect x="138" y="4" width="154" height="74" rx="8" fill="#FFFFFF" stroke="#516A80" stroke-width="2.2"/>
  <text x="215" y="35" fill="{C_INK}" font-family="{FONT_SANS}" font-size="18.5" font-weight="800" text-anchor="middle">First 14 days</text>
  <text x="215" y="61" fill="#516A80" font-family="{FONT_SANS}" font-size="16.2" font-weight="800" text-anchor="middle">Days −13 to 0</text>

  <!-- 1st TMA Deadline Marker -->
  <line x1="300" y1="0" x2="300" y2="84" stroke="{C_FAIL}" stroke-width="3.6"/>
  <rect x="224" y="79" width="152" height="25" rx="5.5" fill="{C_FAIL}"/>
  <text x="300" y="96" fill="#FFFFFF" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">Day 0 · TMA due</text>

  <rect x="308" y="4" width="170" height="74" rx="8" fill="#EFF4F7" stroke="#516A80" stroke-width="2.3"/>
  <text x="393" y="35" fill="#30495D" font-family="{FONT_SANS}" font-size="18.5" font-weight="800" text-anchor="middle">Next 14 days</text>
  <text x="393" y="61" fill="#516A80" font-family="{FONT_SANS}" font-size="16.2" font-weight="800" text-anchor="middle">Days +1 to +14</text>

  <rect x="486" y="4" width="182" height="74" rx="8" fill="#30495D"/>
  <text x="577" y="35" fill="#FFFFFF" font-family="{FONT_SANS}" font-size="18.0" font-weight="800" text-anchor="middle">Day +14 alert</text>
  <text x="577" y="61" fill="#E5EDF3" font-family="{FONT_SANS}" font-size="15.2" font-weight="700" text-anchor="middle">Next TMA ≥7d</text>

  <!-- As-Of Leakage Guardrail Bar -->
  <rect x="2" y="107" width="666" height="27" rx="6" fill="#EFF3F6" stroke="#BBCAD4" stroke-width="1.4"/>
  <text x="335" y="125" fill="#30495D" font-family="{FONT_SANS}" font-size="14.8" font-weight="700" text-anchor="middle">
    Strict cutoff: any submission after Day +14 still counted as missing on Day +14.
  </text>
</svg>'''
    return save_svg("fig1_window_strip.svg", svg)


def make_cohort_donut_svg() -> str:
    """Crisp Cohort Outcome Mix Donut Chart (24,125 Eligible day 14) for Methods [1]."""
    cx, cy, r_out, r_in = 104.0, 100.0, 94.0, 50.0
    slices = [
        (11105 / 24125, "#14968F", "46%"),  # Pass 46.0%
        (2609 / 24125, "#065F5B", "11%"),   # Distinction 10.8%
        (6092 / 24125, C_FAIL, "25%"),      # Fail 25.3%
        (4319 / 24125, "#D97706", "18%"),   # Withdrawn 17.9%
    ]
    paths = []
    labels = []
    ang = -90.0
    for frac, col, lbl in slices:
        d_ang = frac * 360.0
        a0, a1 = math.radians(ang), math.radians(ang + d_ang)
        am = math.radians(ang + d_ang / 2.0)
        large = 1 if d_ang > 180.0 else 0

        x0_o, y0_o = cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)
        x1_o, y1_o = cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)
        x1_i, y1_i = cx + r_in * math.cos(a1), cy + r_in * math.sin(a1)
        x0_i, y0_i = cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)

        d_str = (
            f"M {x0_o:.2f} {y0_o:.2f} "
            f"A {r_out:.1f} {r_out:.1f} 0 {large} 1 {x1_o:.2f} {y1_o:.2f} "
            f"L {x1_i:.2f} {y1_i:.2f} "
            f"A {r_in:.1f} {r_in:.1f} 0 {large} 0 {x0_i:.2f} {y0_i:.2f} Z"
        )
        paths.append(f'<path d="{d_str}" fill="{col}" stroke="#FFFFFF" stroke-width="2.4" stroke-linejoin="round"/>')

        rm = (r_out + r_in) / 2.0
        lx, ly = cx + rm * math.cos(am), cy + rm * math.sin(am) + 5.8
        labels.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#FFFFFF" font-family="{FONT_SANS}" '
            f'font-size="17.2" font-weight="800" text-anchor="middle">{lbl}</text>'
        )
        ang += d_ang

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 208 200" width="100%" height="100%">
  {"".join(paths)}
  {"".join(labels)}
  <text x="{cx:.1f}" y="{cy-2:.1f}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="24" font-weight="800" text-anchor="middle">24,125</text>
  <text x="{cx:.1f}" y="{cy+17.5:.1f}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.2" font-weight="700" text-anchor="middle">Active @ +14</text>
</svg>'''
    return save_svg("fig1_cohort_donut.svg", svg)


def make_branch_arrow_svg() -> str:
    """Orthogonal Two-Line Branching Connector (Cohort Card -> Line A Teal || Line B Purple)."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 670 30" width="100%" height="100%">
  <!-- Center Stem -->
  <line x1="335" y1="0" x2="335" y2="12" stroke="#40586C" stroke-width="4"/>
  <!-- Left Branch to Line A (Teal) -->
  <path d="M 335 12 L 164 12 L 164 22" fill="none" stroke="{C_PASS}" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="164,30 155,19 173,19" fill="{C_PASS}"/>
  <!-- Right Branch to Line B (Purple) -->
  <path d="M 335 12 L 506 12 L 506 22" fill="none" stroke="{C_PURPLE_DARK}" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="506,30 497,19 515,19" fill="{C_PURPLE_DARK}"/>
</svg>'''
    return save_svg("fig1_branch_arrow.svg", svg)


def make_fig1b_clusters_svg() -> str:
    """Large-Font Proportional K-Means Click Strata & 1:1 Equal-Click Pairing Diagram (660 x 146)."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 146" width="100%" height="100%">
  <!-- Zero-Click Stratum -->
  <rect x="2" y="3" width="150" height="96" rx="8" fill="#FEE2E2" stroke="{C_FAIL}" stroke-width="2"/>
  <text x="77" y="29" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="17.5" font-weight="800" text-anchor="middle">Zero clicks</text>
  <text x="77" y="54" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="700" text-anchor="middle">2,171 records</text>
  <rect x="14" y="65" width="126" height="26" rx="5.5" fill="#FFFFFF" opacity="0.94"/>
  <text x="77" y="83" fill="#991B1B" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="middle">607 pairs</text>

  <!-- Low K-Means Stratum -->
  <rect x="160" y="3" width="236" height="96" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="2"/>
  <text x="278" y="29" fill="#92400E" font-family="{FONT_SANS}" font-size="17.5" font-weight="800" text-anchor="middle">Low · 1–42 clicks</text>
  <text x="278" y="54" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="700" text-anchor="middle">6,741 · mean 17 clicks</text>
  <rect x="196" y="65" width="164" height="26" rx="5.5" fill="#FFFFFF" opacity="0.94"/>
  <text x="278" y="83" fill="#92400E" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="middle">2,140 pairs</text>

  <!-- High K-Means Stratum -->
  <rect x="404" y="3" width="254" height="96" rx="8" fill="#CCFBF1" stroke="{C_PASS}" stroke-width="2"/>
  <text x="531" y="29" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="17.5" font-weight="800" text-anchor="middle">High · 43+ clicks</text>
  <text x="531" y="54" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="700" text-anchor="middle">10,894 · mean 195 clicks</text>
  <rect x="449" y="65" width="164" height="26" rx="5.5" fill="#FFFFFF" opacity="0.94"/>
  <text x="531" y="83" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="middle">2,018 pairs</text>

  <!-- Split Two-Badge Summary Row -->
  <rect x="2" y="107" width="292" height="36" rx="6.5" fill="#F0FDFA" stroke="#99E6DF" stroke-width="1.5"/>
  <text x="148" y="130" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="14.8" font-weight="800" text-anchor="middle">
    2 bands · silhouette 0.583
  </text>
  <rect x="302" y="107" width="356" height="36" rx="6.5" fill="#F0FDFA" stroke="#99E6DF" stroke-width="1.5"/>
  <text x="480" y="130" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="14.8" font-weight="800" text-anchor="middle">
    4,768 pairs · 4,765 within same band
  </text>
</svg>'''
    return save_svg("fig1b_kmeans_clusters.svg", svg)


def make_lineb_ladder_svg() -> str:
    """Full-Width Visual Stepwise AP Progression & Two-Model Duel Diagram for Line B (660 x 154)."""
    node = pd.read_csv(DATA_DIR / "node_models.csv").groupby("model")["average_precision"].mean()
    base_ap = node["B0_clicks"]
    submission_ap = node["B2_clicks_submission"]
    x0 = 208.0

    def bw(ap: float) -> float:
        return ap * 316.0

    elems = []
    for gv in [0.25, 0.50, 0.75]:
        gx = x0 + bw(gv)
        elems.append(f'<line x1="{gx:.1f}" y1="4" x2="{gx:.1f}" y2="112" stroke="#E5E7EB" stroke-width="1.3" stroke-dasharray="3,2"/>')

    rows = [
        ("Click totals + offering", base_ap, None, "#94A3B8", None, f"{base_ap:.4f}"),
        ("Add submission status¹", submission_ap, None, "#0D9488", None, f"{submission_ap:.4f} (+{submission_ap - base_ap:.4f})"),
        ("Full model, no marks", 0.6714, 0.6788, C_PASS, "#065F5B", ".671 → .679"),
        ("Full model with marks", 0.7136, 0.7199, C_PURPLE_MID, C_PURPLE_DARK, ".714 → .720"),
    ]
    for idx, (lbl, ap1, ap2, col1, col2, tag) in enumerate(rows):
        ry = 5 + idx * 27.5
        w1 = bw(ap1)
        elems.append(
            f'<text x="{x0-8:.0f}" y="{ry+16.5:.1f}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.8" font-weight="800" text-anchor="end">{esc(lbl)}</text>'
            f'<rect x="{x0:.1f}" y="{ry+1:.1f}" width="{w1:.1f}" height="21" rx="4.5" fill="{col1}"/>'
        )
        end_x = x0 + w1
        if ap2 is not None and col2 is not None:
            w2 = bw(ap2) - w1
            elems.append(f'<rect x="{x0+w1-2:.1f}" y="{ry+1:.1f}" width="{w2+2:.1f}" height="21" rx="4" fill="{col2}"/>')
            end_x = x0 + bw(ap2)
        tcol = col2 if col2 else (C_INK if idx == 0 else col1)
        elems.append(
            f'<text x="{end_x+8:.1f}" y="{ry+16.5:.1f}" fill="{tcol}" font-family="{FONT_SANS}" font-size="15.4" font-weight="800">{esc(tag)}</text>'
        )

    elems.append(f'<rect x="2" y="118" width="656" height="33" rx="6.5" fill="#FAF5FF" stroke="#D8B4FE" stroke-width="1.5"/>')
    elems.append(
        f'<text x="330" y="140" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">'
        f'¹ In by Day +14 &amp; late flag · Arrows show Logistic → XGBoost AP'
        f'</text>'
    )
    return save_svg("fig1c_lineb_ladder.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 154" width="100%" height="100%">{"".join(elems)}</svg>')


def make_step_chevron_svg() -> str:
    """Bold compact pill-badge vector chevron bridging Methods pipeline cards."""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 24" width="100%" height="100%">
  <line x1="20" y1="12" x2="66" y2="12" stroke="#CBD6DE" stroke-width="2" stroke-linecap="round"/>
  <rect x="72" y="2" width="36" height="20" rx="10" fill="#EFF3F6" stroke="#9FB0BD" stroke-width="1.6"/>
  <path d="M 84.5 9.5 L 90 15.5 L 95.5 9.5" fill="none" stroke="#486277" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="114" y1="12" x2="160" y2="12" stroke="#CBD6DE" stroke-width="2" stroke-linecap="round"/>
</svg>'''


# ==============================================================================
# BEHAVIOURAL LINE (LINE A) FIGURES — Exact Portrait Slot Ratios + Unified Sans!
# ==============================================================================
def make_fig2_daily_svg(df_dp: pd.DataFrame) -> str:
    w, h = 340, 556
    lx0, ly0, lw, lh = 50, 76, 276, 286

    def dx(day: float) -> float:
        return lx0 + ((day + 13.0) / 27.0) * lw

    def dy(val: float) -> float:
        return ly0 + lh - (val / 20.0) * lh

    dp_pass = df_dp[df_dp["outcome"] == "Pass"].sort_values("relative_day")
    dp_fail = df_dp[df_dp["outcome"] == "Fail"].sort_values("relative_day")
    dp_with = df_dp[df_dp["outcome"] == "Withdrawn"].sort_values("relative_day")

    elems = []
    xz = dx(0)
    boundary = dx(0.5)
    elems.append(f'<rect x="{lx0}" y="{ly0}" width="{boundary-lx0:.1f}" height="{lh}" fill="#FAFAFA"/>')
    elems.append(f'<rect x="{boundary:.1f}" y="{ly0}" width="{lx0+lw-boundary:.1f}" height="{lh}" fill="#E6FFFA" opacity="0.65"/>')
    for yv in [0, 5, 10, 15, 20]:
        yy = dy(yv)
        elems.append(
            f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1.2"/>'
            f'<text x="{lx0-7}" y="{yy+5:.1f}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.4" font-weight="700" text-anchor="end">{yv}</text>'
        )
    elems.append(f'<text transform="translate(15, {ly0+lh/2:.1f}) rotate(-90)" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.2" font-weight="700" text-anchor="middle">Mean daily clicks</text>')
    for dv, lbl in [(-13, "−13"), (-7, "−7"), (0, "0"), (7, "+7"), (14, "+14")]:
        elems.append(f'<text x="{dx(dv):.1f}" y="{ly0+lh+23}" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="14.2" font-weight="700" text-anchor="middle">{lbl}</text>')
    elems.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+45}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.6" font-weight="700" text-anchor="middle">Days from first TMA deadline</text>')

    elems.append(f'<line x1="{xz:.1f}" y1="{ly0}" x2="{xz:.1f}" y2="{ly0+lh}" stroke="{C_INK}" stroke-width="2.2" stroke-dasharray="5,3"/>')

    p_pts = " ".join(f"{dx(r.relative_day):.1f},{dy(r.mean_clicks_per_record):.1f}" for r in dp_pass.itertuples())
    w_pts = " ".join(f"{dx(r.relative_day):.1f},{dy(r.mean_clicks_per_record):.1f}" for r in dp_with.itertuples())
    f_pts = " ".join(f"{dx(r.relative_day):.1f},{dy(r.mean_clicks_per_record):.1f}" for r in dp_fail.itertuples())
    elems.append(f'<polyline points="{p_pts}" fill="none" stroke="{C_PASS}" stroke-width="4.2"/>')
    elems.append(f'<polyline points="{w_pts}" fill="none" stroke="{C_AMBER}" stroke-width="3.0" stroke-dasharray="5,3"/>')
    elems.append(f'<polyline points="{f_pts}" fill="none" stroke="{C_FAIL}" stroke-width="4.2"/>')

    elems.append(f'<rect x="{xz+6:.1f}" y="{ly0+8}" width="136" height="28" rx="4.5" fill="#FFFFFF" stroke="#99E6DF" stroke-width="1.3"/>')
    elems.append(f'<text x="{xz+74:.1f}" y="{ly0+27}" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.4" font-weight="800" text-anchor="middle">Day 0 · TMA due</text>')
    elems.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{C_BODY}" stroke-width="1.4"/>')

    # Bottom Sub-Panel: Raw vs 1:1 Matched Post-Click Compression Bar
    elems.append(f'<rect x="8" y="422" width="324" height="126" rx="6.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>')
    elems.append(f'<text x="16" y="447" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="14.8" font-weight="800">Clicks in days +1 to +14</text>')
    elems.append(f'<text x="82" y="479" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="13.6" font-weight="700" text-anchor="end">Raw</text>')
    elems.append(f'<rect x="88" y="462" width="160" height="15" rx="3" fill="{C_PASS}"/><text x="254" y="475" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="13.8" font-weight="800">136.8</text>')
    elems.append(f'<rect x="88" y="480" width="70" height="15" rx="3" fill="{C_FAIL}"/><text x="164" y="493" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.8" font-weight="800">59.8 (2.3×)</text>')
    elems.append(f'<text x="82" y="524" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800" text-anchor="end">Matched</text>')
    elems.append(f'<rect x="88" y="507" width="86.0" height="15" rx="3" fill="{C_PASS}"/><text x="180" y="520" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="13.8" font-weight="800">73.2 Pass</text>')
    elems.append(f'<rect x="88" y="525" width="85.9" height="15" rx="3" fill="{C_FAIL}"/><text x="180" y="538" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.8" font-weight="800">73.1 Fail</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">
  <text x="8" y="25" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="16.8" font-weight="800">Fig. 2 · Daily clicks (28 days)</text>
  <line x1="8" y1="50" x2="26" y2="50" stroke="{C_PASS}" stroke-width="4.0"/><text x="30" y="55" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">Pass / dist.</text>
  <line x1="128" y1="50" x2="146" y2="50" stroke="{C_AMBER}" stroke-width="3.0" stroke-dasharray="4,2"/><text x="150" y="55" fill="{C_AMBER}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">Withdrawn</text>
  <line x1="252" y1="50" x2="270" y2="50" stroke="{C_FAIL}" stroke-width="4.0"/><text x="274" y="55" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">Fail</text>
  {"".join(elems)}
</svg>'''
    return save_svg("fig2_daily_curves.svg", svg)


def make_fig3_contrasts_svg() -> str:
    w, h = 365, 556
    items = [
        ("Active days", "−0.37d", "[−.44, −.30]", -.368/1.6, -.440/1.6, -.295/1.6, C_PASS),
        ("Last click day", "−0.52d", "11.0 vs 11.5", -.52/1.6, None, None, C_PASS),
        ("Week-2 share", "−3.7 pts", "[−5.0, −2.4]", -3.684/5, -4.965/5, -2.411/5, C_PASS),
        ("Mean gap", "+0.32d", "[+.24, +.39]", .320/1.6, .238/1.6, .389/1.6, C_FAIL),
        ("Longest gap", "+0.39d", "[+.30, +.47]", .389/1.6, .303/1.6, .473/1.6, C_FAIL),
        ("Hand-in day", "+1.38d", "[+1.18, +1.57]", 1.381/1.6, 1.182/1.6, 1.568/1.6, C_FAIL),
    ]
    zx = 190
    elems = [
        f'<text x="8" y="25" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="16.8" font-weight="800">Fig. 3 · Matched-pair contrasts</text>',
        f'<text x="8" y="47" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.6" font-weight="700">Fail minus pass · 95% bootstrap CIs</text>',
        f'<rect x="116" y="80" width="74" height="462" fill="#E6FFFA" opacity="0.65"/>',
        f'<rect x="190" y="80" width="74" height="462" fill="#FEF2F2" opacity="0.7"/>',
        f'<line x1="{zx}" y1="72" x2="{zx}" y2="546" stroke="{C_INK}" stroke-width="2"/>',
        f'<text x="{zx-6}" y="68" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="13.4" font-weight="800" text-anchor="end">Lower in fail</text>',
        f'<text x="{zx+6}" y="68" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.4" font-weight="800">Higher in fail</text>',
    ]
    for idx, (lbl, vstr, cistr, nv, nlo, nhi, col) in enumerate(items):
        ry = 118 + idx * 75.5
        bw = abs(nv) * 74
        bx = zx - bw if nv < 0 else zx
        xlo = zx + (nv if nlo is None else nlo) * 74
        xhi = zx + (nv if nhi is None else nhi) * 74
        elems.append(
            f'<text x="110" y="{ry+5}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800" text-anchor="end">{esc(lbl)}</text>'
            f'<rect x="{bx:.1f}" y="{ry-15}" width="{bw:.1f}" height="30" rx="4.5" fill="{col}" opacity="0.9"/>'
            f'<g opacity="{0 if nlo is None else 1}"><line x1="{xlo:.1f}" y1="{ry}" x2="{xhi:.1f}" y2="{ry}" stroke="{C_INK}" stroke-width="2.3"/>'
            f'<line x1="{xlo:.1f}" y1="{ry-6}" x2="{xlo:.1f}" y2="{ry+6}" stroke="{C_INK}" stroke-width="2.0"/>'
            f'<line x1="{xhi:.1f}" y1="{ry-6}" x2="{xhi:.1f}" y2="{ry+6}" stroke="{C_INK}" stroke-width="2.0"/></g>'
            f'<text x="270" y="{ry}" fill="{col}" font-family="{FONT_SANS}" font-size="15.2" font-weight="800">{esc(vstr)}</text>'
            f'<text x="270" y="{ry+19}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.0" font-weight="700">{esc(cistr)}</text>'
        )
    return save_svg("fig3_matched_contrasts.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig4_submission_svg() -> str:
    w, h = 325, 556
    cluster = pd.read_csv(DATA_DIR / "t11_x_volume_cluster_effects.csv").set_index(["cluster", "feature"])
    zero = cluster.loc[("zero", "submitted_by_cutoff")]
    high = cluster.loc[("high", "submitted_after_due")]

    def rate_bar(y, share, group, colour):
        width = share * 276
        return (f'<rect x="16" y="{y}" width="{width:.2f}" height="21" rx="3.5" fill="{colour}"/>'
                f'<text x="{23+width:.2f}" y="{y+16}" fill="{colour}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800">{group} {share:.1%}</text>')
    bands = [
        ("7+|early", 0.1589, "#14968F"),
        ("1–6|early", 0.1972, "#2A9D8F"),
        ("Due|day", 0.3584, C_AMBER),
        ("1–7|late", 0.4809, "#E06D53"),
        ("8–14|late", 0.4586, "#E06D53"),
        ("Still|missing", 0.7592, C_FAIL),
    ]
    elems = [
        f'<text x="8" y="25" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="16.4" font-weight="800">Fig. 4A · Failure by hand-in</text><text x="8" y="45" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.0" font-weight="700">All 19,806 pass/fail records</text>'
    ]
    x0, y0, pw, ph = 48, 56, 266, 236
    for yv in [0.0, 0.25, 0.50, 0.75]:
        yy = y0 + ph - (yv / 0.85) * ph
        elems.append(
            f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1.2"/>'
            f'<text x="{x0-6}" y="{yy+5:.1f}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.4" font-weight="700" text-anchor="end">{int(yv*100)}%</text>'
        )
    for idx, (lbl, rate, col) in enumerate(bands):
        bx = x0 + 5 + idx * 43.4
        bh = (rate / 0.85) * ph
        by = y0 + ph - bh
        elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="31" height="{bh:.1f}" rx="4" fill="{col}"/>'
            f'<text x="{bx+15.5:.1f}" y="{by-6:.1f}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.0" font-weight="800" text-anchor="middle">{rate*100:.0f}%</text>'
            f'<text x="{bx+15.5:.1f}" y="{y0+ph+17}" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="12.8" font-weight="700" text-anchor="middle">{esc(lbl.split("|")[0])}<tspan x="{bx+15.5:.1f}" dy="15">{esc(lbl.split("|")[1])}</tspan></text>'
        )
    elems.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BODY}" stroke-width="1.4"/>')

    # Bottom Panel Fig. 4B
    elems.append(f'<line x1="10" y1="340" x2="315" y2="340" stroke="#D1D5DB" stroke-width="1.2"/>')
    elems.append(f'<text x="8" y="365" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="15.8" font-weight="800">Fig. 4B · Within click bands</text>')

    elems.append(f'<rect x="8" y="378" width="309" height="80" rx="6.5" fill="#FEF2F2" stroke="#FECACA" stroke-width="1.2"/>')
    elems.append(f'<text x="16" y="401" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">607 zero-click pairs · missing @ +14</text>')
    elems.append(rate_bar(410, 1 - zero.fail_mean, "Fail", C_FAIL))
    elems.append(rate_bar(434, 1 - zero.pass_mean, "Pass", C_PASS))

    elems.append(f'<rect x="8" y="468" width="309" height="80" rx="6.5" fill="#F0FDFA" stroke="#99E6DF" stroke-width="1.2"/>')
    elems.append(f'<text x="16" y="491" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">2,018 high-click pairs · submitted late</text>')
    elems.append(rate_bar(500, high.fail_mean, "Fail", C_FAIL))
    elems.append(rate_bar(524, high.pass_mean, "Pass", C_PASS))

    return save_svg("fig4_submission_surge.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig5_cohorts_svg(df_pres: pd.DataFrame) -> str:
    w, h = 390, 556
    act = df_pres[df_pres["feature"] == "post_active_days"].copy()
    sil = df_pres[df_pres["feature"] == "post_longest_inactive_run"].copy()
    act["cohort"] = act["code_module"] + act["code_presentation"].str[-3:]
    merged = act[["cohort", "pairs", "fail_minus_pass"]].rename(columns={"fail_minus_pass": "d_act"}).merge(
        sil[["code_module", "code_presentation", "fail_minus_pass"]].assign(
            cohort=lambda d: d["code_module"] + d["code_presentation"].str[-3:]
        )[["cohort", "fail_minus_pass"]].rename(columns={"fail_minus_pass": "d_sil"}),
        on="cohort",
    )

    elems = [
        f'<text x="8" y="25" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="16.4" font-weight="800">Fig. 5 · All 19 course offerings</text>',
        f'<text x="8" y="48" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">▲ Longer gap (19/19)</text>',
        f'<text x="196" y="48" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">▼ Fewer active days (19/19)</text>',
    ]
    x0, y_zero, col_w, scale_y = 62, 246, 16.8, 184.0
    elems.append(f'<rect x="{x0}" y="60" width="{19*col_w:.1f}" height="{y_zero-60}" fill="#FEF2F2" opacity="0.65"/>')
    elems.append(f'<rect x="{x0}" y="{y_zero}" width="{19*col_w:.1f}" height="184" fill="#E6FFFA" opacity="0.65"/>')
    elems.append(f'<text transform="translate(15, {y_zero}) rotate(-90)" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.4" font-weight="700" text-anchor="middle">Difference in days (fail − pass)</text>')
    for yv in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        yy = y_zero - yv * scale_y
        elems.append(
            f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+19*col_w:.1f}" y2="{yy:.1f}" stroke="{"#1F2937" if yv==0 else C_GRID}" stroke-width="{"1.9" if yv==0 else "1.1"}"/>'
            f'<text x="{x0-6}" y="{yy+4.5:.1f}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.4" font-weight="700" text-anchor="end">{yv:+.1f}</text>'
        )

    for idx, r in enumerate(merged.itertuples()):
        cx = x0 + idx * col_w + col_w / 2
        ya = y_zero - r.d_act * scale_y
        ys = y_zero - r.d_sil * scale_y
        elems.append(
            f'<rect x="{cx-5.3:.1f}" y="{ys:.1f}" width="10.6" height="{y_zero-ys:.1f}" rx="2" fill="{C_FAIL}" opacity="0.9"/>'
            f'<rect x="{cx-5.3:.1f}" y="{y_zero:.1f}" width="10.6" height="{ya-y_zero:.1f}" rx="2" fill="{C_PASS}" opacity="0.9"/>'
            f'<text transform="translate({cx+3.8:.1f}, 442) rotate(-48)" fill="{C_INK}" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" text-anchor="end">{esc(r.cohort)}</text>'
        )

    elems.append(f'<rect x="8" y="484" width="374" height="64" rx="6.5" fill="#F0FDFA" stroke="#99E6DF" stroke-width="1.3"/>')
    elems.append(f'<text x="195" y="510" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="14.0" font-weight="800" text-anchor="middle">19 / 19 offerings consistent in both direction &amp; sign</text>')
    elems.append(f'<text x="195" y="534" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700" text-anchor="middle">3-day silence motif: 319 fail-only vs 221 pass-only pairs</text>')
    return save_svg("fig5_cohort_consistency.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig_b3_svg() -> str:
    """Companion SVG under Table 1 in A3: Exact Slot Aspect Ratio (680 x 262) + Large Fonts!"""
    w, h = 680, 262
    timing = pd.read_csv(DATA_DIR / "tma_submission_joint_effects.csv").set_index(["subset", "feature"])
    timing_row = timing.loc[("positive_post_pre20", "relative_submission_day")]
    def forest_x(value):
        return 500 + 82 * value
    elems = [
        f'<rect x="4" y="4" width="328" height="254" rx="7" fill="#F0FDFA" stroke="#99E6DF" stroke-width="1.3"/>',
        f'<text x="16" y="34" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="16.5" font-weight="800">Window sensitivity (active / gap Δ)</text>',
        f'<text x="72" y="82" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="end">14d</text>',
        f'<rect x="80" y="62" width="56" height="27" rx="4" fill="{C_PASS}"/><text x="144" y="81" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800">−0.37 / +0.39d</text>',
        f'<text x="72" y="138" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="end">21d</text>',
        f'<rect x="80" y="118" width="88" height="27" rx="4" fill="{C_PASS}"/><text x="176" y="137" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800">−0.58 / +0.64d</text>',
        f'<text x="72" y="194" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.2" font-weight="800" text-anchor="end">28d</text>',
        f'<rect x="80" y="174" width="134" height="27" rx="4" fill="{C_PASS}"/><text x="222" y="193" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800">−0.90 / +0.94d</text>',
        f'<line x1="16" y1="218" x2="320" y2="218" stroke="#99E6DF" stroke-width="1.2"/>',
        f'<text x="168" y="242" fill="{C_TEAL_DARK}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800" text-anchor="middle">Mean TMA marks: fail 69.4 vs pass 78.6</text>',
        # Right: T4* Joint Match (n=410) 95% CI Forest Strip
        f'<rect x="342" y="4" width="334" height="254" rx="7" fill="#FFFBEB" stroke="#FDE68A" stroke-width="1.3"/>',
        f'<text x="354" y="34" fill="#92400E" font-family="{FONT_SANS}" font-size="16.5" font-weight="800">Strictest 410 pairs (95% CI)</text>',
        f'<line x1="500" y1="48" x2="500" y2="224" stroke="{C_INK}" stroke-width="2.0" stroke-dasharray="4,2"/>',
        f'<text x="500" y="244" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.8" font-weight="700" text-anchor="middle">0 (No difference)</text>',
        f'<text x="448" y="84" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800" text-anchor="end">Active days</text>',
        f'<line x1="{forest_x(-.570793):.2f}" y1="78" x2="{forest_x(.017134):.2f}" y2="78" stroke="{C_MUTED}" stroke-width="3.6"/><circle cx="{forest_x(-.280488):.2f}" cy="78" r="6.2" fill="{C_PASS}"/>',
        f'<text x="512" y="84" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="14.4" font-weight="700">−0.28 [−.57, +.02]</text>',
        f'<text x="448" y="138" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800" text-anchor="end">Longest gap</text>',
        f'<line x1="{forest_x(-.078171):.2f}" y1="132" x2="{forest_x(.500244):.2f}" y2="132" stroke="{C_MUTED}" stroke-width="3.6"/><circle cx="{forest_x(.221951):.2f}" cy="132" r="6.2" fill="{C_AMBER}"/>',
        f'<text x="546" y="138" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="14.4" font-weight="700">+0.22 [−.08, +.50]</text>',
        f'<text x="448" y="190" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800" text-anchor="end">Hand-in day</text>',
        f'<line x1="{forest_x(timing_row.ci_low):.2f}" y1="184" x2="{forest_x(timing_row.ci_high):.2f}" y2="184" stroke="{C_FAIL}" stroke-width="4.0"/><circle cx="{forest_x(timing_row.fail_minus_pass):.2f}" cy="184" r="6.6" fill="{C_FAIL}"/>',
        f'<text x="574" y="210" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="14.4" font-weight="800" text-anchor="middle">+0.91d [+.37, +1.42]</text>',
    ]
    return save_svg("fig_b3_boundary.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


# ==============================================================================
# PREDICTIVE LINE (LINE B) FIGURES — Exact Slot Aspect Ratios + Large Fonts!
# ==============================================================================
def make_fig_p1_svg() -> str:
    """Companion SVG under Table 2 in B1: Top Interaction Sweep (680 x 244)."""
    w, h = 680, 244
    cands = [
        ("Missing work × longest gap", +0.00731, "#5B0F78", "+0.0073  (95% CI [.003, .013])"),
        ("On-time × active both weeks", +0.00314, "#9CA3AF", "+0.0031  (when added alone)"),
        ("Other 4 tested interactions", +0.00010, "#CBD5E1", "≤ +0.0001 combined above gap term"),
    ]
    zx = 270
    elems = [
        f'<rect x="4" y="4" width="672" height="236" rx="7" fill="#FAF5FF" stroke="#D8B4FE" stroke-width="1.3"/>',
        f'<text x="18" y="34" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="16.6" font-weight="800">Interaction test (mean ΔAP across 5 logistic splits)</text>',
        f'<line x1="{zx}" y1="50" x2="{zx}" y2="192" stroke="{C_INK}" stroke-width="2.0"/>',
    ]
    for i, (lbl, dv, col, note) in enumerate(cands):
        ry = 72 + i * 48.0
        bw = max(5.0, abs(dv) * 22000)
        fw = "800" if i == 0 else "700"
        fc = C_PURPLE_DARK if i == 0 else C_BODY
        elems.append(
            f'<text x="{zx-10}" y="{ry+5}" fill="{fc}" font-family="{FONT_SANS}" font-size="15.0" font-weight="{fw}" text-anchor="end">{esc(lbl)}</text>'
            f'<rect x="{zx:.1f}" y="{ry-12}" width="{bw:.1f}" height="24" rx="4.5" fill="{col}"/>'
            f'<text x="{zx+bw+10:.1f}" y="{ry+5}" fill="{fc}" font-family="{FONT_SANS}" font-size="14.8" font-weight="{fw}">{esc(note)}</text>'
        )
    elems.append(f'<line x1="18" y1="204" x2="662" y2="204" stroke="#E9D5FF" stroke-width="1.1"/>')
    elems.append(f'<text x="340" y="226" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700" text-anchor="middle">One plain-meaning term (missing work × longest gap) captures virtually the entire gain.</text>')
    return save_svg("fig_p1_switch_razor.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig6_xgb_svg(df_ns: pd.DataFrame, df_sc: pd.DataFrame) -> str:
    w, h = 680, 536
    elems = [
        f'<text x="12" y="27" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="17.2" font-weight="800">Fig. 6A · Logistic ○ vs XGBoost ●</text>',
        f'<text x="12" y="50" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700">Teal = no marks · Purple = with marks</text>',
    ]
    px, pw = 58.0, 150.0
    vmin, vmax = 0.650, 0.740

    def sx(v: float) -> float:
        return px + ((v - vmin) / (vmax - vmin)) * pw

    for xv in [0.66, 0.69, 0.72]:
        xx = sx(xv)
        elems.append(
            f'<line x1="{xx:.1f}" y1="62" x2="{xx:.1f}" y2="362" stroke="{C_GRID}" stroke-width="1.2"/>'
            f'<text x="{xx:.1f}" y="382" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700" text-anchor="middle">{xv:.2f}</text>'
        )

    if set(df_ns.seed) != set(df_sc.seed) or df_ns.seed.duplicated().any() or df_sc.seed.duplicated().any():
        raise ValueError("The two model comparisons must contain the same distinct split seeds.")
    for idx, (r_ns, r_sc) in enumerate(zip(df_ns.sort_values("seed").itertuples(), df_sc.sort_values("seed").itertuples())):
        ry = 86 + idx * 60
        elems.append(f'<text x="50" y="{ry+6}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800" text-anchor="end">S{idx+1}</text>')
        x1, x2 = sx(r_ns.baseline_ap), sx(r_ns.xgboost_ap)
        elems.append(
            f'<line x1="{x1:.1f}" y1="{ry-8}" x2="{x2:.1f}" y2="{ry-8}" stroke="{C_PASS}" stroke-width="3.6"/>'
            f'<circle cx="{x1:.1f}" cy="{ry-8}" r="5.3" fill="#FFFFFF" stroke="{C_PASS}" stroke-width="2.5"/>'
            f'<circle cx="{x2:.1f}" cy="{ry-8}" r="5.8" fill="{C_PASS}"/>'
        )
        x3, x4 = sx(r_sc.baseline_ap), sx(r_sc.xgboost_ap)
        elems.append(
            f'<line x1="{x3:.1f}" y1="{ry+10}" x2="{x4:.1f}" y2="{ry+10}" stroke="{C_PURPLE_MID}" stroke-width="3.6"/>'
            f'<circle cx="{x3:.1f}" cy="{ry+10}" r="5.3" fill="#FFFFFF" stroke="{C_PURPLE_MID}" stroke-width="2.5"/>'
            f'<circle cx="{x4:.1f}" cy="{ry+10}" r="5.8" fill="{C_PURPLE_MID}"/>'
            f'<rect x="214" y="{ry-12}" width="118" height="30" rx="5.5" fill="#F8F4FC" stroke="#D8B4FE" stroke-width="1.2"/>'
            f'<text x="273" y="{ry+7}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800" text-anchor="middle">'
            f'<tspan fill="{C_PASS}">+{r_ns.delta_ap:.3f}</tspan><tspan fill="#9CA3AF"> / </tspan><tspan fill="{C_PURPLE_DARK}">+{r_sc.delta_ap:.3f}</tspan></text>'
        )

    elems.append(f'<line x1="342" y1="10" x2="342" y2="384" stroke="#D1D5DB" stroke-width="1.5"/>')
    elems.append(f'<text x="356" y="27" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="17.2" font-weight="800">Fig. 6B · Top XGBoost gain</text>')
    elems.append(f'<text x="356" y="50" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700">Mean normalised gain across 5 splits</text>')

    gains = [
        ("Gap if work missing", "(marks)", 0.247, C_PURPLE_MID),
        ("Post-deadline clicks", "(marks)", 0.130, C_PURPLE_MID),
        ("Post-deadline active days", "(marks)", 0.085, C_PURPLE_MID),
        ("Post-deadline clicks", "(no marks)", 0.258, C_PASS),
        ("Submitted by day 14", "(no marks)", 0.173, C_PASS),
    ]
    for i, (gname, garm, gval, gcol) in enumerate(gains):
        gy = 68 + i * 62.5
        bw = gval * 380
        elems.append(
            f'<text x="356" y="{gy+14}" fill="{C_INK}" font-size="14.6" font-weight="800">'
            f'<tspan font-family="{FONT_SANS}">{esc(gname)}</tspan> '
            f'<tspan font-family="{FONT_SANS}" fill="{C_MUTED}" font-weight="700">{esc(garm)}</tspan></text>'
            f'<rect x="356" y="{gy+22}" width="{bw:.1f}" height="19" rx="4" fill="{gcol}"/>'
            f'<text x="{365+bw:.1f}" y="{gy+37}" fill="{gcol}" font-family="{FONT_SANS}" font-size="15.0" font-weight="800">{gval:.3f}</text>'
        )

    # Bottom Panel Fig. 6C: Direct Two-Model Duel Summary
    elems.append(f'<rect x="8" y="396" width="664" height="132" rx="7" fill="#F8F4FC" stroke="#D8B4FE" stroke-width="1.3"/>')
    elems.append(f'<text x="20" y="422" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="16.0" font-weight="800">Fig. 6C · Five-split mean (Logistic → XGBoost)</text>')
    elems.append(f'<rect x="18" y="432" width="644" height="27" rx="3.5" fill="#E9D5FF"/>')
    elems.append(f'<text x="26" y="450" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800">Setting</text>')
    elems.append(f'<text x="275" y="450" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800" text-anchor="middle">Average precision ↑</text>')
    elems.append(f'<text x="454" y="450" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800" text-anchor="middle">ROC area ↑</text>')
    elems.append(f'<text x="598" y="450" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.2" font-weight="800" text-anchor="middle">Brier ↓</text>')
    def comparison_values(frame, metric, show_delta=True):
        base = frame["baseline_" + metric].mean()
        tree = frame["xgboost_" + metric].mean()
        digits = lambda value: f"{value:.3f}".lstrip("0")
        label = f"{digits(base)} → {digits(tree)}"
        return label + f" (+{tree-base:.3f})" if show_delta else label

    elems.append(f'<rect x="18" y="463" width="644" height="28" rx="3.5" fill="#FFFFFF"/>')
    elems.append(f'<text x="26" y="482" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="14.4" font-weight="800">Without marks</text>')
    elems.append(f'<text x="275" y="482" fill="{C_INK}" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">{comparison_values(df_ns, "ap", True)}</text>')
    elems.append(f'<text x="454" y="482" fill="{C_INK}" font-family="{FONT_SANS}" font-size="14.4" font-weight="700" text-anchor="middle">{comparison_values(df_ns, "roc_auc", True)}</text>')
    elems.append(f'<text x="598" y="482" fill="{C_PASS}" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">{comparison_values(df_ns, "brier", False)}</text>')

    elems.append(f'<rect x="18" y="494" width="644" height="28" rx="3.5" fill="#FFFFFF"/>')
    elems.append(f'<text x="26" y="513" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.4" font-weight="800">With marks (retro.)</text>')
    elems.append(f'<text x="275" y="513" fill="{C_INK}" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">{comparison_values(df_sc, "ap", True)}</text>')
    elems.append(f'<text x="454" y="513" fill="{C_INK}" font-family="{FONT_SANS}" font-size="14.4" font-weight="700" text-anchor="middle">{comparison_values(df_sc, "roc_auc", True)}</text>')
    elems.append(f'<text x="598" y="513" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="14.6" font-weight="800" text-anchor="middle">{comparison_values(df_sc, "brier", False)}</text>')

    return save_svg("fig6_xgb_dumbbell_gain.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig7_lomo_svg(df_m8: pd.DataFrame) -> str:
    w, h = 350, 556
    m2 = df_m8[(df_m8["model"] == "M2") & (df_m8["permutation"] == 0)].set_index("split")
    folds = [
        ("main_test", "Main"),
        ("temporal", "13→14"),
        ("lomo_AAA", "AAA"),
        ("lomo_BBB", "BBB"),
        ("lomo_CCC", "CCC"),
        ("lomo_DDD", "DDD"),
        ("lomo_EEE", "EEE"),
        ("lomo_FFF", "FFF"),
    ]
    elems = [
        f'<text x="8" y="25" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="16.6" font-weight="800">Fig. 7A · Cross-cohort AP</text>',
        f'<rect x="60" y="36" width="13" height="13" rx="2.5" fill="#CBD5E1"/><text x="78" y="47" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700">Base rate</text>',
        f'<rect x="156" y="36" width="13" height="13" rx="2.5" fill="{C_PURPLE_MID}"/><text x="174" y="47" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="13.2" font-weight="800">AP lift</text>',
    ]
    bx0, bw_max = 62, 170
    for i, (sk, slbl) in enumerate(folds):
        r = m2.loc[sk]
        ns = float(r["no_skill_pr_auc"])
        ap = float(r["average_precision"])
        lift = ap - ns
        ry = 60 + i * 41.0
        w_ns = ns * bw_max
        w_lf = lift * bw_max
        elems.append(
            f'<text x="56" y="{ry+18}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="14.0" font-weight="800" text-anchor="end">{esc(slbl)}</text>'
            f'<rect x="{bx0}" y="{ry+2}" width="{w_ns:.1f}" height="23" rx="3.5" fill="#CBD5E1"/>'
            f'<rect x="{bx0+w_ns:.1f}" y="{ry+2}" width="{w_lf:.1f}" height="23" rx="3.5" fill="{C_PURPLE_MID}"/>'
            f'<text x="{bx0+w_ns+w_lf+5:.1f}" y="{ry+18}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">{ap:.2f} <tspan fill="{C_PASS}">(+{lift:.2f})</tspan></text>'
        )

    elems.append(f'<rect x="8" y="394" width="334" height="154" rx="6.5" fill="#FAF5FF" stroke="#E9D5FF" stroke-width="1.2"/>')
    elems.append(f'<text x="16" y="419" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="15.6" font-weight="800">Fig. 7B · 3,944-holdout AP</text>')
    bars = [
        ("Daily net", 0.547, "#9CA3AF", ".547"),
        ("Clicks + sub.", 0.654, "#A78BFA", ".654"),
        ("Day-14 summary", 0.661, C_PURPLE_DARK, ".661"),
        ("+ Resource types", 0.661, "#9CA3AF", ".661"),
    ]
    for i, (bl, bv, bc, bt) in enumerate(bars):
        by = 432 + i * 29.0
        bw = bv * 190
        elems.append(
            f'<text x="134" y="{by+16}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.4" font-weight="800" text-anchor="end">{esc(bl)}</text>'
            f'<rect x="140" y="{by+1}" width="{bw:.1f}" height="20" rx="3.5" fill="{bc}"/>'
            f'<text x="{146+bw:.1f}" y="{by+16}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="13.6" font-weight="800">{esc(bt)}</text>'
        )
    return save_svg("fig7_lomo_transfer.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


def make_fig8_triage_svg(df_cap: pd.DataFrame) -> str:
    w, h = 350, 556
    sub = df_cap[df_cap["alert_fraction"] <= 0.30].copy()
    lx0, ly0, lw, lh = 48, 80, 286, 224

    def cx(frac: float) -> float:
        return lx0 + (frac / 0.32) * lw

    def cy(val: float) -> float:
        return ly0 + lh - val * lh

    C_PREC = C_PURPLE_DARK
    C_PREC_SOFT = "#EDE0F3"
    C_RECALL = "#D9A441"
    hero = [r for r in sub.itertuples() if round(r.alert_fraction, 4) in (0.01, 0.05, 0.10, 0.20, 0.30)]
    hero_frac = {round(r.alert_fraction, 4): r for r in hero}

    elems = [
        f'<text x="8" y="25" fill="{C_PURPLE_DARK}" font-family="{FONT_SANS}" font-size="16.6" font-weight="800">Fig. 8 · Tutor outreach list</text>',
        f'<circle cx="16" cy="48" r="5.6" fill="{C_PREC}"/><text x="27" y="53" fill="{C_PREC}" font-family="{FONT_SANS}" font-size="13.2" font-weight="800">Precision (fail %)</text>',
        f'<line x1="186" y1="48" x2="206" y2="48" stroke="{C_RECALL}" stroke-width="2.5" stroke-dasharray="4,3"/><rect x="193" y="44.5" width="7" height="7" rx="1.2" fill="{C_RECALL}"/><text x="212" y="53" fill="#9A6B12" font-family="{FONT_SANS}" font-size="12.6" font-weight="800">Recall (reached)</text>',
    ]
    for yv in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = cy(yv)
        elems.append(
            f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1.2"/>'
            f'<text x="{lx0-6}" y="{yy+4.5:.1f}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="13.0" font-weight="700" text-anchor="end">{int(yv*100)}%</text>'
        )

    p_pts = " ".join(f"{cx(r.alert_fraction):.1f},{cy(r.precision):.1f}" for r in sub.itertuples())
    r_pts = " ".join(f"{cx(r.alert_fraction):.1f},{cy(r.recall):.1f}" for r in sub.itertuples())
    area = f"{cx(list(sub.alert_fraction)[0]):.1f},{ly0+lh:.1f} " + p_pts + f" {cx(list(sub.alert_fraction)[-1]):.1f},{ly0+lh:.1f}"
    elems.append(f'<polygon points="{area}" fill="{C_PREC_SOFT}" fill-opacity="0.72" stroke="none"/>')

    elems.append(f'<line x1="{lx0}" y1="{cy(0.3078):.1f}" x2="{lx0+lw}" y2="{cy(0.3078):.1f}" stroke="{C_FAIL}" stroke-width="1.8" stroke-dasharray="5,3"/>')
    elems.append(f'<text x="{lx0+lw-4}" y="{cy(0.3078)+16:.1f}" fill="{C_FAIL}" font-family="{FONT_SANS}" font-size="12.4" font-weight="800" text-anchor="end">Base rate 30.8%</text>')

    elems.append(f'<polyline points="{r_pts}" fill="none" stroke="{C_RECALL}" stroke-width="2.5" stroke-dasharray="5,3"/>')
    for r in sub.itertuples():
        elems.append(f'<rect x="{cx(r.alert_fraction)-3:.1f}" y="{cy(r.recall)-3:.1f}" width="6" height="6" rx="1.2" fill="{C_RECALL}"/>')

    elems.append(f'<polyline points="{p_pts}" fill="none" stroke="{C_PREC}" stroke-width="5.0" stroke-linecap="round" stroke-linejoin="round"/>')
    for r in sub.itertuples():
        elems.append(f'<circle cx="{cx(r.alert_fraction):.1f}" cy="{cy(r.precision):.1f}" r="5.0" fill="{C_PREC}" stroke="#FFFFFF" stroke-width="1.2"/>')

    val_specs = [
        (0.01, -3.0, -12.5, "middle", C_PREC),
        (0.05,  8.5, -14.0, "start",  C_FAIL),
        (0.10,  6.5, -11.0, "start",  C_PREC),
        (0.20,  5.5, -11.0, "start",  C_PREC),
        (0.30,  2.0, -11.5, "end",    C_PREC),
    ]
    for fv, dx, dy, anchor, col in val_specs:
        r = hero_frac[round(fv, 4)]
        elems.append(
            f'<text x="{cx(fv)+dx:.1f}" y="{cy(r.precision)+dy:.1f}" fill="{col}" '
            f'font-family="{FONT_SANS}" font-size="12.2" font-weight="800" text-anchor="{anchor}">{r.precision*100:.1f}%</text>'
        )

    for fv in [0.01, 0.05, 0.10, 0.20, 0.30]:
        elems.append(f'<text x="{cx(fv):.1f}" y="{ly0+lh+20}" fill="{C_BODY}" font-family="{FONT_SANS}" font-size="13.0" font-weight="700" text-anchor="middle">{int(fv*100)}%</text>')
    elems.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+40}" fill="{C_MUTED}" font-family="{FONT_SANS}" font-size="12.6" font-weight="700" text-anchor="middle">Share of holdout flagged for contact</text>')

    # Highlight 5% operating point inside open central pocket (x=54..218, y=160..189).
    x5, y5 = cx(0.05), cy(hero_frac[0.05].precision)
    elems.append(f'<circle cx="{x5:.1f}" cy="{y5:.1f}" r="8.6" fill="none" stroke="{C_FAIL}" stroke-width="2.6"/>')
    elems.append(f'<line x1="{x5+2.2:.1f}" y1="{y5+8.8:.1f}" x2="118" y2="160" stroke="{C_FAIL}" stroke-width="1.9"/>')
    elems.append(f'<rect x="54" y="160" width="166" height="28" rx="5.5" fill="#FFFFFF" stroke="{C_FAIL}" stroke-width="1.8"/>')
    elems.append(f'<text x="137" y="179" fill="{C_PREC}" font-family="{FONT_SANS}" font-size="12.2" font-weight="800" text-anchor="middle">Top 5%: 96.4% P (190/197)</text>')
    elems.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{C_BODY}" stroke-width="1.4"/>')

    # Crisp Precision definition + 4 large-font shortlist rows
    elems.append(f'<rect x="8" y="356" width="334" height="33" rx="5.5" fill="#F3EAF9" stroke="{C_PURPLE_MID}" stroke-width="1.1"/>')
    elems.append(f'<text x="175" y="377" fill="{C_PREC}" font-family="{FONT_SANS}" font-size="12.6" font-weight="800" text-anchor="middle">Precision = true failures among flagged (~3× base)</text>')

    tiers = [
        ("Top 1% (39)", "97.4% P · 3.1% R (38 fail)", "#F3E8FF", C_PURPLE_MID),
        ("Top 5% (197)", "96.4% P · 15.7% R (190 fail)", "#DCFCE7", C_PASS),
        ("Top 10% (394)", "86.5% P · 28.1% R (341 fail)", "#F3E8FF", C_PURPLE_MID),
        ("Fail + withdr.", "Separate test · AP 0.755", "#ECFEFF", C_PASS),
    ]
    for i, (tl, tv, tbg, tbar) in enumerate(tiers):
        ty = 399 + i * 38
        elems.append(
            f'<rect x="8" y="{ty}" width="334" height="32" rx="5" fill="{tbg}" stroke="#CBD5E1" stroke-width="1"/>'
            f'<rect x="8" y="{ty}" width="4.8" height="32" rx="2" fill="{tbar}"/>'
            f'<text x="18" y="{ty+21}" fill="{C_INK}" font-family="{FONT_SANS}" font-size="12.4" font-weight="800">{esc(tl)}</text>'
            f'<text x="335" y="{ty+21}" fill="{C_PREC}" font-family="{FONT_SANS}" font-size="12.2" font-weight="800" text-anchor="end">{esc(tv)}</text>'
        )
    return save_svg("fig8_tutor_triage.svg", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" height="100%">{"".join(elems)}</svg>')


# ==============================================================================
# Build Publication-Grade Parallel Two-Line HKUST(GZ) Poster HTML
# ==============================================================================
def build_html() -> Path:
    calendar = pd.read_csv(DATA_DIR / "t02_presentations.csv")
    if len(calendar) != 19 or calendar.duplicated(["code_module", "code_presentation"]).any():
        raise ValueError("Expected one timetable for each of the 19 eligible course offerings.")
    elapsed_pct = 100 * calendar.cutoff_day / calendar.module_length
    window_pct = 100 * 28 / calendar.module_length
    df_dp = pd.read_csv(DATA_DIR / "t03_daily_profile.csv")
    df_pres = pd.read_csv(DATA_DIR / "t06_presentation_effects.csv")
    df_ns = pd.read_csv(DATA_DIR / "xgb_noscore_metrics.csv")
    df_sc = pd.read_csv(DATA_DIR / "xgb_score_metrics.csv")
    df_m8 = pd.read_csv(DATA_DIR / "t08_model_metrics.csv")
    df_cap = pd.read_csv(DATA_DIR / "e7_capacity_curve.csv")
    composite = pd.read_csv(DATA_DIR / "t11_x_at_risk_warning.csv").set_index("model").loc["M2"]

    crest_b64 = base64.b64encode((ASSETS_DIR / "hkust_gz_crest_inner.png").read_bytes()).decode("ascii")
    banner_b64 = base64.b64encode((ASSETS_DIR / "header_gradient.png").read_bytes()).decode("ascii")
    arch_svg = make_campus_arch_svg()

    intro_timeline = make_intro_timeline_svg()
    cohort_donut = make_cohort_donut_svg()
    branch_arrow = make_branch_arrow_svg()
    fig1_clu = make_fig1b_clusters_svg()
    lineb_ladder = make_lineb_ladder_svg()
    step_chev = make_step_chevron_svg()

    fig2 = make_fig2_daily_svg(df_dp)
    fig3 = make_fig3_contrasts_svg()
    fig4 = make_fig4_submission_svg()
    fig5 = make_fig5_cohorts_svg(df_pres)
    fig_b3 = make_fig_b3_svg()
    fig_p1 = make_fig_p1_svg()
    fig6 = make_fig6_xgb_svg(df_ns, df_sc)
    fig7 = make_fig7_lomo_svg(df_m8)
    fig8 = make_fig8_triage_svg(df_cap)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Early Warning Models for Course Failure and Behavioural Patterns at Similar Click Counts — Group 09</title>
<style>
  @page {{
    size: 800mm 1000mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #27272A;
    color: {C_INK};
    font-family: {FONT_SANS};
    font-variant-numeric: tabular-nums;
  }}
  @media print {{
    html, body {{
      width: 800mm;
      height: 1000mm;
      overflow: hidden;
      background: #FFFFFF;
    }}
  }}
  @media screen {{
    html, body {{
      min-height: 100vh;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      padding: 24px;
      overflow: auto;
    }}
    .poster {{
      zoom: 0.28;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.45);
    }}
  }}

  .poster {{
    position: relative;
    width: 800mm;
    height: 1000mm;
    padding: 9.5mm 12mm 8.5mm 12mm;
    background: #FFFFFF;
    display: flex;
    flex-direction: column;
    gap: 3.5mm;
    overflow: hidden;
  }}

  .watermark {{
    position: absolute;
    left: -105mm;
    top: 96mm;
    width: 380mm;
    height: 380mm;
    border-radius: 50%;
    border: 8.5mm solid rgba(71, 93, 113, 0.045);
    pointer-events: none;
    z-index: 0;
  }}
  .watermark::before {{
    content: "";
    position: absolute;
    inset: 32mm;
    border-radius: 50%;
    border: 2mm solid rgba(71, 93, 113, 0.045);
  }}

  .z-content {{ position: relative; z-index: 1; }}
  sub {{ font-size: 0.72em; line-height: 0; vertical-align: -0.18em; }}
  code.id-code {{
    font-family: {FONT_MONO};
    font-size: 0.88em;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.055);
    color: #334155;
    padding: 0.15mm 1.1mm;
    border-radius: 0.9mm;
  }}
  .n-teal {{ font-weight: 800; color: {C_TEAL_DARK}; }}
  .n-purp {{ font-weight: 800; color: {C_PURPLE_DARK}; }}
  .n-fail {{ font-weight: 800; color: #B91C1C; }}
  .n-ink  {{ font-weight: 700; color: {C_INK}; }}

  /* ---------------- 1. OFFICIAL HKUST(GZ) TOP BANNER (47mm) ---------------- */
  .top-banner-wrap {{
    height: 47mm;
    flex: 0 0 47mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .top-banner {{
    height: 43.2mm;
    background: linear-gradient(90deg, #26374A 0%, #304256 25%, #394D61 50%, #455A6F 75%, #52687E 100%);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 12mm 0 8mm;
    position: relative;
    overflow: hidden;
  }}
  .brand-left {{ display: flex; align-items: center; gap: 7.5mm; z-index: 2; }}
  .crest-circle {{
    width: 36.5mm;
    height: 36.5mm;
    border-radius: 50%;
    background: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 1mm 3.5mm rgba(0, 0, 0, 0.14);
  }}
  .crest-circle img {{ height: 29.8mm; width: auto; display: block; }}
  .uni-title {{ font-family: {FONT_SERIF}; font-size: 47pt; font-weight: 700; color: #FFFFFF; line-height: 1.04; }}
  .uni-sub {{ font-family: {FONT_SERIF}; font-size: 20.5pt; color: #E6EEF4; margin-top: 1mm; }}
  .arch-art {{ position: absolute; right: 18mm; bottom: 0; width: 170mm; height: 42mm; pointer-events: none; }}
  .silver-bar {{ height: 2.8mm; background: #C9C9C9; }}

  /* ---------------- 2. TITLE, SUBTITLE, AUTHORS & GROUP (63mm) ---------------- */
  .title-zone {{
    height: 63mm;
    flex: 0 0 63mm;
    display: grid;
    grid-template-columns: 1fr 168mm;
    align-items: center;
    gap: 6.5mm;
    padding: 0 2mm;
  }}
  .title-center {{ text-align: center; }}
  .poster-title {{
    font-family: {FONT_SANS};
    font-size: 46pt;
    font-weight: 800;
    line-height: 1.06;
    color: #1F2937;
    letter-spacing: -0.015em;
  }}
  .poster-title .t-teal {{ color: {C_PASS}; }}
  .poster-title .t-purp {{ color: {C_PURPLE_DARK}; }}
  .poster-sub {{
    margin-top: 1.5mm;
    font-family: {FONT_SERIF};
    font-style: italic;
    font-size: 18pt;
    color: #374151;
  }}
  .authors {{ margin-top: 1.8mm; font-family: {FONT_SERIF}; font-size: 20.5pt; color: #4B5563; }}
  .authors strong {{ color: #1F2937; }}
  .course-box {{ text-align: center; border-left: 0.6mm solid #ACBCC9; padding-left: 5.5mm; }}
  .course-line {{ font-family: {FONT_SERIF}; font-size: 28pt; color: #444444; line-height: 1.15; }}
  .group-num {{ margin-top: 1.2mm; font-family: {FONT_SERIF}; font-size: 46pt; font-weight: 700; color: {C_PURPLE_DARK}; line-height: 1.04; }}

  /* ---------------- 3. INTEGRATED TWO-LINE KPI RIBBON (36.5mm, 5 BOXES) ---------------- */
  .kpi-ribbon {{
    height: 36.5mm;
    flex: 0 0 36.5mm;
    display: grid;
    grid-template-columns: 0.90fr 1.02fr 1.04fr 1.04fr 1.04fr;
    gap: 3.2mm;
  }}
  .kpi-box {{
    border-radius: 2.6mm;
    padding: 2.2mm 2.9mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 0.44mm solid #C5D0D9;
    background: #F4F7FA;
    border-left: 1.8mm solid #304A60;
  }}
  .kpi-box.k-warn {{
    background: #FFFBEB;
    border-color: #F3D192;
    border-left: 1.8mm solid #D97706;
  }}
  .kpi-box.k-line1 {{ background: {C_TEAL_BG}; border-color: {C_TEAL_BORDER}; border-left-color: {C_PASS}; }}
  .kpi-box.k-line2 {{ background: {C_PURPLE_BG}; border-color: {C_PURPLE_BORDER}; border-left-color: {C_PURPLE_DARK}; }}
  .kpi-box.k-both {{
    background: linear-gradient(90deg, #ECFEFF 0%, #FAF5FF 100%);
    border-color: #B89FD0;
    border-left: 1.8mm solid {C_PASS};
    border-right: 1.8mm solid {C_PURPLE_DARK};
  }}
  .kpi-tag {{ font-family: {FONT_SANS}; font-size: 11.6pt; font-weight: 800; letter-spacing: 0.03em; text-transform: uppercase; color: #304A60; }}
  .kpi-box.k-warn .kpi-tag {{ color: #9A5A08; }}
  .kpi-box.k-line1 .kpi-tag {{ color: {C_TEAL_DARK}; }}
  .kpi-box.k-line2 .kpi-tag, .kpi-box.k-both .kpi-tag {{ color: {C_PURPLE_DARK}; }}
  .kpi-val {{ font-family: {FONT_SANS}; font-size: 21.8pt; font-weight: 800; color: {C_INK}; line-height: 1.04; }}
  .kpi-box.k-warn .kpi-val {{ color: #B45309; }}
  .kpi-box.k-line1 .kpi-val {{ color: {C_PASS}; }}
  .kpi-box.k-line2 .kpi-val, .kpi-box.k-both .kpi-val {{ color: {C_PURPLE_DARK}; }}
  .kpi-sub {{ font-family: {FONT_SANS}; font-size: 12.8pt; color: {C_BODY}; line-height: 1.18; }}

  /* ---------------- 4. MAIN TWO-COLUMN TEMPLATE BODY (791.5mm) ---------------- */
  .body-grid {{
    height: 791.5mm;
    flex: 0 0 791.5mm;
    display: grid;
    grid-template-columns: 252mm 1fr;
    gap: 8mm;
    position: relative;
  }}
  .body-grid::before {{
    content: "";
    position: absolute;
    left: 256mm;
    top: 0;
    bottom: 0;
    width: 0.55mm;
    background: #C4B0D4;
  }}

  .left-col {{
    height: 791.5mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 2.4mm;
  }}
  .right-col {{
    height: 791.5mm;
    display: flex;
    flex-direction: column;
    gap: 2.5mm;
  }}

  .sec-banner {{
    height: 14.4mm;
    flex: 0 0 14.4mm;
    background: linear-gradient(90deg, #2A3E51 0%, #405A70 58%, #566C80 100%);
    color: #FFFFFF;
    font-family: {FONT_SANS};
    font-size: 25.5pt;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 1.4mm;
  }}

  /* ---------------- LEFT COLUMN: GRAPHIC-FIRST VISUAL PIPELINE ---------------- */
  .left-sec {{ display: flex; flex-direction: column; gap: 2.0mm; min-height: 0; }}
  .intro-conc-card {{
    background: #EAF1F5;
    border: 0.42mm solid #A9BDCA;
    border-radius: 2.8mm;
    padding: 3.6mm 3.8mm;
    display: flex;
    flex-direction: column;
    gap: 2.5mm;
  }}
  .clean-bullets {{ list-style: none; display: flex; flex-direction: column; gap: 2.2mm; }}
  .clean-bullets li {{
    position: relative;
    padding-left: 4.8mm;
    font-family: {FONT_SANS};
    font-size: 16.4pt;
    line-height: 1.32;
    color: {C_INK};
  }}
  .clean-bullets li::before {{
    content: "•";
    position: absolute;
    left: 0.2mm;
    top: -0.1mm;
    color: {C_PURPLE_MID};
    font-weight: 900;
    font-size: 18pt;
  }}

  /* Methods Pipeline Modules */
  .methods-stack {{
    flex: 1 1 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0;
  }}
  .m-chev {{
    height: 3.5mm;
    flex: 0 0 3.5mm;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .m-card {{
    background: #FFFFFF;
    border: 0.44mm solid #D8CEE8;
    border-radius: 2.8mm;
    padding: 3.3mm 3.6mm;
    display: flex;
    flex-direction: column;
    gap: 2.1mm;
  }}
  .m-hdr {{
    display: flex;
    align-items: center;
    gap: 2.2mm;
    font-family: {FONT_SANS};
    font-size: 16.8pt;
    font-weight: 800;
    color: {C_PURPLE_DARK};
    line-height: 1.15;
  }}
  .m-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 7.0mm;
    height: 7.0mm;
    border-radius: 1.4mm;
    background: {C_PURPLE_DARK};
    color: #FFFFFF;
    font-size: 14.2pt;
    font-weight: 800;
    flex: 0 0 auto;
  }}
  .m-num.teal {{ background: {C_PASS}; }}

  /* Donut + Legend Grid inside Module [1] */
  .donut-row {{
    display: grid;
    grid-template-columns: 67mm 1fr;
    align-items: center;
    gap: 3.2mm;
  }}
  .donut-legend {{
    display: flex;
    flex-direction: column;
    gap: 1.8mm;
    font-family: {FONT_SANS};
    font-size: 15.0pt;
    line-height: 1.29;
    color: {C_INK};
  }}
  .dot {{
    display: inline-block;
    width: 3.4mm;
    height: 3.4mm;
    border-radius: 50%;
    vertical-align: middle;
    margin-right: 1.0mm;
  }}

  /* Solid-Header Co-Equal Two-Line Overview Cards */
  .overview-two-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3.2mm;
  }}
  .ov-card {{
    border-radius: 2.8mm;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .ov-card.ov-a {{
    background: #F4FCFB;
    border: 0.52mm solid {C_PASS};
  }}
  .ov-card.ov-b {{
    background: #FAF6FD;
    border: 0.52mm solid {C_PURPLE_DARK};
  }}
  .ov-top {{
    padding: 2.5mm 2.2mm;
    text-align: center;
    font-family: {FONT_SANS};
    font-size: 14.2pt;
    font-weight: 800;
    letter-spacing: 0.015em;
    color: #FFFFFF;
  }}
  .ov-card.ov-a .ov-top {{ background: {C_PASS}; }}
  .ov-card.ov-b .ov-top {{ background: {C_PURPLE_DARK}; }}
  .ov-body {{
    padding: 3.0mm 3.0mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 2.3mm;
    flex: 1 1 0;
  }}
  .ov-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 1.9mm;
  }}
  .ov-list li {{
    position: relative;
    padding-left: 3.9mm;
    font-family: {FONT_SANS};
    font-size: 14.5pt;
    line-height: 1.29;
    color: {C_INK};
  }}
  .ov-list li::before {{
    content: "•";
    position: absolute;
    left: 0;
    top: 0;
    font-weight: 800;
  }}
  .ov-card.ov-a .ov-list li::before {{ color: {C_PASS}; }}
  .ov-card.ov-b .ov-list li::before {{ color: {C_PURPLE_DARK}; }}
  .ov-role {{
    border-radius: 1.8mm;
    padding: 2.1mm 1.8mm;
    text-align: center;
    font-family: {FONT_SANS};
    font-size: 13.6pt;
    line-height: 1.25;
    font-weight: 800;
  }}
  .ov-card.ov-a .ov-role {{ background: #D5F6F0; color: {C_TEAL_DARK}; }}
  .ov-card.ov-b .ov-role {{ background: #EDE2F8; color: {C_PURPLE_DARK}; }}

  .rule-strip {{
    background: #F8FAFC;
    border: 0.38mm solid #CBD5E1;
    border-radius: 1.8mm;
    padding: 2.1mm 2.4mm;
    text-align: center;
    font-family: {FONT_SANS};
    font-size: 14.2pt;
    font-weight: 700;
    color: {C_INK};
  }}

  /* Module [2]: Orthogonal Decomposition 4-Block Grid with Bold Count Badges */
  .formula-banner {{
    background: linear-gradient(90deg, #F5F0FA 0%, #ECFEFF 100%);
    border: 0.38mm solid #C4B5FD;
    border-radius: 1.8mm;
    padding: 2.0mm 2.6mm;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: {FONT_SANS};
    font-size: 14.4pt;
    font-weight: 700;
    color: {C_INK};
  }}
  .feat-grid-v2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 2.5mm;
  }}
  .feat-card-v2 {{
    background: #F8FAFC;
    border: 0.38mm solid #E2E8F0;
    border-radius: 1.8mm;
    padding: 2.9mm 2.8mm;
    display: flex;
    flex-direction: column;
    gap: 1.4mm;
  }}
  .fc-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: {FONT_SANS};
    font-size: 15.2pt;
    font-weight: 800;
  }}
  .fc-cnt {{
    font-size: 12.6pt;
    font-weight: 800;
    padding: 0.35mm 1.9mm;
    border-radius: 999px;
    color: #FFFFFF;
  }}
  .fc-desc {{
    font-family: {FONT_SANS};
    font-size: 14.2pt;
    line-height: 1.28;
    color: {C_BODY};
  }}

  /* Module [5]: Crisp Case A–D Mechanistic Matrix with Profile Color Highlighting */
  .case-tbl-v2 {{
    width: 100%;
    border-collapse: collapse;
    font-family: {FONT_SANS};
    font-size: 12.8pt;
  }}
  .case-tbl-v2 th {{
    background: #DFE8EE;
    color: #2F465A;
    font-weight: 800;
    font-size: 12.0pt;
    padding: 2.0mm 0.8mm;
    text-align: center;
    border: 0.3mm solid #FFFFFF;
    white-space: nowrap;
  }}
  .case-tbl-v2 td {{
    padding: 2.1mm 0.8mm;
    border: 0.3mm solid #FFFFFF;
    background: #F8FAFC;
    text-align: center;
    color: {C_INK};
    white-space: nowrap;
  }}
  .case-tbl-v2 td.c-left {{
    text-align: left;
    font-weight: 700;
    padding-left: 1.3mm;
    padding-right: 0.8mm;
  }}
  .case-tbl-v2 tr.prof-a td {{ background: #F0FDFA; }}
  .case-tbl-v2 tr.prof-a td.c-left {{ border-left: 1.3mm solid {C_PASS}; color: {C_TEAL_DARK}; }}
  .case-tbl-v2 tr.prof-b td {{ background: #FEF2F2; }}
  .case-tbl-v2 tr.prof-b td.c-left {{ border-left: 1.3mm solid {C_FAIL}; color: #991B1B; }}
  .case-tbl-v2 tr.prof-c td {{ background: #FAF5FF; }}
  .case-tbl-v2 tr.prof-c td.c-left {{ border-left: 1.3mm solid {C_PURPLE_MID}; color: {C_PURPLE_DARK}; }}
  .case-tbl-v2 tr.prof-d td {{ background: #FFFBEB; }}
  .case-tbl-v2 tr.prof-d td.c-left {{ border-left: 1.3mm solid #D97706; color: #92400E; }}
  .p-tag {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 5.0mm;
    height: 5.0mm;
    border-radius: 1.0mm;
    color: #FFFFFF;
    font-size: 11.2pt;
    font-weight: 800;
    margin-right: 1.0mm;
    vertical-align: middle;
  }}
  .r-pill {{
    display: inline-block;
    padding: 0.4mm 1.5mm;
    border-radius: 1.1mm;
    font-size: 11.6pt;
    font-weight: 800;
    white-space: nowrap;
  }}

  /* ---------------- RIGHT COLUMN: CO-EQUAL PARALLEL TWO-LINE ARCHITECTURE ---------------- */
  .fork-banner {{
    height: 14.0mm;
    flex: 0 0 14.0mm;
    background: linear-gradient(90deg, #E6FFFA 0%, #F5F3FF 50%, #F3E8FF 100%);
    border: 0.45mm solid #C4B0D4;
    border-radius: 2.2mm;
    padding: 0 3.6mm;
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 3mm;
    font-family: {FONT_SANS};
    font-size: 14.0pt;
    font-weight: 700;
  }}

  .parallel-grid {{
    flex: 1 1 0;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4.2mm;
  }}

  .line-col {{
    border-radius: 3.2mm;
    padding: 2.5mm 2.8mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 2.1mm;
    min-height: 0;
  }}
  .line-behav {{
    background: {C_TEAL_BG};
    border: 0.55mm solid {C_TEAL_BORDER};
    border-top: 2.6mm solid {C_PASS};
  }}
  .line-pred {{
    background: {C_PURPLE_BG};
    border: 0.55mm solid {C_PURPLE_BORDER};
    border-top: 2.6mm solid {C_PURPLE_DARK};
  }}

  .line-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 1.1mm;
    border-bottom: 0.4mm solid rgba(0, 0, 0, 0.1);
    flex: 0 0 auto;
  }}
  .line-title {{ font-family: {FONT_SANS}; font-size: 18.8pt; font-weight: 800; letter-spacing: -0.01em; }}
  .line-behav .line-title {{ color: {C_TEAL_DARK}; }}
  .line-pred .line-title {{ color: {C_PURPLE_DARK}; }}
  .line-badge {{
    font-family: {FONT_SANS};
    font-size: 12.6pt;
    font-weight: 800;
    color: #FFFFFF;
    padding: 0.8mm 2.7mm;
    border-radius: 999px;
  }}
  .line-behav .line-badge {{ background: {C_PASS}; }}
  .line-pred .line-badge {{ background: {C_PURPLE_DARK}; }}

  .ev-card {{
    background: #FFFFFF;
    border: 0.35mm solid #E5E7EB;
    border-radius: 2.3mm;
    padding: 2.0mm 2.2mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 1.5mm;
    min-height: 0;
  }}
  .ev-head {{
    font-family: {FONT_SANS};
    font-size: 16.2pt;
    font-weight: 800;
    padding-bottom: 0.7mm;
    border-bottom: 0.3mm solid #F1F5F9;
    flex: 0 0 auto;
  }}
  .line-behav .ev-head {{ color: {C_TEAL_DARK}; }}
  .line-pred .ev-head {{ color: {C_PURPLE_DARK}; }}

  .svg-pair {{
    flex: 1 1 0;
    min-height: 0;
    display: grid;
    gap: 1.8mm;
  }}
  .svg-slot {{
    min-height: 0;
    background: #FCFCFD;
    border: 0.25mm solid #F1F5F9;
    border-radius: 1.6mm;
    padding: 0.4mm;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .svg-slot svg {{ width: 100%; height: 100%; display: block; }}

  .why-box {{
    border-radius: 1.6mm;
    padding: 2.0mm 2.4mm;
    font-family: {FONT_SANS};
    font-size: 15.4pt;
    line-height: 1.29;
    color: {C_INK};
    flex: 0 0 auto;
  }}
  .line-behav .why-box {{ background: #F0FDFA; border-left: 1.4mm solid {C_PASS}; }}
  .line-pred .why-box {{ background: #FAF5FF; border-left: 1.4mm solid {C_PURPLE_MID}; }}

  /* Tight Academic Tables (Larger Tabular Sans) */
  table.clean-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-family: {FONT_SANS};
    font-size: 13.8pt;
    flex: 0 0 auto;
  }}
  table.clean-tbl th {{
    background: #E9D8F4;
    color: {C_PURPLE_DARK};
    font-weight: 800;
    padding: 1.85mm 1.0mm;
    border: 0.3mm solid #FFFFFF;
    text-align: center;
  }}
  .line-behav table.clean-tbl th {{ background: #CCFBF1; color: {C_TEAL_DARK}; }}
  table.clean-tbl td {{
    padding: 1.85mm 1.0mm;
    border: 0.3mm solid #FFFFFF;
    background: #F8FAFC;
    color: {C_INK};
    text-align: center;
  }}
  table.clean-tbl td.row-lbl {{ text-align: left; font-weight: 700; background: #F1F5F9; padding-left: 1.5mm; }}
  table.clean-tbl td.cell-pass {{ background: #D1FAE5; color: #065F46; font-weight: 800; }}
  table.clean-tbl td.cell-warn {{ background: #FEF3C7; color: #92400E; font-weight: 800; }}
  table.clean-tbl td.cell-purp {{ background: #E9D5FF; color: #4C1D95; font-weight: 800; }}

  /* Bottom Full-Width Two-Line Convergence Bar (45.5mm — Larger Readable Pills) */
  .converge-bar {{
    height: 45.5mm;
    flex: 0 0 45.5mm;
    background: #EFF4F7;
    border: 0.55mm solid #ADBFCC;
    border-radius: 2.8mm;
    padding: 1.9mm 3mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .converge-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: {FONT_SANS};
    font-size: 14.6pt;
    font-weight: 800;
    color: {C_PURPLE_DARK};
    border-bottom: 0.35mm solid rgba(91, 15, 120, 0.16);
    padding-bottom: 0.7mm;
  }}
  .converge-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1.06fr;
    gap: 2.4mm;
    flex: 1 1 0;
    padding-top: 1mm;
  }}
  .conv-card {{
    background: #FFFFFF;
    border: 0.3mm solid #E5E7EB;
    border-radius: 1.6mm;
    padding: 1.6mm 2.2mm;
    font-family: {FONT_SANS};
    font-size: 13.6pt;
    line-height: 1.25;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .conv-pill {{
    display: inline-block;
    border-radius: 1.2mm;
    padding: 0.5mm 1.8mm;
    font-family: {FONT_SANS};
    font-size: 12.2pt;
    font-weight: 800;
    letter-spacing: 0.01em;
  }}

  /* ---------------- 5. REFERENCE FOOTER (30mm) ---------------- */
  .footer-wrap {{
    height: 30mm;
    flex: 0 0 30mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .ref-row {{
    display: grid;
    grid-template-columns: 94mm 1fr;
    gap: 5mm;
    align-items: center;
    padding-top: 1mm;
    border-top: 0.4mm solid #E5E7EB;
  }}
  .ref-badge {{
    height: 19.5mm;
    background: linear-gradient(90deg, #2A3E51 0%, #566C80 100%);
    color: #FFFFFF;
    font-family: {FONT_SANS};
    font-size: 24pt;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 1.2mm;
  }}
  .ref-list {{ font-family: {FONT_SERIF}; font-size: 14.0pt; line-height: 1.27; color: #4B5563; }}
  .bottom-page-rule {{ height: 4.8mm; background: #2A3E51; width: 100%; }}
  .method-prose {{ font-size: 15.2pt; line-height: 1.28; color: {C_BODY}; }}
  .method-note {{ font-size: 14.0pt; line-height: 1.26; color: #475569; }}
  .ref-list a {{ color: #344C60; }}
  .converge-hdr {{ justify-content: space-between; }}
  .group-num, .clean-bullets li::before, .m-hdr, .converge-hdr {{ color: #2E465A; }}
  .m-num {{ background: #3A5266; }}
  .m-num.teal {{ background: {C_PASS}; }}
  .method-line-b {{ color: {C_PURPLE_DARK}; }}
  .method-line-b .m-num {{ background: {C_PURPLE_DARK}; }}
  .m-card {{ border-color: #C5D0D9; }}
  .formula-banner, .fork-banner, .converge-hdr {{ background: #EEF3F6; border-color: #BDC9D2; }}
  .left-sec .intro-conc-card .rule-strip {{ background: #DCE7ED; border-color: #B6C8D3; color: #2E465A; }}
</style>
</head>
<body>
<div class="poster">
  <div class="watermark"></div>

  <!-- ==================== 1. OFFICIAL HKUST(GZ) HEADER ==================== -->
  <div class="top-banner-wrap z-content">
    <header class="top-banner">
      <div class="brand-left">
        <div class="crest-circle">
          <img src="data:image/png;base64,{crest_b64}" alt="HKUST(GZ) Crest"/>
        </div>
        <div>
          <div class="uni-title">HKUST(GZ)</div>
          <div class="uni-sub">The Hong Kong University of Science and Technology (Guangzhou)</div>
        </div>
      </div>
      <div class="arch-art">{arch_svg}</div>
    </header>
    <div class="silver-bar"></div>
  </div>

  <!-- ==================== 2. TITLE, SUBTITLE, AUTHORS & COURSE ==================== -->
  <section class="title-zone z-content">
    <div class="title-center">
      <h1 class="poster-title">
        <span class="t-purp">Early Warning Models</span> for Course Failure<br/>
        and <span class="t-teal">Behavioural Patterns</span> at Similar Click Counts
      </h1>
      <div class="poster-sub">Clicks and submissions in the 14 days ending on the first graded tutor-marked assignment (TMA) deadline and the 14 days that followed</div>
      <div class="authors">
        <strong>Jiayang Liu</strong>¹ (50027216) · <strong>Yanbin Chen</strong>¹ (50026846) · <strong>Yanshun Wang</strong>¹ (50026688) · <strong>Yuming Zhang</strong>¹ (50025933) &nbsp;|&nbsp; ¹ HKUST(GZ)
      </div>
    </div>
    <div class="course-box">
      <div class="course-line">AIAA 3111</div>
      <div class="course-line">Data Mining</div>
      <div class="group-num">Group 09</div>
    </div>
  </section>

  <!-- ==================== 3. INTEGRATED TWO-LINE KPI RIBBON (5 BOXES) ==================== -->
  <section class="kpi-ribbon z-content">
    <div class="kpi-box">
      <div class="kpi-tag">Study sample</div>
      <div class="kpi-val">19,806 <span style="font-size:13pt;">enrolments</span></div>
      <div class="kpi-sub">6 courses · 19 offerings · 6,092 failures (30.8%)</div>
    </div>
    <div class="kpi-box k-warn">
      <div class="kpi-tag">Early-warning checkpoint</div>
      <div class="kpi-val">{elapsed_pct.median():.0f}% <span style="font-size:13pt;">course elapsed</span></div>
      <div class="kpi-sub">Day +14 median ({elapsed_pct.min():.0f}–{elapsed_pct.max():.0f}%) · next TMA ≥7d away</div>
    </div>
    <div class="kpi-box k-line1">
      <div class="kpi-tag">Line A · Matched behaviour</div>
      <div class="kpi-val">4.11 vs 4.48 <span style="font-size:13pt;">active days</span></div>
      <div class="kpi-sub">Fail vs pass at ~73 clicks · consistent in 19/19</div>
    </div>
    <div class="kpi-box k-line2">
      <div class="kpi-tag">Line B · Early warning</div>
      <div class="kpi-val">0.671 vs 0.679 <span style="font-size:13pt;">mean AP</span></div>
      <div class="kpi-sub">Logistic vs XGBoost without marks (led 5/5 splits)</div>
    </div>
    <div class="kpi-box k-both">
      <div class="kpi-tag">Tutor outreach shortlist</div>
      <div class="kpi-val">96.4% <span style="font-size:13pt;">top-5% precision</span></div>
      <div class="kpi-sub">190 / 197 failed · 15.7% reached · +Withdr. AP {composite.average_precision:.3f}</div>
    </div>
  </section>

  <!-- ==================== 4. MAIN TWO-COLUMN TEMPLATE BODY ==================== -->
  <main class="body-grid z-content">

    <!-- ==================== LEFT COLUMN: INTRO -> VISUAL PIPELINE -> CONCLUSION ==================== -->
    <div class="left-col">

      <!-- INTRODUCTION -->
      <section class="left-sec" style="flex:0 0 auto;">
        <div class="sec-banner">Introduction</div>
        <div class="intro-conc-card">
          <ul class="clean-bullets">
            <li>In <strong>OULAD</strong>, Day 0 marks the first graded TMA deadline; our 28-day window covers ~{window_pct.median():.0f}% of a {int(calendar.module_length.min())}–{int(calendar.module_length.max())}-day course.</li>
            <li>Passes averaged <span class="n-teal">136.8 clicks</span> vs <span class="n-fail">59.8</span> for failures in Days +1..+14. Do visit spacing &amp; hand-in timing still differ at equal click totals, and how well do Day +14 logs rank risk?</li>
          </ul>
          <div style="height:47mm;background:#FFFFFF;border:0.35mm solid #B6C8D3;border-radius:2.2mm;padding:1.0mm 1.4mm;">
            {intro_timeline}
          </div>
        </div>
      </section>

      <!-- METHODS · VISUAL PIPELINE & TWO-LINE ARCHITECTURE -->
      <section class="left-sec" style="flex:1 1 0;">
        <div class="sec-banner">Methods · From Raw Logs to Two Analyses</div>
        <div class="methods-stack">

          <!-- MODULE [1]: Cohort Donut + Orthogonal Branching Arrow + Solid-Header Line A || Line B Cards -->
          <div style="display:flex;flex-direction:column;gap:0;">
            <div class="m-card" style="padding:3.2mm 3.5mm;gap:1.9mm;">
              <div class="m-hdr">
                <span class="m-num">1</span>
                <span>Cohort · 32,593 raw → 24,125 eligible → 19,806 pass/fail</span>
              </div>
              <div class="donut-row">
                <div style="height:58mm;">{cohort_donut}</div>
                <div class="donut-legend">
                  <div style="font-weight:800;color:{C_INK};">Enrolled by Day 0 &amp; active on Day +14:</div>
                  <div><span class="dot" style="background:#14968F;"></span><span class="dot" style="background:#065F5B;"></span><strong>13,714 (57%)</strong> passed / distinction</div>
                  <div><span class="dot" style="background:{C_FAIL};"></span><strong>6,092 (25%)</strong> failed (30.8% binary)</div>
                  <div><span class="dot" style="background:#D97706;"></span><strong>4,319 (18%)</strong> withdrew (separate test)</div>
                </div>
              </div>
            </div>

            <!-- Vector Orthogonal Branching Arrow -->
            <div style="height:8.5mm;padding:0 1mm;">{branch_arrow}</div>

            <!-- Side-by-Side Solid-Header Overview Cards: LINE A || LINE B -->
            <div class="overview-two-grid">
              <div class="ov-card ov-a">
                <div class="ov-top">LINE A · MATCHED BEHAVIOUR</div>
                <div class="ov-body">
                  <ul class="ov-list">
                    <li>1:1 fail–pass pairs in the <strong>same offering</strong>.</li>
                    <li>Match Day +1..+14 clicks within <strong>5%</strong> (0 = 0).</li>
                    <li><strong>4,768 pairs</strong> (78.3% of all failures).</li>
                  </ul>
                  <div class="ov-role">Test visit spacing &amp; submission timing.</div>
                </div>
              </div>

              <div class="ov-card ov-b">
                <div class="ov-top">LINE B · EARLY WARNING</div>
                <div class="ov-body">
                  <ul class="ov-list">
                    <li>Full <strong>19,806</strong> pass/fail cohort (28-day logs).</li>
                    <li>Logistic vs XGBoost across <strong>five 80/20 splits</strong>.</li>
                    <li>Student-grouped splits + 6-course LOMO.</li>
                  </ul>
                  <div class="ov-role">Rank future failures for tutor outreach.</div>
                </div>
              </div>
            </div>
          </div>

          <div class="m-chev">{step_chev}</div>

          <!-- MODULE [2]: Volume vs. Shape Orthogonal Decomposition -->
          <div class="m-card" style="padding:3.2mm 3.5mm;gap:1.9mm;">
            <div class="m-hdr">
              <span class="m-num">2</span>
              <span>Feature engineering · 28-day inputs on Day +14</span>
            </div>
            <div class="formula-banner">
              <span>Daily resource clicks summed across all 28 days (inactive days coded 0):</span>
            </div>
            <div class="feat-grid-v2">
              <div class="feat-card-v2" style="border-left:1.3mm solid #4C657A;">
                <div class="fc-head" style="color:#304A60;">
                  <span>Activity volume</span>
                  <span class="fc-cnt" style="background:#4C657A;">5</span>
                </div>
                <div class="fc-desc">Click totals in each 14-day period, pre-deadline active days &amp; final 3-day surge share.</div>
              </div>
              <div class="feat-card-v2" style="border-left:1.3mm solid {C_PASS};">
                <div class="fc-head" style="color:{C_TEAL_DARK};">
                  <span>Visit spacing</span>
                  <span class="fc-cnt" style="background:{C_PASS};">7</span>
                </div>
                <div class="fc-desc">Post-deadline active days, longest 0-click gap, first return day &amp; Week-2 click share.</div>
              </div>
              <div class="feat-card-v2" style="border-left:1.3mm solid {C_FAIL};">
                <div class="fc-head" style="color:{C_FAIL};">
                  <span>Submission status</span>
                  <span class="fc-cnt" style="background:{C_FAIL};">4</span>
                </div>
                <div class="fc-desc">Submitted by Day +14, late arrival after Day 0, and days early or late.</div>
              </div>
              <div class="feat-card-v2" style="border-left:1.3mm solid #D97706;">
                <div class="fc-head" style="color:#92400E;">
                  <span>TMA mark (retro.)</span>
                  <span class="fc-cnt" style="background:#D97706;">separate</span>
                </div>
                <div class="fc-desc">Recorded TMA mark, mark flag &amp; missing-work gap term (release dates unknown).</div>
              </div>
            </div>
          </div>

          <div class="m-chev">{step_chev}</div>

          <!-- MODULE [3]: Outcome-Blind K-Means Strata & 1:1 Pairing -->
          <div class="m-card" style="padding:3.2mm 3.5mm;gap:1.9mm;border-left:1.7mm solid {C_PASS};">
            <div class="m-hdr" style="color:{C_TEAL_DARK};">
              <span class="m-num teal">3</span>
              <span>Line A · Outcome-blind K-means click bands</span>
            </div>
            <div class="method-prose">Zero-click records formed one band; positive Day +1..+14 totals were split via 1D K-means on log(1 + clicks) with outcomes hidden.</div>
            <div style="height:48mm;">{fig1_clu}</div>
          </div>

          <div class="m-chev">{step_chev}</div>

          <!-- MODULE [4]: Stepwise AP Progression & Two-Model Duel Architecture -->
          <div class="m-card" style="padding:3.2mm 3.5mm;gap:1.9mm;border-left:1.7mm solid {C_PURPLE_DARK};">
            <div class="m-hdr method-line-b">
              <span class="m-num">4</span>
              <span>Line B · Stepwise risk-ranking gain (AP)</span>
            </div>
            <div class="method-prose">Average precision (AP) measures top-of-list failure concentration (mean test base rate = 0.310, controlling for course offering).</div>
            <div style="height:49mm;">{lineb_ladder}</div>
          </div>

          <div class="m-chev">{step_chev}</div>

          <!-- MODULE [5]: Mechanistic Case Profiles -->
          <div class="m-card" style="padding:2.8mm 3.2mm;gap:1.6mm;border-left:1.7mm solid #475569;">
            <div class="m-hdr" style="color:{C_INK};">
              <span class="m-num" style="background:#334155;">5</span>
              <span>Illustrative profiles · Gap term &amp; LR vs XGBoost</span>
            </div>
            <table class="case-tbl-v2">
              <thead>
                <tr>
                  <th>Illustrative profile</th>
                  <th>Sub.?</th>
                  <th>Gap</th>
                  <th>Term</th>
                  <th>Linear LR</th>
                  <th>XGBoost</th>
                </tr>
              </thead>
              <tbody>
                <tr class="prof-a">
                  <td class="c-left"><span class="p-tag" style="background:{C_PASS};">A</span>Submitted, active daily</td>
                  <td>Yes</td>
                  <td>0d</td>
                  <td>0.00</td>
                  <td><span class="r-pill" style="background:#D1FAE5;color:#065F46;">Low</span></td>
                  <td><span class="r-pill" style="background:#D1FAE5;color:#065F46;">Low</span></td>
                </tr>
                <tr class="prof-b">
                  <td class="c-left"><span class="p-tag" style="background:{C_FAIL};">B</span>Missing work, long gap</td>
                  <td>No</td>
                  <td>10d</td>
                  <td style="font-weight:800;color:#991B1B;">0.71</td>
                  <td><span class="r-pill" style="background:#FEE2E2;color:#991B1B;">High</span></td>
                  <td><span class="r-pill" style="background:#FEE2E2;color:#991B1B;">High (#1)</span></td>
                </tr>
                <tr class="prof-c">
                  <td class="c-left"><span class="p-tag" style="background:{C_PURPLE_MID};">C</span>Submitted, then a gap</td>
                  <td>Yes</td>
                  <td>7d</td>
                  <td>0.00</td>
                  <td><span class="r-pill" style="background:#FEF3C7;color:#92400E;">Low–Mid</span></td>
                  <td><span class="r-pill" style="background:#EDE9FE;color:{C_PURPLE_DARK};">Mid–High ★</span></td>
                </tr>
                <tr class="prof-d">
                  <td class="c-left"><span class="p-tag" style="background:#D97706;">D</span>Missing work, active daily</td>
                  <td>No</td>
                  <td>0d</td>
                  <td>0.00</td>
                  <td><span class="r-pill" style="background:#FEF3C7;color:#92400E;">Mid</span></td>
                  <td><span class="r-pill" style="background:#FEF3C7;color:#92400E;">Mid</span></td>
                </tr>
              </tbody>
            </table>
            <div class="method-note">Gap term = longest gap ÷ 14 when missing (0 if submitted). Both flag <strong>B</strong> (#1 split, 0.247 gain); XGBoost also flags <strong>C</strong> via post-submission silence.</div>
          </div>

        </div>
      </section>

      <!-- CONCLUSION -->
      <section class="left-sec" style="flex:0 0 auto;">
        <div class="sec-banner">Conclusion</div>
        <div class="intro-conc-card" style="gap:2.0mm;">
          <ul class="clean-bullets">
            <li><span class="n-teal">Behaviour:</span> At matched clicks (~73), failures had fewer active days &amp; longer gaps in all 19 offerings, though narrow after matching marks.</li>
            <li><span class="n-purp">Prediction:</span> Day +14 logs rank failures reliably (XGBoost +0.007 AP over LR without marks; 96.4% precision in top 5%).</li>
          </ul>
          <div class="rule-strip">Observational evidence only — outreach impact requires a prospective trial.</div>
        </div>
      </section>

    </div>

    <!-- ==================== RIGHT COLUMN: CO-EQUAL SIDE-BY-SIDE PARALLEL TWO-LINE RESULTS ==================== -->
    <div class="right-col">
      <div class="sec-banner">Results · Behaviour at Similar Click Counts and Early Warning of Course Failure</div>

      <!-- Shared Timeline Fork Ribbon -->
      <div class="fork-banner">
        <div style="color:{C_TEAL_DARK};">A · What differs at equal post-deadline clicks?</div>
        <div style="color:#505663;font-weight:800;">28 days observed · alert at Day +14</div>
        <div style="color:{C_PURPLE_DARK};text-align:right;">B · How well do logs rank future failures?</div>
      </div>

      <!-- ==================== TWO PARALLEL VERTICAL COLUMNS (LINE A || LINE B) ==================== -->
      <div class="parallel-grid">

        <!-- ==================== LEFT PARALLEL TRACK: BEHAVIOURAL LINE ==================== -->
        <section class="line-col line-behav">
          <div class="line-hdr">
            <h2 class="line-title">LINE A · BEHAVIOURAL PATTERNS</h2>
            <span class="line-badge">4,768 matched pairs</span>
          </div>

          <!-- A1 -->
          <div class="ev-card" style="flex:1.10 1 0;">
            <div class="ev-head">A1 · Visit spacing over the 14 days after the deadline</div>
            <div class="svg-pair" style="grid-template-columns:0.95fr 1.05fr;">
              <div class="svg-slot">{fig2}</div>
              <div class="svg-slot">{fig3}</div>
            </div>
            <div class="why-box"><strong>Matched pairs (~73 clicks each).</strong> Failures returned on <span class="n-teal">4.11 vs 4.48 active days</span> (−0.37d) and had longer click-free gaps (<span class="n-fail">6.80 vs 6.42d</span>, +0.39d) plus lower Week-2 share (all Holm <em>p</em> = 0.006).</div>
          </div>

          <!-- A2 -->
          <div class="ev-card" style="flex:1.10 1 0;">
            <div class="ev-head">A2 · Submission status &amp; consistency across click bands</div>
            <div class="svg-pair" style="grid-template-columns:0.90fr 1.10fr;">
              <div class="svg-slot">{fig4}</div>
              <div class="svg-slot">{fig5}</div>
            </div>
            <div class="why-box"><strong>Within K-means bands.</strong> In 607 zero-click pairs, <span class="n-fail">60.8%</span> of failures vs <span class="n-teal">9.2%</span> of passes lacked a Day +14 submission. In 2,018 high-click pairs (~156 clicks), <span class="n-fail">17.1%</span> vs <span class="n-teal">5.6%</span> submitted late, with fewer active days in both low (−0.24d) and high (−0.61d) bands.</div>
          </div>

          <!-- A3 -->
          <div class="ev-card" style="flex:0.88 1 0;">
            <div class="ev-head">A3 · Persistence under stricter pre-click &amp; mark matching</div>
            <table class="clean-tbl">
              <thead>
                <tr><th>Matching condition</th><th>Pairs</th><th>Active Δ¹</th><th>Gap Δ¹</th><th>Key note</th></tr></thead>
              <tbody>
                <tr><td class="row-lbl">Post-clicks within 5%</td><td>4,768</td><td>−0.37d</td><td>+0.39d</td><td>3,859 both submitted</td></tr>
                <tr><td class="row-lbl">+ Pre-clicks within 20%</td><td>664</td><td>−0.40d</td><td>+0.35d</td><td>Lower Week-2 share</td></tr>
                <tr><td class="row-lbl">Re-match marks (±5 pts)</td><td>2,770</td><td>−0.32d</td><td>+0.24d</td><td>Both had TMA marks</td></tr>
                <tr><td class="row-lbl">Marks + pre-clicks (±20%)</td><td>410</td><td>−0.28d</td><td>+0.22d</td><td class="cell-warn">95% CIs include 0</td></tr>
              </tbody>
            </table>
            <div class="svg-slot" style="flex:1 1 0;padding:0.3mm;">{fig_b3}</div>
            <div class="why-box"><strong>Boundary of spacing effects.</strong> Matching both TMA marks (±5 pts) and prior clicks left <strong>410 pairs</strong>: return-spacing CIs included zero, whereas failures still handed in <strong>0.91 days later</strong>.</div>
          </div>
        </section>

        <!-- ==================== RIGHT PARALLEL TRACK: PREDICTIVE LINE ==================== -->
        <section class="line-col line-pred">
          <div class="line-hdr">
            <h2 class="line-title">LINE B · EARLY WARNING MODELS</h2>
            <span class="line-badge">19,806 enrolments</span>
          </div>

          <!-- B1 -->
          <div class="ev-card" style="flex:0.90 1 0;">
            <div class="ev-head">B1 · Stepwise gain from submission, spacing &amp; gap term</div>
            <table class="clean-tbl">
              <thead>
                <tr><th>Model comparison</th><th>First AP</th><th>Second AP</th><th>Δ Mean AP</th></tr></thead>
              <tbody>
                <tr><td class="row-lbl">Click totals → + visit timing</td><td>0.6130</td><td>0.6286</td><td>+0.0155</td></tr>
                <tr><td class="row-lbl">Totals + submission → + timing</td><td>0.6568</td><td>0.6701</td><td>+0.0132</td></tr>
                <tr><td class="row-lbl">No marks: Logistic → XGBoost</td><td>0.6714</td><td>0.6788</td><td class="cell-purp">+0.0073</td></tr>
                <tr><td class="row-lbl">With marks: + missing-work gap</td><td>0.7063</td><td>0.7136</td><td>+0.0073</td></tr>
                <tr><td class="row-lbl">With marks: Logistic → XGBoost</td><td>0.7136</td><td>0.7199</td><td>+0.0063</td></tr>
              </tbody>
            </table>
            <div class="svg-slot" style="flex:1 1 0;padding:0.3mm;">{fig_p1}</div>
            <div class="why-box"><strong>Why each input matters.</strong> Submission status adds the largest jump (+0.0438 over clicks); visit timing adds +0.0132 more, and the missing-work gap term captures nearly all linear interaction gain.</div>
          </div>

          <!-- B2 -->
          <div class="ev-card" style="flex:1.08 1 0;">
            <div class="ev-head">B2 · Logistic regression vs XGBoost on identical inputs</div>
            <div class="svg-slot" style="flex:1 1 0;">{fig6}</div>
            <div class="why-box"><strong>Consistent tree advantage.</strong> Without marks, mean AP rose from <span class="n-purp">0.671 (LR) to 0.679 (XGBoost)</span>, winning all 5 splits. With retrospective marks, missing-work gap ranked #1 in XGBoost gain (0.247).</div>
          </div>

          <!-- B3 -->
          <div class="ev-card" style="flex:1.08 1 0;">
            <div class="ev-head">B3 · Cross-cohort transfer &amp; tutor outreach shortlist</div>
            <div class="svg-pair" style="grid-template-columns:1fr 1fr;">
              <div class="svg-slot">{fig7}</div>
              <div class="svg-slot">{fig8}</div>
            </div>
            <div class="why-box"><strong>Transfer &amp; triage.</strong> Mark-free M2 held positive AP lift in every held-out course (Fig. 7A) and beat a daily neural net (.661 vs .547, Fig. 7B). In 3,944 holdout records (Fig. 8), the top 5% (197) caught <strong>190 failures (96.4% P, 15.7% R)</strong>.</div>
          </div>
        </section>

      </div>

      <!-- ==================== BOTTOM FULL-WIDTH CONVERGENCE BAR ==================== -->
      <div class="converge-bar">
        <div class="converge-hdr">
          <span style="color:{C_PASS};">Behaviour gives context</span>
          <span>How both analyses guide tutor outreach</span>
          <span style="color:{C_PURPLE_DARK};">Prediction orders the list</span>
        </div>
        <div class="converge-grid">
          <div class="conv-card" style="border-top:1mm solid {C_PURPLE_DARK};"><div><strong>1 · Triage shortlist</strong><br/>190 of top 197 flagged failed (96.4% P).</div><div><span class="conv-pill" style="background:#F3E8FF;color:{C_PURPLE_DARK};">15.7% of failures reached</span></div></div>
          <div class="conv-card" style="border-top:1mm solid {C_FAIL};"><div><strong>2 · Zero platform clicks</strong><br/>Verify whether TMA1 was submitted.</div><div><span class="conv-pill" style="background:#FEE2E2;color:#991B1B;">Check offline progress</span></div></div>
          <div class="conv-card" style="border-top:1mm solid {C_PASS};"><div><strong>3 · High clicks + late work</strong><br/>Review pacing before the next deadline.</div><div><span class="conv-pill" style="background:#CCFBF1;color:#065F46;">Plan next TMA early</span></div></div>
          <div class="conv-card" style="background:#FFFBEB;border-top:1mm solid {C_AMBER};"><div><strong>4 · Fail + withdrawal</strong><br/>AP {composite.average_precision:.3f} across {int(composite.n_test):,} test records.</div><div><span class="conv-pill" style="background:#FEF3C7;color:#92400E;">Broader at-risk check</span></div></div>
        </div>
      </div>
    </div>
  </main>

  <!-- ==================== 5. REFERENCE FOOTER ==================== -->
  <footer class="footer-wrap z-content">
    <div class="ref-row">
      <div class="ref-badge">References</div>
      <div class="ref-list">
        [1] Wu, M., Jia, J., &amp; Pham, T. T. (2026). <a href="https://doi.org/10.3389/feduc.2026.1917092">Early warning of academic risk from online activity</a>. <em>Front. Educ.</em>, 11, 1917092. &nbsp;·&nbsp;
        [2] Kuzilek, J., Hlosta, M., &amp; Zdrahal, Z. (2017). <a href="https://doi.org/10.1038/sdata.2017.171">Open University Learning Analytics dataset</a>. <em>Sci. Data</em>, 4, 170171.<br/>
        [3] Chen, T., &amp; Guestrin, C. (2016). <a href="https://doi.org/10.1145/2939672.2939785">XGBoost: A Scalable Tree Boosting System</a>. <em>ACM SIGKDD</em>, 785–794. &nbsp;·&nbsp;
        [4] Group 09 (2026). OULAD TwoLine study: <a href="https://github.com/SanchesLearnAI/OULAD-Engagement-Outcomes/blob/956a254e6d54020ff2cde668560ed7ee94d56861/research/BEHAVIOR_REPORT.md">Behaviour report</a> · <a href="https://github.com/SanchesLearnAI/OULAD-Engagement-Outcomes/blob/956a254e6d54020ff2cde668560ed7ee94d56861/research/MODELING_REPORT.md">Modelling report</a>.
      </div>
    </div>
    <div class="bottom-page-rule"></div>
  </footer>

</div>
</body>
</html>
'''
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "Poster_80x100cm.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def render_outputs(html_path: Path) -> None:
    final_pdf = OUT_DIR / "Poster_80x100cm.pdf"
    final_svg = OUT_DIR / "Poster_80x100cm.svg"
    preview_png = OUT_DIR / "Poster_80x100cm_preview.png"

    candidates = [os.environ.get("POSTER_BROWSER"), shutil.which("msedge"),
                  shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
                  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Microsoft/Edge/Application/msedge.exe"),
                  os.path.join(os.environ.get("PROGRAMFILES", ""), "Google/Chrome/Application/chrome.exe")]
    browser = next((Path(p) for p in candidates if p and Path(p).is_file()), None)
    if browser is None:
        raise RuntimeError("Set POSTER_BROWSER to an installed Edge or Chrome executable.")
    with tempfile.TemporaryDirectory(prefix="group09-print-", ignore_cleanup_errors=True) as profile:
        raw_pdf = Path(profile) / "printed.pdf"
        res = subprocess.run([str(browser), "--headless", "--disable-gpu", "--disable-extensions",
                              "--disable-background-networking", "--no-first-run", "--no-pdf-header-footer",
                              f"--user-data-dir={profile}", f"--print-to-pdf={raw_pdf}", html_path.as_uri()],
                             check=False, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if not raw_pdf.is_file() or raw_pdf.stat().st_size < 100_000:
            err_msg = res.stderr.decode("utf-8", errors="replace") if res.stderr else ""
            raise RuntimeError(f"The browser did not produce a valid poster PDF (rc={res.returncode}): {err_msg[:400]}")
        raw_bytes = raw_pdf.read_bytes()
    target_w = 800.0 / 25.4 * 72.0
    target_h = 1000.0 / 25.4 * 72.0

    reader = PdfReader(io.BytesIO(raw_bytes))
    assert len(reader.pages) == 1, f"Expected 1 page, got {len(reader.pages)}!"
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    page = writer.pages[0]
    cur_w = float(page.mediabox.width)
    cur_h = float(page.mediabox.height)
    if abs(cur_w - target_w) > 0.01 or abs(cur_h - target_h) > 0.01:
        page.scale_to(target_w, target_h)
    writer.add_metadata({"/Title": "Early Warning Models for Course Failure and Behavioural Patterns at Similar Click Counts",
                         "/Author": "Jiayang Liu, Yanbin Chen, Yanshun Wang and Yuming Zhang",
                         "/Subject": "AIAA 3111 Data Mining · Group 09 · 28 days around the first graded TMA deadline, days −13 to 0 and +1 to +14"})
    with open(final_pdf, "wb") as f:
        writer.write(f)

    doc = fitz.open(str(final_pdf))
    p0 = doc[0]
    svg_str = p0.get_svg_image(text_as_path=False)
    svg_str = re.sub(
        r'width="[^"]+"\s+height="[^"]+"',
        'width="800mm" height="1000mm"',
        svg_str,
        count=1,
    )
    final_svg.write_text(svg_str, encoding="utf-8")

    pix = p0.get_pixmap(dpi=144, alpha=False)
    pix.save(str(preview_png))
    doc.close()

    print(f"SUCCESS: {final_pdf} ({final_pdf.stat().st_size:,} bytes)")
    print(f"SUCCESS: {final_svg} ({final_svg.stat().st_size:,} bytes)")
    print(f"SUCCESS: {preview_png} ({pix.width}x{pix.height} px)")


if __name__ == "__main__":
    hp = build_html()
    render_outputs(hp)
