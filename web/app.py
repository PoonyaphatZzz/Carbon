"""ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตรเพื่อดักจับคาร์บอนไดออกไซด์
ขับเคลื่อนด้วยโมเดล ML จริง Level 1 (Random Forest) และ Level 2 (Random Forest)
"""

from __future__ import annotations

import base64
import csv
from datetime import datetime
import html
import importlib
import io
import math
from pathlib import Path
import sys

import streamlit as st

_WEB_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _WEB_DIR.parent
for _p in (str(_WEB_DIR), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ml_engine
import pdf_report
import ui_data

_DEP_MTIMES = (
    Path(ml_engine.__file__).stat().st_mtime_ns,
    Path(pdf_report.__file__).stat().st_mtime_ns,
    Path(ui_data.__file__).stat().st_mtime_ns,
)
if getattr(ui_data, "_LOADED_MTIMES", None) != _DEP_MTIMES:
    importlib.reload(ml_engine)
    importlib.reload(pdf_report)
    importlib.reload(ui_data)
    ui_data._LOADED_MTIMES = _DEP_MTIMES

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
BG_IMAGE_PATH = ASSETS_DIR / "bg_real.jpg"
CROPS_IMAGE_DIR = ASSETS_DIR / "crops"
MASTHEAD_TRIPTYCH = (
    ("coconut.jpg", "กะลามะพร้าว"),
    ("sugarcane.jpg", "ชานอ้อย"),
    ("bamboo.jpg", "ไม้ไผ่"),
)
CUSTOM_PRESET_LABEL = "กำหนดเอง"

MODE_PREDICT = "โหมดทำนาย"
MODE_RECOMMEND = "โหมดแนะนำ"
MODE_BENCHMARK = "ผลประเมินโมเดล"

STATUS_PALETTE = {
    "high": {
        "color": "#1F4D36",
        "bg": "#EFF5F1",
        "border": "#BDD4C6",
        "note_color": "#2C5E44",
    },
    "medium": {
        "color": "#8C7238",
        "bg": "#FAF6EC",
        "border": "#E3D6B4",
        "note_color": "#6E5828",
    },
    "low": {
        "color": "#B45309",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "note_color": "#92400E",
    },
    "ood": {
        "color": "#9E2A2B",
        "bg": "#FDF2F2",
        "border": "#E8BFC0",
        "note_color": "#7F2324",
    },
}



@st.cache_data(show_spinner=False)
def _encode_image_base64(path_str: str, mtime_ns: int) -> str:
    del mtime_ns
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _get_asset_base64(asset_path: Path, min_bytes: int = 256) -> str | None:
    try:
        if asset_path.is_file() and asset_path.stat().st_size > min_bytes:
            stat = asset_path.stat()
            return _encode_image_base64(str(asset_path), stat.st_mtime_ns)
    except OSError:
        return None
    return None


def _get_background_base64() -> str | None:
    return _get_asset_base64(BG_IMAGE_PATH, min_bytes=1024)


def _get_crop_photo_base64(photo_file: str) -> str | None:
    if not photo_file:
        return None
    return _get_asset_base64(CROPS_IMAGE_DIR / photo_file, min_bytes=256)


def _inject_styles() -> None:
    bg_b64 = _get_background_base64()
    if bg_b64:
        backdrop_rule = (
            "background-image: linear-gradient(180deg, rgba(22, 28, 22, 0.34) 0%, "
            "rgba(22, 28, 22, 0.42) 100%), "
            f'url("data:image/jpeg;base64,{bg_b64}");'
        )
    else:
        backdrop_rule = "background: linear-gradient(180deg, #323B33 0%, #242B25 100%);"

    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Thai:wght@400;500;600;700&family=Prompt:wght@500;600;700&display=swap');

:root {{
    --paper: #F7F6F1;
    --panel: #FFFFFF;
    --panel-soft: #FCFBF8;
    --ink: #16211B;
    --muted: #55615A;
    --leaf: #1F4D36;
    --leaf-deep: #173A28;
    --brass: #8C7238;
    --brass-soft: #F9F5EA;
    --border: #DCDFD8;
    --border-strong: #C5CAC1;
    --font-thai: 'IBM Plex Sans Thai', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}

.stApp {{
    background: transparent !important;
    color: var(--ink);
    font-family: var(--font-thai);
}}

.stApp::before {{
    content: "";
    position: fixed;
    inset: -32px;
    {backdrop_rule}
    background-size: cover;
    background-position: center center;
    background-repeat: no-repeat;
    filter: blur(16px) saturate(0.92);
    transform: scale(1.05);
    z-index: 0;
    pointer-events: none;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    height: 1.25rem;
}}

[data-testid="stAppDeployButton"],
[data-testid="collapsedControl"],
#MainMenu {{
    display: none !important;
}}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {{
    background: transparent !important;
    position: relative;
    z-index: 1;
}}

[data-testid="stMainBlockContainer"],
.main .block-container {{
    max-width: 1120px !important;
    margin: 1.5rem auto 2.75rem auto !important;
    padding: 2.2rem 2.6rem 2.4rem 2.6rem !important;
    background: var(--paper) !important;
    border: 1px solid var(--border);
    border-radius: 6px;
    box-shadow: 0 14px 40px rgba(15, 22, 18, 0.24);
}}

html, body, h1, h2, h3, h4, p, li, label, input, textarea, button, td, th,
[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],
[data-baseweb="tab"],
[data-baseweb="select"] {{
    font-family: var(--font-thai);
    color: var(--ink);
}}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
[data-testid="stExpanderToggleIcon"] {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
}}

/* Editorial Masthead with Real Photo Vignette & Botanical Crest */
.editorial-masthead {{
    padding-bottom: 1.25rem;
    margin-bottom: 1.2rem;
    border-bottom: 1px solid var(--border);
}}
.masthead-grid {{
    display: grid;
    grid-template-columns: 1.65fr 1fr;
    gap: 1.6rem;
    align-items: center;
}}
.editorial-rule {{
    width: 56px;
    height: 2px;
    background: linear-gradient(90deg, var(--brass) 0%, var(--leaf) 100%);
    margin-bottom: 0.8rem;
}}
.editorial-title,
.hero-title,
.editorial-masthead h1 {{
    font-family: 'Prompt', 'IBM Plex Sans Thai', sans-serif !important;
    font-size: clamp(1.45rem, 2.5vw, 2.05rem);
    font-weight: 600;
    line-height: 1.32;
    color: var(--ink);
    margin: 0;
    letter-spacing: -0.015em;
    text-wrap: balance;
}}
.masthead-vignette {{
    position: relative;
    height: 152px;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid var(--border-strong);
    background: linear-gradient(135deg, #274834 0%, #182C20 100%);
    display: flex;
    align-items: flex-end;
    padding: 0.85rem 1rem;
}}
.vignette-triptych {{
    position: absolute;
    inset: 0;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    z-index: 0;
}}
.vignette-pane {{
    position: relative;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #1C2E23;
}}
.vignette-pane + .vignette-pane {{
    border-left: 1px solid rgba(247, 246, 241, 0.55);
}}
.vignette-img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    margin: 0;
}}
.vignette-scrim {{
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(16, 26, 19, 0.14) 0%, rgba(14, 24, 17, 0.45) 48%, rgba(12, 20, 15, 0.86) 100%);
    z-index: 1;
    pointer-events: none;
}}
.masthead-vignette::after {{
    content: "";
    position: absolute;
    inset: 6px;
    border: 1px solid rgba(247, 246, 241, 0.42);
    border-radius: 4px;
    z-index: 2;
    pointer-events: none;
}}
.vignette-caption {{
    position: relative;
    z-index: 3;
    display: flex;
    align-items: center;
    gap: 0.65rem;
    color: #F7F6F1;
    font-size: 0.81rem;
    line-height: 1.4;
}}
.vignette-caption strong {{
    display: block;
    font-size: 0.88rem;
    font-weight: 600;
    color: #FFFFFF;
}}

/* Full-Width 50/50 Split Mode Selector */
.st-key-mode_nav {{
    margin-bottom: 1.5rem;
}}
.st-key-mode_nav [data-testid="stButton"] button {{
    width: 100% !important;
    min-height: 3.1rem !important;
    border-radius: 10px !important;
    padding: 0.65rem 1.25rem !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease !important;
}}
.st-key-mode_nav [data-testid="stButton"] button p,
.st-key-mode_nav [data-testid="stButton"] button span {{
    font-family: 'Prompt', 'IBM Plex Sans Thai', sans-serif !important;
    font-size: 1.12rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
}}
.st-key-mode_nav button[kind="primary"],
.st-key-mode_nav button[data-testid="stBaseButton-primary"] {{
    background: #1F4D36 !important;
    background-color: #1F4D36 !important;
    border: 1.5px solid #1F4D36 !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(31, 77, 54, 0.22) !important;
}}
.st-key-mode_nav button[kind="primary"]:hover,
.st-key-mode_nav button[data-testid="stBaseButton-primary"]:hover {{
    background: #173A28 !important;
    background-color: #173A28 !important;
    border-color: #173A28 !important;
}}
.st-key-mode_nav button[kind="primary"] p,
.st-key-mode_nav button[kind="primary"] span,
.st-key-mode_nav button[data-testid="stBaseButton-primary"] p,
.st-key-mode_nav button[data-testid="stBaseButton-primary"] span {{
    color: #FFFFFF !important;
}}
.st-key-mode_nav button[kind="secondary"],
.st-key-mode_nav button[data-testid="stBaseButton-secondary"] {{
    background: #FCFBF8 !important;
    background-color: #FCFBF8 !important;
    border: 1.5px solid #BDD4C6 !important;
    color: #1F4D36 !important;
    box-shadow: 0 1px 4px rgba(22, 33, 27, 0.05) !important;
}}
.st-key-mode_nav button[kind="secondary"]:hover,
.st-key-mode_nav button[data-testid="stBaseButton-secondary"]:hover {{
    background: #EFF5F1 !important;
    background-color: #EFF5F1 !important;
    border-color: #1F4D36 !important;
}}
.st-key-mode_nav button[kind="secondary"] p,
.st-key-mode_nav button[kind="secondary"] span,
.st-key-mode_nav button[data-testid="stBaseButton-secondary"] p,
.st-key-mode_nav button[data-testid="stBaseButton-secondary"] span {{
    color: #1F4D36 !important;
}}

/* Elevated Control Panels */
.st-key-farmer_controls,
.st-key-researcher_preset_panel,
.st-key-researcher_inputs_panel,
.st-key-rec_filter_panel {{
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 1.25rem 1.35rem !important;
}}

.panel-heading {{
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--ink);
    padding-bottom: 0.5rem;
    margin: 0 0 0.85rem 0;
    border-bottom: 1px solid var(--border);
}}
.section-divider {{
    border: 0;
    border-top: 1px solid var(--border);
    margin: 0.95rem 0;
}}
.crop-note-box {{
    background: linear-gradient(135deg, #FBFBF8 0%, #F4F5EF 100%);
    border: 1px solid var(--border);
    border-left: 3px solid var(--leaf);
    border-radius: 5px;
    padding: 0.9rem 1.05rem;
    margin-top: 0.55rem;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    font-size: 0.84rem;
    line-height: 1.55;
    color: var(--muted);
}}
.st-key-rec_filter_panel [data-testid="stMarkdownContainer"]:has(.crop-note-box) {{
    margin-bottom: 0 !important;
}}
.crop-photo-frame {{
    width: 76px;
    height: 76px;
    flex-shrink: 0;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #DCDFD8;
    background: #E8ECE8;
}}
[data-testid="stMarkdownContainer"] .crop-photo-thumb,
.crop-photo-thumb {{
    width: 100% !important;
    height: 100% !important;
    max-width: none !important;
    max-height: none !important;
    object-fit: cover !important;
    object-position: center !important;
    display: block !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    border-radius: 0 !important;
}}
.crop-svg-frame {{
    width: 38px;
    height: 38px;
    flex-shrink: 0;
    border-radius: 5px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
}}
.crop-note-body {{
    min-width: 0;
}}
.crop-note-group {{
    font-weight: 600;
    color: var(--ink);
    display: block;
    margin-bottom: 0.2rem;
}}
.tier-summary {{
    background: var(--brass-soft);
    border: 1px solid #E4D8B8;
    border-radius: 4px;
    padding: 0.6rem 0.82rem;
    margin-top: 0.4rem;
    font-size: 0.83rem;
    color: #5C4A22;
    line-height: 1.5;
}}
.mono-inline {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}}

/* Farmer View: Featured Primary Card + Secondary Comparison Row */
.featured-card {{
    background: var(--panel);
    border: 1px solid var(--border-strong);
    border-top: 4px solid var(--leaf);
    border-radius: 6px;
    margin-bottom: 1.15rem;
}}
.featured-header-band {{
    background: linear-gradient(90deg, #F1F6F2 0%, #FAF8F2 100%);
    border-bottom: 1px solid var(--border);
    border-radius: 2px 2px 0 0;
    padding: 0.88rem 1.45rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}}
.featured-body {{
    padding: 1.25rem 1.45rem 1.4rem 1.45rem;
}}
.featured-rank-wrap {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
}}
.featured-rank {{
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--leaf);
}}
.grade-pill {{
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.2rem 0.72rem;
    border-radius: 4px;
    border: 1px solid;
}}
.featured-metric-block {{
    display: flex;
    align-items: baseline;
    gap: 0.65rem;
    flex-wrap: wrap;
    margin-bottom: 0.3rem;
}}
.featured-num {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 2.65rem;
    font-weight: 600;
    line-height: 1.05;
    color: var(--ink);
}}
.featured-unit {{
    font-size: 1.02rem;
    font-weight: 500;
    color: var(--leaf);
}}
.equiv-strip {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #F4F7F4;
    border: 1px solid #D3E0D7;
    color: var(--leaf);
    font-size: 0.83rem;
    font-weight: 500;
    padding: 0.26rem 0.68rem;
    border-radius: 4px;
    margin: 0.2rem 0 0.75rem 0;
}}
.param-chips {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.6rem;
    margin: 0.25rem 0 1rem 0;
}}
.param-chip {{
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.48rem 0.7rem;
}}
.param-chip-k {{
    display: block;
    font-size: 0.75rem;
    color: var(--muted);
    margin-bottom: 0.1rem;
}}
.param-chip-v {{
    font-family: var(--font-mono);
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ink);
}}
.featured-summary {{
    font-size: 0.92rem;
    color: var(--muted);
    margin: 0 0 0.75rem 0;
    line-height: 1.55;
}}
.detail-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.4rem;
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    color: var(--ink);
}}
.detail-kv-label {{
    color: var(--muted);
    margin-right: 0.35rem;
}}
.steps-heading {{
    font-size: 0.90rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.72rem 0;
}}
.step-list {{
    list-style: none;
    margin: 0;
    padding: 0;
    position: relative;
    display: grid;
    gap: 0.65rem;
}}
.step-list::before {{
    content: "";
    position: absolute;
    left: 12px;
    top: 12px;
    bottom: 14px;
    width: 1px;
    background: #CFD8D2;
}}
.step-item {{
    position: relative;
    display: grid;
    grid-template-columns: 26px 1fr;
    gap: 0.75rem;
    align-items: start;
    font-size: 0.90rem;
    line-height: 1.54;
    color: var(--ink);
}}
.step-num {{
    position: relative;
    z-index: 1;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 1.5px solid var(--leaf);
    color: var(--leaf);
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.alt-section-label {{
    font-size: 0.90rem;
    font-weight: 600;
    color: var(--muted);
    margin: 0.35rem 0 0.65rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}}
.alt-section-label::after {{
    content: "";
    flex: 1;
    height: 1px;
    background: var(--border);
}}
.secondary-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-top: 3px solid var(--brass);
    border-radius: 6px;
    height: 100%;
}}
.secondary-top {{
    background: #FAF7F0;
    border-bottom: 1px solid #EAE2CE;
    border-radius: 3px 3px 0 0;
    padding: 0.65rem 1.05rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}}
.secondary-body {{
    padding: 0.95rem 1.05rem 1.05rem 1.05rem;
}}
.secondary-rank {{
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--brass);
}}
.secondary-metric {{
    display: flex;
    align-items: baseline;
    gap: 0.45rem;
    flex-wrap: wrap;
    margin-bottom: 0.25rem;
}}
.secondary-num {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.65rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.15;
}}
.secondary-unit {{
    font-size: 0.86rem;
    color: var(--muted);
}}
.secondary-meta {{
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.5;
    padding-bottom: 0.65rem;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid var(--border);
}}
.secondary-detail {{
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.48rem 0.65rem;
    margin-bottom: 0.7rem;
    font-size: 0.80rem;
    color: var(--ink);
    line-height: 1.55;
}}
.secondary-steps {{
    margin: 0;
    padding-left: 1.15rem;
    font-size: 0.83rem;
    line-height: 1.5;
    color: var(--ink);
}}
.secondary-steps li {{
    margin-bottom: 0.3rem;
}}

/* Tabs inside Researcher Mode */
[data-baseweb="tab-list"] {{
    gap: 1.8rem !important;
    border-bottom: 1px solid var(--border) !important;
    background: transparent !important;
    margin-bottom: 0.75rem !important;
}}
[data-baseweb="tab"] {{
    height: 2.7rem !important;
    padding: 0.4rem 0.15rem !important;
    font-size: 0.96rem !important;
    font-weight: 500 !important;
    color: var(--muted) !important;
    background: transparent !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--leaf) !important;
    font-weight: 600 !important;
}}
[data-baseweb="tab-highlight"] {{
    background-color: var(--leaf) !important;
    height: 2px !important;
}}

/* Researcher Widgets & Result Components */
[data-testid="stWidgetLabel"] p {{
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
}}
[data-baseweb="select"] > div {{
    background-color: var(--panel) !important;
    border-color: var(--border-strong) !important;
    border-radius: 4px !important;
}}
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {{
    font-family: var(--font-mono) !important;
}}
.step-header {{
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--leaf);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.35rem;
    margin: 0.5rem 0 0.75rem 0;
}}
.result-sheet {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-top: 3px solid var(--leaf);
    border-radius: 6px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 0.95rem;
}}
.result-heading {{
    font-size: 0.90rem;
    font-weight: 500;
    color: var(--muted);
    margin: 0 0 0.35rem 0;
}}
.uptake-row {{
    display: flex;
    align-items: baseline;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-bottom: 0.22rem;
}}
.uptake-num {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 2.35rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.1;
}}
.uptake-unit {{
    font-family: var(--font-mono);
    font-size: 1.02rem;
    font-weight: 500;
    color: var(--leaf);
}}
.uptake-caption {{
    font-size: 0.87rem;
    color: var(--muted);
    margin: 0 0 0.95rem 0;
}}
.ci-box {{
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.75rem 0.95rem;
}}
.ci-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}}
.ci-label {{
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--muted);
}}
.ci-range {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--ink);
}}
.ci-track {{
    position: relative;
    height: 8px;
    background: #E1E5DF;
    border-radius: 3px;
    overflow: hidden;
}}
.ci-band {{
    position: absolute;
    top: 0;
    bottom: 0;
    background: #8CB29C;
    border-radius: 2px;
}}
.ci-point {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: var(--leaf-deep);
}}
.ci-scale {{
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.28rem;
}}

/* OOD Status Banner */
.conf-banner {{
    border-radius: 6px;
    padding: 0.88rem 1.08rem;
    margin-bottom: 0.95rem;
}}
.conf-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    flex-wrap: wrap;
}}
.conf-status {{
    font-size: 0.93rem;
    font-weight: 600;
}}
.conf-dist {{
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--muted);
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.14rem 0.48rem;
}}

/* Temperature Sweep Curve Card */
.sweep-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1.05rem 1.25rem 0.9rem 1.25rem;
    margin-bottom: 0.95rem;
}}
.sweep-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 0.28rem;
}}
.sweep-title {{
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--ink);
}}
.sweep-badge {{
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--leaf);
    background: #EFF5F1;
    border: 1px solid #BDD4C6;
    border-radius: 4px;
    padding: 0.12rem 0.5rem;
}}
.sweep-legend {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem 1rem;
    font-size: 0.77rem;
    color: var(--muted);
    margin-bottom: 0.5rem;
}}
.sweep-legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 0.34rem;
}}
.sweep-swatch-line {{
    width: 16px;
    height: 3px;
    border-radius: 2px;
    background: #1F4D36;
    display: inline-block;
}}
.sweep-swatch-band {{
    width: 14px;
    height: 10px;
    border-radius: 2px;
    background: rgba(140, 178, 156, 0.36);
    border: 1px solid rgba(140, 178, 156, 0.75);
    display: inline-block;
}}
.sweep-swatch-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #1F4D36;
    border: 2px solid #FFFFFF;
    box-shadow: 0 0 0 1.5px #1F4D36;
    display: inline-block;
}}
.sweep-svg-wrap {{
    width: 100%;
    overflow: hidden;
}}
.ood-list {{
    margin: 0.48rem 0 0 1.15rem;
    padding: 0;
    font-size: 0.86rem;
    line-height: 1.55;
}}
.ood-list li {{
    margin-bottom: 0.18rem;
}}

/* SHAP Panel */
.shap-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.95rem;
}}
.shap-title {{
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.2rem 0;
}}
.shap-sub {{
    font-size: 0.83rem;
    color: var(--muted);
    margin: 0 0 0.8rem 0;
}}
.shap-row {{
    display: grid;
    grid-template-columns: minmax(170px, 1.45fr) 1.55fr 66px;
    align-items: center;
    gap: 0.7rem;
    padding: 0.34rem 0;
    border-bottom: 1px solid #EEF0EB;
}}
.shap-row:last-of-type {{
    border-bottom: none;
}}
.shap-feat {{
    font-size: 0.85rem;
    color: var(--ink);
    line-height: 1.35;
}}
.shap-bar-wrap {{
    position: relative;
    height: 14px;
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 3px;
    overflow: hidden;
}}
.shap-zero {{
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: #AEBBB2;
}}
.shap-bar-pos {{
    position: absolute;
    left: 50%;
    top: 2px;
    bottom: 2px;
    background: var(--leaf);
    border-radius: 0 2px 2px 0;
}}
.shap-bar-neg {{
    position: absolute;
    top: 2px;
    bottom: 2px;
    background: var(--brass);
    border-radius: 2px 0 0 2px;
}}
.shap-imp {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.83rem;
    font-weight: 600;
    text-align: right;
}}
.shap-bullets {{
    margin: 0.85rem 0 0 1.15rem;
    padding-top: 0.65rem;
    border-top: 1px solid var(--border);
    font-size: 0.85rem;
    color: var(--muted);
    line-height: 1.55;
}}
.shap-bullets li {{
    margin-bottom: 0.25rem;
}}

/* Editorial Tables */
.editorial-notice {{
    background: var(--brass-soft);
    border: 1px solid #E3D6B4;
    border-left: 4px solid var(--brass);
    border-radius: 5px;
    padding: 0.78rem 1rem;
    font-size: 0.87rem;
    color: #5C4A22;
    line-height: 1.55;
    margin-bottom: 1rem;
}}
.table-wrap {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow-x: auto;
    margin-bottom: 1rem;
}}
table.ed-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}}
table.ed-table th {{
    background: var(--paper);
    color: var(--muted);
    font-weight: 600;
    text-align: left;
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}}
table.ed-table td {{
    padding: 0.62rem 0.85rem;
    border-bottom: 1px solid #ECEEE9;
    color: var(--ink);
    vertical-align: top;
    line-height: 1.48;
}}
table.ed-table tr:last-child td {{
    border-bottom: none;
}}
table.ed-table tr.row-highlight td {{
    background: #F1F6F3;
}}
table.ed-table th.num,
table.ed-table td.num {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
    white-space: nowrap;
}}
.gap-badge {{
    font-family: var(--font-mono);
    font-size: 0.80rem;
    font-weight: 600;
    color: var(--brass);
    background: var(--brass-soft);
    border: 1px solid #E2D5B3;
    padding: 0.1rem 0.42rem;
    border-radius: 3px;
}}

/* Buttons */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
[data-testid="stButton"] button[kind="primary"] {{
    background: #1F4D36 !important;
    background-color: #1F4D36 !important;
    color: #FFFFFF !important;
    border: 1px solid #1F4D36 !important;
    font-weight: 600 !important;
}}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stButton"] button[kind="primary"]:hover {{
    background: #163827 !important;
    background-color: #163827 !important;
    border-color: #163827 !important;
    color: #FFFFFF !important;
}}
button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
[data-testid="stButton"] button[kind="primary"] *,
button[kind="primary"] p,
button[kind="primary"] span,
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span,
[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] span {{
    color: #FFFFFF !important;
    font-weight: 600 !important;
}}

[data-testid="stDownloadButton"] button {{
    background: var(--leaf) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--leaf) !important;
    border-radius: 5px !important;
    font-weight: 500 !important;
    padding: 0.55rem 0.75rem !important;
    min-height: 44px !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}}
[data-testid="stDownloadButton"] button:hover {{
    background: var(--leaf-deep) !important;
    border-color: var(--leaf-deep) !important;
}}
[data-testid="stDownloadButton"] button p {{
    color: #FFFFFF !important;
    text-align: center !important;
    margin: 0 auto !important;
    white-space: nowrap !important;
}}

/* Pure-CSS Interactive Tooltips */
.tip {{
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    cursor: help;
    outline: none;
    border-bottom: 1px dotted rgba(31, 77, 54, 0.45);
}}
.tip-badge {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #E8EFEA;
    border: 1px solid #B7CBBF;
    color: var(--leaf);
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1;
    flex-shrink: 0;
    transition: background-color 0.15s ease, color 0.15s ease;
}}
.tip:hover .tip-badge,
.tip:focus .tip-badge,
.tip:focus-visible .tip-badge {{
    background: var(--leaf);
    border-color: var(--leaf);
    color: #FFFFFF;
}}
.tip-bubble {{
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%) translateY(4px);
    width: max-content;
    max-width: 270px;
    padding: 0.55rem 0.72rem;
    border-radius: 6px;
    background: #16211B;
    color: #F7F6F1;
    font-family: var(--font-thai);
    font-size: 0.78rem;
    font-weight: 400;
    line-height: 1.5;
    text-align: left;
    white-space: normal;
    box-shadow: 0 8px 22px rgba(15, 22, 18, 0.24);
    border: 1px solid rgba(247, 246, 241, 0.18);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    z-index: 9999;
    transition: opacity 0.15s ease, transform 0.15s ease, visibility 0.15s ease;
}}
.tip-left .tip-bubble {{
    left: 0;
    transform: translateX(0) translateY(4px);
}}
.tip-right .tip-bubble {{
    left: auto;
    right: 0;
    transform: translateX(0) translateY(4px);
}}
.tip:hover .tip-bubble,
.tip:focus .tip-bubble,
.tip:focus-visible .tip-bubble {{
    opacity: 1;
    visibility: visible;
    transform: translateX(-50%) translateY(0);
}}
.tip-left:hover .tip-bubble,
.tip-left:focus .tip-bubble,
.tip-left:focus-visible .tip-bubble,
.tip-right:hover .tip-bubble,
.tip-right:focus .tip-bubble,
.tip-right:focus-visible .tip-bubble {{
    transform: translateX(0) translateY(0);
}}
.bench-legend {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 1.25rem;
    font-size: 0.84rem;
    color: var(--muted);
    margin: 0 0 0.65rem 0;
}}

/* Footer */
.editorial-footer {{
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    font-size: 0.80rem;
    color: var(--muted);
    line-height: 1.6;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem 1.5rem;
}}

@media (max-width: 768px) {{
    [data-testid="stMainBlockContainer"],
    .main .block-container {{
        margin: 0.35rem !important;
        padding: 0.85rem 0.65rem !important;
    }}
    .editorial-masthead {{
        padding-bottom: 0.75rem;
        margin-bottom: 0.75rem;
    }}
    .masthead-grid, .param-chips {{
        grid-template-columns: 1fr;
        gap: 0.75rem;
    }}
    .editorial-title,
    .hero-title,
    .editorial-masthead h1 {{
        font-size: 1.15rem !important;
        line-height: 1.28;
    }}
    .masthead-vignette {{
        height: 104px;
        padding: 0.55rem 0.7rem;
    }}
    .st-key-mode_nav {{
        margin-bottom: 0.85rem;
    }}
    .st-key-mode_nav [data-testid="stHorizontalBlock"] {{
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 0.5rem !important;
    }}
    .st-key-mode_nav [data-testid="stButton"] button {{
        min-height: 2.5rem !important;
        padding: 0.45rem 0.6rem !important;
    }}
    .st-key-mode_nav [data-testid="stButton"] button p,
    .st-key-mode_nav [data-testid="stButton"] button span {{
        font-size: 0.88rem !important;
    }}
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {{
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 0.55rem !important;
        align-items: flex-start !important;
    }}
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
        min-width: 0 !important;
        flex: 1 1 0 !important;
        width: auto !important;
    }}
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {{
        flex-direction: column !important;
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
    }}
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
        flex: 1 1 100% !important;
        width: 100% !important;
    }}
    .st-key-rec_filter_panel [data-testid="stHorizontalBlock"] {{
        flex-direction: column !important;
        flex-wrap: wrap !important;
        gap: 0.6rem !important;
    }}
    .st-key-rec_filter_panel [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-rec_filter_panel [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
        flex: 1 1 100% !important;
        width: 100% !important;
    }}
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul[role="listbox"] {{
        min-width: min(88vw, 340px) !important;
        max-width: 92vw !important;
    }}
    div[data-baseweb="popover"] li[role="option"] {{
        white-space: normal !important;
        line-height: 1.35 !important;
    }}
    .st-key-farmer_controls,
    .st-key-researcher_preset_panel,
    .st-key-researcher_inputs_panel,
    .st-key-rec_filter_panel {{
        padding: 0.7rem 0.65rem !important;
    }}
    .panel-heading {{
        font-size: 0.86rem;
        padding-bottom: 0.35rem;
        margin-bottom: 0.55rem;
    }}
    .crop-note-box {{
        padding: 0.55rem 0.65rem;
        gap: 0.55rem;
        font-size: 0.76rem;
        line-height: 1.4;
        flex-direction: column;
        align-items: flex-start;
    }}
    .crop-photo-frame {{
        width: 48px;
        height: 48px;
    }}
    .result-sheet {{
        padding: 0.75rem 0.7rem;
        margin-bottom: 0.6rem;
    }}
    .result-heading {{
        font-size: 0.78rem;
        line-height: 1.35;
    }}
    .uptake-num {{
        font-size: 1.55rem;
    }}
    .uptake-unit {{
        font-size: 0.85rem;
    }}
    .uptake-caption {{
        font-size: 0.76rem;
        margin-bottom: 0.55rem;
    }}
    .ci-box {{
        padding: 0.5rem 0.6rem;
    }}
    .ci-top, .ci-scale {{
        font-size: 0.72rem;
    }}
    .conf-banner {{
        padding: 0.6rem 0.65rem;
        font-size: 0.78rem;
    }}
    .conf-header {{
        flex-wrap: wrap;
        gap: 0.25rem;
    }}
    .shap-panel {{
        padding: 0.7rem 0.65rem;
        margin-bottom: 0.6rem;
    }}
    .shap-title {{
        font-size: 0.84rem;
    }}
    .shap-sub {{
        font-size: 0.74rem;
        margin-bottom: 0.5rem;
    }}
    .shap-row {{
        grid-template-columns: 1fr;
        gap: 0.2rem;
        padding: 0.25rem 0;
    }}
    .shap-feat, .shap-imp {{
        font-size: 0.76rem;
    }}
    .shap-bullets {{
        font-size: 0.75rem;
        padding-left: 1rem;
    }}
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {{
        font-size: 0.78rem !important;
        line-height: 1.3 !important;
    }}
    [data-testid="stCaptionContainer"] p {{
        font-size: 0.74rem !important;
    }}
}}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def _tooltip_html(label: str, explanation: str, align: str = "center") -> str:
    """Render an accessible pure-CSS hover/focus tooltip badge."""
    cls = "tip tip-right" if align == "right" else ("tip tip-left" if align == "left" else "tip")
    return (
        f"<span class='{cls}' tabindex='0' role='button' "
        f"aria-label='{html.escape(label)}: {html.escape(explanation)}'>"
        f"{html.escape(label)}"
        "<span class='tip-badge' aria-hidden='true'>?</span>"
        f"<span class='tip-bubble' role='tooltip'>{html.escape(explanation)}</span>"
        "</span>"
    )


def _rows_to_csv_bytes(headers: list[str], rows: list[list[object]]) -> bytes:
    """Serialize headers and rows into UTF-8 with BOM bytes for Excel compatibility."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")



def _crop_svg(crop_name: str, size: int = 24) -> str:
    """Minimal botanical line-art SVG emblem per agricultural crop."""
    common = f"width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'"
    if "กะลา" in crop_name:
        return (
            f"<svg {common}><path d='M4 13a8 8 0 0 0 16 0c0-3.5-2.5-6.5-8-7.5C6.5 6.5 4 9.5 4 13z' stroke='#1F4D36'/>"
            "<path d='M4.5 13.5c3.5 1.8 11.5 1.8 15 0' stroke='#8C7238'/><circle cx='9.5' cy='10.5' r='0.9' fill='#8C7238' stroke='none'/></svg>"
        )
    if "อ้อย" in crop_name:
        return (
            f"<svg {common}><path d='M9 20L15 4M11.5 13.5l2.8 1M13 9.5l2.8 1M10 17.5l2.8 1' stroke='#1F4D36'/>"
            "<path d='M13.2 8.5c2.5-.8 4.5-2.2 5.3-4.2-2.2-.2-4.1.9-5.3 2.7' stroke='#8C7238'/></svg>"
        )
    if "แกลบ" in crop_name or "ฟาง" in crop_name:
        return (
            f"<svg {common}><path d='M12 21V5' stroke='#1F4D36'/>"
            "<path d='M12 16c-3-1-4.5-3-4.5-5.5 2.5 0 4 1.5 4.5 3.5' stroke='#8C7238'/>"
            "<path d='M12 13c3-1 4.5-3 4.5-5.5-2.5 0-4 1.5-4.5 3.5' stroke='#8C7238'/>"
            "<path d='M12 9c-2.5-.8-3.5-2.5-3.5-4.5 2 0 3.2 1.2 3.5 2.8' stroke='#1F4D36'/></svg>"
        )
    if "ข้าวโพด" in crop_name:
        return (
            f"<svg {common}><path d='M12 3c2.8 0 4.5 3.2 4.5 7.5 0 4-1.7 7-4.5 7s-4.5-3-4.5-7C7.5 6.2 9.2 3 12 3z' stroke='#8C7238'/>"
            "<path d='M8.5 7.5h7M8 11h8M9 14.5h6' stroke='#8C7238' opacity='0.65'/>"
            "<path d='M6 12c0 5 2.7 8.5 6 9 3.3-.5 6-4 6-9' stroke='#1F4D36'/></svg>"
        )
    if "ไผ่" in crop_name:
        return (
            f"<svg {common}><path d='M9 3v18M15 3v18M8 9h8M8 15h8' stroke='#1F4D36'/>"
            "<path d='M15 11c2.5-.5 4.2-2 4.8-4-2.2-.3-4 .8-4.8 2.5' stroke='#8C7238'/>"
            "<path d='M9 17c-2.5-.5-4.2-2-4.8-4 2.2-.3 4 .8 4.8 2.5' stroke='#8C7238'/></svg>"
        )
    return (
        f"<svg {common}><circle cx='12' cy='12' r='8' stroke='#1F4D36'/>"
        "<path d='M12 4v16M4 12h16M6.3 6.3l11.4 11.4M17.7 6.3L6.3 17.7' stroke='#8C7238' opacity='0.75'/></svg>"
    )


def _render_masthead() -> None:
    panes_html: list[str] = []
    for filename, alt_label in MASTHEAD_TRIPTYCH:
        crop_b64 = _get_crop_photo_base64(filename)
        if crop_b64:
            panes_html.append(
                "<div class='vignette-pane'>"
                f"<img class='vignette-img' src='data:image/jpeg;base64,{crop_b64}' alt='{html.escape(alt_label)}' />"
                "</div>"
            )
        else:
            panes_html.append("<div class='vignette-pane'></div>")

    crest_svg = (
        "<svg width='32' height='32' viewBox='0 0 32 32' fill='none' stroke='#E9DFC4' stroke-width='1.5'>"
        "<polygon points='16,3 27,9.5 27,22.5 16,29 5,22.5 5,9.5'/>"
        "<path d='M16 9c-3.5 2-5.5 5-5.5 8.5 0 2.5 1.8 4.5 5.5 5.5 3.7-1 5.5-3 5.5-5.5C21.5 14 19.5 11 16 9z'/>"
        "<path d='M16 12v11' opacity='0.8'/></svg>"
    )

    st.markdown(
        "<header class='editorial-masthead'>"
        "<div class='masthead-grid'>"
        "<div>"
        "<div class='editorial-rule'></div>"
        "<h1 class='editorial-title hero-title'>ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตร<br>เพื่อดักจับคาร์บอนไดออกไซด์</h1>"
        "</div>"
        "<div class='masthead-vignette'>"
        f"<div class='vignette-triptych'>{''.join(panes_html)}</div>"
        "<div class='vignette-scrim'></div>"
        f"<div class='vignette-caption'>{crest_svg}"
        "<div><strong>ชีวมวลเหลือทิ้งสู่ตัวดูดซับคาร์บอน</strong>"
        "<span>จากวัสดุเกษตรไทยสู่โครงสร้างรูพรุนระดับไมโครพอร์</span></div>"
        "</div></div>"
        "</div>"
        "</header>",
        unsafe_allow_html=True,
    )


def _render_crop_note_box(crop_name: str) -> None:
    """Render the dynamic crop photo thumbnail and botanical group note."""
    crop_meta = next((c for c in ui_data.FARMER_CROPS if c["name"] == crop_name), None)
    if not crop_meta:
        return
    n_train = ui_data.crop_train_rows(crop_name)
    train_txt = f" · ข้อมูลฝึก {n_train} จุด" if n_train is not None else ""
    crop_b64 = _get_crop_photo_base64(str(crop_meta.get("photo_file", "")))
    if crop_b64:
        crop_thumb_html = (
            "<div class='crop-photo-frame'>"
            f"<img class='crop-photo-thumb' src='data:image/jpeg;base64,{crop_b64}' "
            f"alt='{html.escape(crop_name)}' />"
            "</div>"
        )
    else:
        crop_thumb_html = f"<div class='crop-svg-frame'>{_crop_svg(crop_name, 22)}</div>"

    st.markdown(
        "<div class='crop-note-box'>"
        f"{crop_thumb_html}"
        "<div class='crop-note-body'>"
        f"<span class='crop-note-group'>กลุ่มวัตถุดิบ: {html.escape(crop_meta['group_label'])}{train_txt}</span>"
        f"{html.escape(crop_meta['note'])}"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


_PREDICT_WIDGET_KEYS = (
    "res_preset",
    "res_crop",
    "res_activator",
    "res_ratio",
    "res_carb_temp",
    "res_act_temp",
    "res_act_time",
    "res_n_doped",
    "res_meas_temp",
    "res_has_lab_data",
    "res_s_bet",
    "res_v_total",
    "res_v_micro",
    "res_char_n",
    "res_char_o",
    "res_raw_c",
    "res_raw_n",
    "res_raw_o",
)
_RECOMMEND_WIDGET_KEYS = (
    "res_rec_crop",
    "res_rec_acts",
    "res_rec_max_temp",
    "res_rec_meas_temp",
)


def _is_gas_activator(activator: str) -> bool:
    act = str(activator or "").strip()
    return act in {"CO2", "Steam"} or act.startswith("CO2")


_SWEEP_TEMPS: tuple[int, ...] = (400, 500, 600, 700, 800, 900, 1000)


@st.cache_data(show_spinner=False)
def _get_temp_sweep_curve(
    crop_name: str,
    activator: str,
    ratio: float,
    carb_temp: int,
    act_time: float,
    n_doped: bool,
    meas_temp: int,
    level: int,
    level2_items: tuple[tuple[str, float], ...],
) -> list[dict[str, float]]:
    """Sweep activation temperature across 400-1000 C while holding other inputs fixed."""
    extra = dict(level2_items)
    points: list[dict[str, float]] = []
    for temp in _SWEEP_TEMPS:
        sweep_inputs = {
            "crop_name": crop_name,
            "activator": activator,
            "ratio": ratio,
            "carb_temp": carb_temp,
            "act_temp": temp,
            "act_time": act_time,
            "n_doped": n_doped,
            "meas_temp": meas_temp,
            **extra,
        }
        pred = ui_data.get_researcher_preview(sweep_inputs, level=level)
        points.append(
            {
                "act_temp": float(temp),
                "uptake": float(pred["uptake_mmol_g"]),
                "ci80_low": float(pred["ci80_low"]),
                "ci80_high": float(pred["ci80_high"]),
            }
        )
    return points


def _svg_monotone_segments(pts: list[tuple[float, float]]) -> list[str]:
    """Convert ordered (x, y) points into overshoot-free cubic Bezier C commands."""
    n = len(pts)
    if n < 2:
        return []
    dx = [pts[i + 1][0] - pts[i][0] for i in range(n - 1)]
    slopes = [
        (pts[i + 1][1] - pts[i][1]) / dx[i] if abs(dx[i]) > 1e-9 else 0.0
        for i in range(n - 1)
    ]
    tangents = [0.0] * n
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    for i in range(1, n - 1):
        if slopes[i - 1] * slopes[i] <= 0.0:
            tangents[i] = 0.0
        else:
            tangents[i] = 0.5 * (slopes[i - 1] + slopes[i])
    for i in range(n - 1):
        if abs(slopes[i]) < 1e-12:
            tangents[i] = 0.0
            tangents[i + 1] = 0.0
        else:
            a = tangents[i] / slopes[i]
            b = tangents[i + 1] / slopes[i]
            sq = a * a + b * b
            if sq > 9.0:
                tau = 3.0 / math.sqrt(sq)
                tangents[i] = tau * a * slopes[i]
                tangents[i + 1] = tau * b * slopes[i]
    cmds: list[str] = []
    for i in range(n - 1):
        step = dx[i] / 3.0
        cp1x = pts[i][0] + step
        cp1y = pts[i][1] + tangents[i] * step
        cp2x = pts[i + 1][0] - step
        cp2y = pts[i + 1][1] - tangents[i + 1] * step
        cmds.append(
            f"C {cp1x:.1f},{cp1y:.1f} {cp2x:.1f},{cp2y:.1f} {pts[i + 1][0]:.1f},{pts[i + 1][1]:.1f}"
        )
    return cmds


def _render_temp_sweep_card_html(
    curve_pts: list[dict[str, float]],
    selected_act_temp: int,
    selected_uptake: float,
    selected_ci_low: float,
    selected_ci_high: float,
) -> str:
    """Build an editorial scientific SVG curve card for activation temperature sweep."""
    vw, vh = 640.0, 248.0
    pad_l, pad_r, pad_t, pad_b = 48.0, 22.0, 32.0, 36.0
    plot_w = vw - pad_l - pad_r
    plot_h = vh - pad_t - pad_b
    x_min, x_max = float(_SWEEP_TEMPS[0]), float(_SWEEP_TEMPS[-1])

    raw_min = min([p["ci80_low"] for p in curve_pts] + [selected_ci_low, selected_uptake])
    raw_max = max([p["ci80_high"] for p in curve_pts] + [selected_ci_high, selected_uptake])
    y_min = max(0.0, math.floor((raw_min - 0.15) * 2.0) / 2.0)
    span_est = max(1.5, raw_max - y_min + 0.25)
    y_step = 0.5 if span_est <= 2.6 else (1.0 if span_est <= 5.5 else 2.0)
    y_max = y_min + math.ceil((raw_max + 0.2 - y_min) / y_step) * y_step
    if y_max <= y_min:
        y_max = y_min + 2.0

    def sx(temp_val: float) -> float:
        clamped = max(x_min, min(x_max, float(temp_val)))
        return pad_l + ((clamped - x_min) / (x_max - x_min)) * plot_w

    def sy(val: float) -> float:
        clamped = max(y_min, min(y_max, float(val)))
        return pad_t + (1.0 - (clamped - y_min) / (y_max - y_min)) * plot_h

    svg_parts: list[str] = [
        f"<svg viewBox='0 0 {int(vw)} {int(vh)}' xmlns='http://www.w3.org/2000/svg' "
        "style='width:100%; height:auto; display:block;' role='img' "
        "aria-label='กราฟแนวโน้มการดูดซับ CO2 ตามอุณหภูมิกระตุ้น 400 ถึง 1000 องศาเซลเซียส'>"
    ]

    # Horizontal gridlines and Y ticks
    tick_val = y_min
    while tick_val <= y_max + 1e-6:
        yy = sy(tick_val)
        is_base = abs(tick_val - y_min) < 1e-6
        stroke_col = "#C5CAC1" if is_base else "#E8ECE6"
        dash_attr = "" if is_base else " stroke-dasharray='3 3'"
        svg_parts.append(
            f"<line x1='{pad_l:.1f}' y1='{yy:.1f}' x2='{pad_l + plot_w:.1f}' y2='{yy:.1f}' "
            f"stroke='{stroke_col}' stroke-width='1'{dash_attr}/>"
        )
        svg_parts.append(
            f"<text x='{pad_l - 8:.1f}' y='{yy + 3.5:.1f}' text-anchor='end' "
            "font-family='IBM Plex Mono, monospace' font-size='10.5' fill='#55615A'>"
            f"{tick_val:.1f}</text>"
        )
        tick_val += y_step

    # Y-axis unit label
    svg_parts.append(
        f"<text x='{pad_l:.1f}' y='{pad_t - 14:.1f}' text-anchor='start' "
        "font-family='IBM Plex Mono, monospace' font-size='10' font-weight='600' fill='#55615A'>"
        "mmol/g</text>"
    )

    # Vertical gridlines and X ticks
    for temp in _SWEEP_TEMPS:
        xx = sx(float(temp))
        svg_parts.append(
            f"<line x1='{xx:.1f}' y1='{pad_t:.1f}' x2='{xx:.1f}' y2='{pad_t + plot_h:.1f}' "
            "stroke='#EEF0EB' stroke-width='1'/>"
        )
        label = f"{temp} °C" if temp == _SWEEP_TEMPS[-1] else f"{temp}"
        svg_parts.append(
            f"<text x='{xx:.1f}' y='{pad_t + plot_h + 18:.1f}' text-anchor='middle' "
            "font-family='IBM Plex Mono, monospace' font-size='10.5' fill='#55615A'>"
            f"{label}</text>"
        )

    # Shaded 80% prediction interval band
    upper_xy = [(sx(p["act_temp"]), sy(p["ci80_high"])) for p in curve_pts]
    lower_xy_rev = [(sx(p["act_temp"]), sy(p["ci80_low"])) for p in reversed(curve_pts)]
    band_d = (
        f"M {upper_xy[0][0]:.1f},{upper_xy[0][1]:.1f} "
        + " ".join(_svg_monotone_segments(upper_xy))
        + f" L {lower_xy_rev[0][0]:.1f},{lower_xy_rev[0][1]:.1f} "
        + " ".join(_svg_monotone_segments(lower_xy_rev))
        + " Z"
    )
    svg_parts.append(
        f"<path d='{band_d}' fill='#8CB29C' fill-opacity='0.24' stroke='#8CB29C' "
        "stroke-opacity='0.45' stroke-width='1'/>"
    )

    # Main uptake curve
    line_xy = [(sx(p["act_temp"]), sy(p["uptake"])) for p in curve_pts]
    line_d = f"M {line_xy[0][0]:.1f},{line_xy[0][1]:.1f} " + " ".join(_svg_monotone_segments(line_xy))
    svg_parts.append(
        f"<path d='{line_d}' fill='none' stroke='#1F4D36' stroke-width='2.6' "
        "stroke-linecap='round' stroke-linejoin='round'/>"
    )

    # Sweep nodes & subtle value labels
    for p, (px, py) in zip(curve_pts, line_xy):
        t_val = int(p["act_temp"])
        up_val = p["uptake"]
        svg_parts.append(
            f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3.6' fill='#FFFFFF' "
            "stroke='#1F4D36' stroke-width='1.8'>"
            f"<title>{t_val} °C: {up_val:.2f} mmol/g (80% CI: {p['ci80_low']:.2f}–{p['ci80_high']:.2f})</title>"
            "</circle>"
        )
        if abs(t_val - selected_act_temp) >= 55:
            lbl_y = max(pad_t + 11.0, py - 9.0)
            svg_parts.append(
                f"<text x='{px:.1f}' y='{lbl_y:.1f}' text-anchor='middle' "
                "font-family='IBM Plex Mono, monospace' font-size='9.5' font-weight='500' fill='#55615A'>"
                f"{up_val:.2f}</text>"
            )

    # Vertical marker & highlighted dot at user's selected act_temp
    sel_x = sx(float(selected_act_temp))
    sel_y = sy(selected_uptake)
    svg_parts.append(
        f"<line x1='{sel_x:.1f}' y1='{pad_t:.1f}' x2='{sel_x:.1f}' y2='{pad_t + plot_h:.1f}' "
        "stroke='#8C7238' stroke-width='1.5' stroke-dasharray='4 3' opacity='0.85'/>"
    )
    svg_parts.append(
        f"<circle cx='{sel_x:.1f}' cy='{sel_y:.1f}' r='9.5' fill='#1F4D36' fill-opacity='0.16'/>"
    )
    svg_parts.append(
        f"<circle cx='{sel_x:.1f}' cy='{sel_y:.1f}' r='5.2' fill='#1F4D36' "
        "stroke='#FFFFFF' stroke-width='2'>"
        f"<title>ค่าที่เลือก {selected_act_temp} °C: {selected_uptake:.2f} mmol/g</title>"
        "</circle>"
    )

    # Callout pill for selected temperature (clamped inside plot bounds)
    pill_text = f"{selected_act_temp} °C · {selected_uptake:.2f}"
    pill_w = 96.0
    pill_h = 20.0
    pill_x = max(pad_l + 2.0, min(pad_l + plot_w - pill_w - 2.0, sel_x - pill_w / 2.0))
    pill_y = sel_y - 31.0 if sel_y - pad_t >= 34.0 else sel_y + 13.0
    svg_parts.append(
        f"<rect x='{pill_x:.1f}' y='{pill_y:.1f}' width='{pill_w:.1f}' height='{pill_h:.1f}' "
        "rx='4' fill='#1F4D36'/>"
    )
    svg_parts.append(
        f"<text x='{pill_x + pill_w / 2.0:.1f}' y='{pill_y + 13.6:.1f}' text-anchor='middle' "
        "font-family='IBM Plex Mono, monospace' font-size='10.2' font-weight='600' fill='#FFFFFF'>"
        f"{pill_text}</text>"
    )
    svg_parts.append("</svg>")

    return (
        "<div class='sweep-card'>"
        "<div class='sweep-header'>"
        "<span class='sweep-title'>แนวโน้มการดูดซับ CO2 ตามอุณหภูมิกระตุ้น (400–1000 °C)</span>"
        f"<span class='sweep-badge'>ค่าที่เลือก {selected_act_temp} °C → {selected_uptake:.2f} mmol/g</span>"
        "</div>"
        "<div class='sweep-legend'>"
        "<span class='sweep-legend-item'><span class='sweep-swatch-line'></span>ค่าทำนาย (mmol/g)</span>"
        "<span class='sweep-legend-item'><span class='sweep-swatch-band'></span>ช่วงทำนาย 80%</span>"
        f"<span class='sweep-legend-item'><span class='sweep-swatch-dot'></span>สภาวะปัจจุบัน ({selected_act_temp} °C)</span>"
        "</div>"
        f"<div class='sweep-svg-wrap'>{''.join(svg_parts)}</div>"
        "</div>"
    )


def _filter_shap_items(shap_items: list[dict]) -> list[dict]:
    filtered: list[dict] = []
    for item in shap_items:
        imp = float(item.get("impact", 0.0))
        if abs(round(imp, 2)) == 0:
            continue
        reason = str(item.get("reason", ""))
        if imp < 0 and "เพิ่มค่าทำนาย" in reason:
            reason = reason.replace("เพิ่มค่าทำนาย", "ลดค่าทำนาย")
        filtered.append({**item, "impact": imp, "reason": reason})
    return filtered


def _restore_widget_state(backup_key: str, keys: tuple[str, ...]) -> None:
    backup = st.session_state.get(backup_key)
    if not isinstance(backup, dict):
        return
    for key in keys:
        if key not in st.session_state and key in backup:
            st.session_state[key] = backup[key]


def _backup_widget_state(backup_key: str, keys: tuple[str, ...]) -> None:
    backup = st.session_state.setdefault(backup_key, {})
    for key in keys:
        if key in st.session_state:
            backup[key] = st.session_state[key]


def _apply_researcher_preset(preset_name: str) -> None:
    cfg = ui_data.RESEARCHER_PRESETS.get(preset_name)
    if not cfg:
        return
    st.session_state["res_crop"] = str(cfg["crop_name"])
    st.session_state["res_activator"] = str(cfg["activator"])
    st.session_state["res_ratio"] = float(cfg["ratio"])
    st.session_state["res_carb_temp"] = int(cfg["carb_temp"])
    st.session_state["res_act_temp"] = int(cfg["act_temp"])
    st.session_state["res_act_time"] = float(cfg["act_time"])
    st.session_state["res_n_doped"] = bool(cfg["n_doped"])
    st.session_state["res_meas_temp"] = int(cfg["meas_temp"])


def _init_researcher_state() -> None:
    if not st.session_state.get("res_initialized"):
        default_preset = next(
            (name for name, cfg in ui_data.RESEARCHER_PRESETS.items() if cfg),
            CUSTOM_PRESET_LABEL,
        )
        st.session_state["res_preset"] = default_preset
        _apply_researcher_preset(default_preset)
        st.session_state["res_initialized"] = True
    else:
        _restore_widget_state("_predict_state_backup", _PREDICT_WIDGET_KEYS)

    if st.session_state.get("res_activator") not in ui_data.ACTIVATOR_LIST:
        fallback_act = "CO2" if "CO2" in ui_data.ACTIVATOR_LIST else ui_data.ACTIVATOR_LIST[0]
        st.session_state["res_activator"] = fallback_act


def _on_researcher_preset_change() -> None:
    chosen = st.session_state.get("res_preset", "")
    if ui_data.RESEARCHER_PRESETS.get(chosen):
        _apply_researcher_preset(chosen)


def _on_researcher_input_change() -> None:
    chosen = st.session_state.get("res_preset", "")
    cfg = ui_data.RESEARCHER_PRESETS.get(chosen)
    if not cfg:
        return
    matches = (
        st.session_state.get("res_crop") == cfg["crop_name"]
        and st.session_state.get("res_activator") == cfg["activator"]
        and abs(float(st.session_state.get("res_ratio", 0.0)) - float(cfg["ratio"])) < 1e-6
        and int(st.session_state.get("res_carb_temp", 0)) == int(cfg["carb_temp"])
        and int(st.session_state.get("res_act_temp", 0)) == int(cfg["act_temp"])
        and abs(float(st.session_state.get("res_act_time", 0.0)) - float(cfg["act_time"])) < 1e-6
        and bool(st.session_state.get("res_n_doped")) == bool(cfg["n_doped"])
        and int(st.session_state.get("res_meas_temp", 25)) == int(cfg["meas_temp"])
    )
    if not matches:
        st.session_state["res_preset"] = CUSTOM_PRESET_LABEL


def _render_researcher_predict_tab() -> None:
    _init_researcher_state()
    crop_names = [c["name"] for c in ui_data.FARMER_CROPS]

    with st.container(key="researcher_preset_panel"):
        p1, p2 = st.columns([3, 2], gap="medium")
        with p1:
            st.selectbox(
                "ชุดสภาวะอ้างอิง (Preset)",
                options=list(ui_data.RESEARCHER_PRESETS.keys()),
                key="res_preset",
                on_change=_on_researcher_preset_change,
                help="เลือกสภาวะทดลองตัวอย่างที่ตั้งค่าไว้ล่วงหน้าเพื่อดูผลทันที หรือปรับค่าด้านล่างเพื่อทดสอบตัวแปรเอง",
            )
        with p2:
            st.markdown(
                "<div style='font-size:0.84rem; color:#55615A; padding-top:0.35rem; line-height:1.55;'>"
                "เลือกสภาวะอ้างอิงเพื่อเติมค่าอัตโนมัติ หรือปรับเปลี่ยนค่าตัวแปรด้านล่างเพื่อทดสอบขอบเขตข้อมูลและคำอธิบาย SHAP"
                "</div>",
                unsafe_allow_html=True,
            )

    col_in, col_out = st.columns([5, 6], gap="large")

    with col_in:
        with st.container(key="researcher_inputs_panel"):
            st.markdown("<div class='step-header'>1. วัตถุดิบชีวมวล</div>", unsafe_allow_html=True)
            st.selectbox(
                "กลุ่มชีวมวลเกษตร",
                options=crop_names,
                format_func=ui_data.crop_display_label,
                key="res_crop",
                on_change=_on_researcher_input_change,
                help="เลือกชนิดวัตถุดิบชีวมวลตั้งต้น ความแข็งของเนื้อไม้และปริมาณซิลิกามีผลต่อการเกิดรูพรุน",
            )
            _render_crop_note_box(st.session_state["res_crop"])
            st.caption("ชนิดชีวมวลมีผลน้อย ผลหลักมาจากสภาวะการกระตุ้นและรูพรุน")

            st.markdown("<div class='step-header'>2. สารกระตุ้นและการเติมไนโตรเจน</div>", unsafe_allow_html=True)
            st.selectbox(
                "ชนิดสารกระตุ้น",
                options=ui_data.ACTIVATOR_LIST,
                key="res_activator",
                on_change=_on_researcher_input_change,
                help="เลือกสารเคมีหรือแก๊สที่ใช้เปิดรูพรุนระดับไมโครพอร์ เช่น KOH ให้รูพรุนละเอียดสูง ส่วน CO2/Steam ไม่ใช้สารเคมีกัดกร่อน",
            )
            st.checkbox(
                "เติมไนโตรเจน (N-doping เช่น ยูเรีย หรือ เมลามีน)",
                key="res_n_doped",
                on_change=_on_researcher_input_change,
                help="เติมสารประกอบไนโตรเจนเพื่อสร้างหมู่ฟังก์ชันเบสบนผิวถ่าน ช่วยดึงดูดโมเลกุล CO2 ได้ดีขึ้น",
            )

            st.markdown("<div class='step-header'>3. สภาวะการเผาและวัดผล</div>", unsafe_allow_html=True)
            is_gas_act = _is_gas_activator(str(st.session_state.get("res_activator", "")))
            if is_gas_act:
                st.caption("สารกระตุ้นแบบแก๊ส (CO2 / Steam) ไม่ใช้อัตราส่วนสารเคมีต่อชีวมวล (ใช้ค่า 0.0)")
            else:
                st.slider(
                    "อัตราส่วนสารกระตุ้นต่อชีวมวล (โดยน้ำหนัก)",
                    min_value=0.5,
                    max_value=4.5,
                    step=0.1,
                    format="%.1f",
                    key="res_ratio",
                    on_change=_on_researcher_input_change,
                    help="อัตราส่วนน้ำหนักสารกระตุ้นต่อชีวมวลตั้งต้น (เช่น 2.5 คือสารกระตุ้น 2.5 ส่วนต่อชีวมวล 1 ส่วน) หากสูงเกินไปอาจกัดกร่อนผนังรูพรุน",
                )
            st.slider(
                "อุณหภูมิคาร์บอไนซ์ (°C)",
                min_value=300,
                max_value=700,
                step=10,
                format="%d",
                key="res_carb_temp",
                on_change=_on_researcher_input_change,
                help="อุณหภูมิเผาขั้นแรกเพื่อเปลี่ยนชีวมวลเป็นถ่านตั้งต้น ควรต่ำกว่าอุณหภูมิกระตุ้น",
            )
            st.slider(
                "อุณหภูมิกระตุ้น (°C)",
                min_value=400,
                max_value=950,
                step=10,
                format="%d",
                key="res_act_temp",
                on_change=_on_researcher_input_change,
                help="อุณหภูมิในขั้นตอนเผากระตุ้นเพื่อเปิดรูพรุน (เป็นปัจจัยหลักที่กำหนดขนาดรูพรุนและพื้นที่ผิว)",
            )
            st.slider(
                "เวลากระตุ้น (ชั่วโมง)",
                min_value=0.5,
                max_value=4.0,
                step=0.1,
                format="%.1f",
                key="res_act_time",
                on_change=_on_researcher_input_change,
                help="ระยะเวลาที่คงอุณหภูมิกระตุ้นในเตาเผา ช่วงมาตรฐานในงานวิจัยมักอยู่ที่ 1.0–2.0 ชั่วโมง",
            )
            st.radio(
                "อุณหภูมิวัดการดูดซับ CO2 (1 bar)",
                options=[25, 0],
                format_func=lambda t: "25 °C (อุณหภูมิห้อง 298 K)" if t == 25 else f"{t} °C (273 K)",
                horizontal=True,
                key="res_meas_temp",
                on_change=_on_researcher_input_change,
                help="เลือกอุณหภูมิขณะทดสอบการดูดซับที่ 1 bar: 25 °C คือสภาพใช้งานจริง ส่วน 0 °C ให้ค่าสูงกว่าเนื่องจากโมเลกุลก๊าซเกาะติดง่ายขึ้น",
            )

            has_lab_data = st.checkbox(
                "มีผลวัดแล็บ (BET / รูพรุน / ธาตุ) เพื่อเพิ่มความแม่นยำ",
                value=False,
                key="res_has_lab_data",
                help="หากกรอกค่าพื้นที่ผิว S_BET, ปริมาตรรูพรุน V_micro หรือ V_total อย่างน้อย 1 ค่า ระบบจะสลับไปใช้โมเดลแบบมีผลแล็บให้อัตโนมัติ (ช่องที่เว้นว่างจะใช้ค่ามัธยฐานของกลุ่ม)",
            )
            level2_inputs: dict[str, float] = {}
            lab_status = None
            if has_lab_data:
                with st.expander("คุณสมบัติรูพรุนและองค์ประกอบธาตุ (เว้นว่างเพื่อใช้ค่ามัธยฐานของกลุ่ม)", expanded=True):
                    l2a, l2b = st.columns(2, gap="small")
                    with l2a:
                        s_bet = st.number_input("พื้นที่ผิว S_BET (m²/g)", min_value=0.0, max_value=4000.0, value=None, placeholder="ไม่ทราบ", step=50.0, key="res_s_bet")
                        v_total = st.number_input("ปริมาตรรูพรุนรวม V_total (cm³/g)", min_value=0.0, max_value=4.0, value=None, placeholder="ไม่ทราบ", step=0.05, key="res_v_total")
                        v_micro = st.number_input("ปริมาตรไมโครพอร์ V_micro (cm³/g)", min_value=0.0, max_value=2.0, value=None, placeholder="ไม่ทราบ", step=0.05, key="res_v_micro")
                        char_n = st.number_input("ไนโตรเจนในถ่าน char_N (%)", min_value=0.0, max_value=15.0, value=None, placeholder="ไม่ทราบ", step=0.1, key="res_char_n")
                    with l2b:
                        char_o = st.number_input("ออกซิเจนในถ่าน char_O (%)", min_value=0.0, max_value=60.0, value=None, placeholder="ไม่ทราบ", step=0.5, key="res_char_o")
                        raw_c = st.number_input("คาร์บอนตั้งต้น raw_C (%)", min_value=0.0, max_value=80.0, value=None, placeholder="ไม่ทราบ", step=0.5, key="res_raw_c")
                        raw_n = st.number_input("ไนโตรเจนตั้งต้น raw_N (%)", min_value=0.0, max_value=10.0, value=None, placeholder="ไม่ทราบ", step=0.1, key="res_raw_n")
                        raw_o = st.number_input("ออกซิเจนตั้งต้น raw_O (%)", min_value=0.0, max_value=80.0, value=None, placeholder="ไม่ทราบ", step=0.5, key="res_raw_o")
                    for key_name, val in (
                        ("S_BET", s_bet),
                        ("V_total", v_total),
                        ("V_micro", v_micro),
                        ("char_N", char_n),
                        ("char_O", char_o),
                        ("raw_C", raw_c),
                        ("raw_N", raw_n),
                        ("raw_O", raw_o),
                    ):
                        if val is not None and val > 0:
                            level2_inputs[key_name] = float(val)
                    # Filled after the prediction runs so the user sees the effect right under the inputs
                    lab_status = st.empty()
            selected_level = 2 if (has_lab_data and any(level2_inputs.get(k) for k in ("S_BET", "V_micro", "V_total"))) else 1

    effective_ratio = 0.0 if is_gas_act else float(st.session_state.get("res_ratio", 2.5))
    inputs = {
        "crop_name": st.session_state["res_crop"],
        "activator": st.session_state["res_activator"],
        "ratio": effective_ratio,
        "carb_temp": int(st.session_state["res_carb_temp"]),
        "act_temp": int(st.session_state["res_act_temp"]),
        "act_time": float(st.session_state["res_act_time"]),
        "n_doped": bool(st.session_state["res_n_doped"]),
        "meas_temp": int(st.session_state["res_meas_temp"]),
        **level2_inputs,
    }
    _backup_widget_state("_predict_state_backup", _PREDICT_WIDGET_KEYS)
    res = ui_data.get_researcher_preview(inputs, level=int(selected_level))

    if lab_status is not None:
        res_range = f"{res['ci80_low']:.2f}–{res['ci80_high']:.2f}"
        if int(selected_level) == 2:
            lab_status.success(
                f"ใช้โหมดมีผลแล็บแล้ว · ค่าทำนายตอนนี้ {res['uptake_mmol_g']:.2f} mmol/g "
                f"(ช่วงทำนาย 80% {res_range})",
                icon="✅",
            )
        else:
            lab_status.caption(
                "ยังไม่ได้กรอกค่า S_BET, V_micro หรือ V_total — ระบบยังคงใช้โหมดสภาวะการผลิตล้วนจนกว่าจะกรอกอย่างน้อย 1 ค่า "
                f"(ค่าทำนายตอนนี้ {res['uptake_mmol_g']:.2f} mmol/g)"
            )

    with col_out:
        uptake = res["uptake_mmol_g"]
        ci_low = res["ci80_low"]
        ci_high = res["ci80_high"]
        scale_max = 10.0
        left_pct = max(0.0, min(100.0, (ci_low / scale_max) * 100.0))
        right_pct = max(left_pct + 1.0, min(100.0, (ci_high / scale_max) * 100.0))
        width_pct = right_pct - left_pct
        point_pct = max(0.0, min(99.5, (uptake / scale_max) * 100.0))

        mmol_tip = _tooltip_html(
            "mmol/g",
            "หน่วยมิลลิโมลต่อกรัม หมายถึงปริมาณโมเลกุล CO2 ที่ถ่านกัมมันต์ 1 กรัมจับได้ (1 mmol/g ≈ 44.01 mg CO2/g)",
        )
        ci_tip = _tooltip_html(
            "ช่วงทำนาย 80% (Prediction Interval)",
            "ช่วงค่าที่คาดว่าผลการทดลองจริงจะตกอยู่ในช่วงนี้ เพื่อแสดงความไม่แน่นอนของคำทำนาย (จากการตรวจสอบนอกชุดฝึก ช่วงนี้ครอบคลุมค่าจริงได้ราว 52–55%)",
            align="left",
        )
        st.markdown(
            "<div class='result-sheet' id='res-result'>"
            f"<div class='result-heading'>ค่าทำนายความสามารถในการดูดซับ CO2 (ที่ 1 bar, {inputs['meas_temp']} °C) · "
            f"<span class='mono-inline'>±{res['q_hat_80']:.2f}</span></div>"
            "<div class='uptake-row'>"
            f"<span class='uptake-num'>{uptake:.2f}</span>"
            f"<span class='uptake-unit'>{mmol_tip}</span>"
            "</div>"
            f"<div class='uptake-caption'>เทียบเท่าน้ำหนักแก๊ส <span class='mono-inline'>{res['uptake_mg_g']:.1f} mg/g</span> ถ่านกัมมันต์</div>"
            "<div class='ci-box'>"
            "<div class='ci-top'>"
            f"<span class='ci-label'>{ci_tip}</span>"
            f"<span class='ci-range'>{ci_low:.2f} – {ci_high:.2f} mmol/g</span>"
            "</div>"
            "<div class='ci-track'>"
            f"<div class='ci-band' style='left:{left_pct:.1f}%; width:{width_pct:.1f}%;'></div>"
            f"<div class='ci-point' style='left:{point_pct:.1f}%;'></div>"
            "</div>"
            "<div class='ci-scale'><span>0.0</span><span>2.5</span><span>5.0</span><span>7.5</span><span>10.0 mmol/g</span></div>"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        pal = STATUS_PALETTE.get(res["status_tier"], STATUS_PALETTE["high"])
        if res["ood_reasons"]:
            items_html = "".join(f"<li>{html.escape(reason)}</li>" for reason in res["ood_reasons"])
            reasons_block = f"<ul class='ood-list' style='color:{pal['note_color']};'>{items_html}</ul>"
        else:
            reasons_block = (
                f"<div style='font-size:0.84rem; color:{pal['note_color']}; margin-top:0.3rem;'>"
                "สภาวะการสังเคราะห์ทั้งหมดอยู่ในช่วงที่มีข้อมูลงานวิจัยรองรับอย่างเพียงพอ</div>"
            )

        ood_reasons = res.get("ood_reasons", [])
        if res["status_tier"] == "ood":
            range_label = "Range Check: นอกช่วงฝึก"
        elif res["status_tier"] == "medium" or any(
            ("ใกล้ขอบ" in r or "ตัวอย่าง" in r) for r in ood_reasons
        ):
            range_label = "Range Check: ใกล้ขอบช่วงฝึก"
        else:
            range_label = "Range Check: อยู่ในช่วงฝึก"

        range_tip_html = _tooltip_html(
            range_label,
            "ตรวจสอบว่าค่าสภาวะที่กรอกอยู่ในช่วงต่ำสุด–สูงสุด (min–max) ของงานวิจัยที่ใช้ฝึกโมเดลหรือไม่",
            align="right",
        )

        st.markdown(
            f"<div class='conf-banner' style='background:{pal['bg']}; border:1px solid {pal['border']}; border-left:4px solid {pal['color']};'>"
            "<div class='conf-header'>"
            f"<span class='conf-status' style='color:{pal['color']};'>{html.escape(res['status_label'])}</span>"
            f"<span class='conf-dist'>{range_tip_html}</span>"
            "</div>"
            f"{reasons_block}"
            "</div>",
            unsafe_allow_html=True,
        )

        shap_items = _filter_shap_items(res["shap_items"])
        max_abs = max(max((abs(s["impact"]) for s in shap_items), default=0.5), 0.25)
        bar_rows: list[str] = []
        bullet_rows: list[str] = []

        for item in shap_items:
            imp = float(item["impact"])
            span = min(48.0, (abs(imp) / max_abs) * 48.0)
            if imp >= 0:
                bar_el = f"<div class='shap-bar-pos' style='width:{span:.1f}%;'></div>"
                imp_color = "#1F4D36"
            else:
                bar_el = f"<div class='shap-bar-neg' style='left:{50.0 - span:.1f}%; width:{span:.1f}%;'></div>"
                imp_color = "#8C7238"

            bar_rows.append(
                "<div class='shap-row'>"
                f"<div class='shap-feat'>{html.escape(item['label'])}</div>"
                f"<div class='shap-bar-wrap'><div class='shap-zero'></div>{bar_el}</div>"
                f"<div class='shap-imp' style='color:{imp_color};'>{imp:+.2f}</div>"
                "</div>"
            )
            if item.get("reason"):
                bullet_rows.append(f"<li>{html.escape(item['reason'])}</li>")

        shap_tip = _tooltip_html(
            "การอธิบายผลรายตัวแปร (SHAP)",
            "SHAP แสดงให้เห็นว่าตัวแปรแต่ละตัวดันค่าทำนายขึ้น (แท่งสีเขียว) หรือดึงค่าลง (แท่งสีทองหม่น) กี่ mmol/g เมื่อเทียบกับค่ามัธยฐานของกลุ่ม",
            align="left",
        )
        st.markdown(
            "<div class='shap-panel'>"
            f"<div class='shap-title'>{shap_tip}</div>"
            f"<div class='shap-sub'>เทียบจากค่าฐานอ้างอิง <span class='mono-inline'>{res['base_value']:.2f} mmol/g</span> "
            "(สีเขียวทางขวาเพิ่มค่าการดูดซับ สีทองหม่นทางซ้ายลดค่าการดูดซับ)</div>"
            f"{''.join(bar_rows)}"
            f"<ul class='shap-bullets'>{''.join(bullet_rows)}</ul>"
            "</div>",
            unsafe_allow_html=True,
        )

        level2_items = tuple(sorted((k, float(v)) for k, v in level2_inputs.items()))
        sweep_pts = _get_temp_sweep_curve(
            crop_name=str(inputs["crop_name"]),
            activator=str(inputs["activator"]),
            ratio=float(inputs["ratio"]),
            carb_temp=int(inputs["carb_temp"]),
            act_time=float(inputs["act_time"]),
            n_doped=bool(inputs["n_doped"]),
            meas_temp=int(inputs["meas_temp"]),
            level=int(selected_level),
            level2_items=level2_items,
        )
        st.markdown(
            _render_temp_sweep_card_html(
                curve_pts=sweep_pts,
                selected_act_temp=int(inputs["act_temp"]),
                selected_uptake=float(uptake),
                selected_ci_low=float(ci_low),
                selected_ci_high=float(ci_high),
            ),
            unsafe_allow_html=True,
        )

        pred_pdf_bytes = pdf_report.build_predict_pdf(inputs, res)
        pred_csv_bytes = _rows_to_csv_bytes(
            headers=[
                "ชีวมวล",
                "สารกระตุ้น",
                "อัตราส่วน",
                "อุณหภูมิคาร์บอไนซ์_C",
                "อุณหภูมิกระตุ้น_C",
                "เวลากระตุ้น_ชม",
                "เติมไนโตรเจน",
                "อุณหภูมิวัดผล_C",
                "CO2_uptake_mmol_g",
                "CO2_uptake_mg_g",
                "CI80_low",
                "CI80_high",
                "สถานะความเชื่อมั่น",
                "เหตุผล_OOD",
                "ปัจจัย_SHAP_หลัก",
            ],
            rows=[
                [
                    inputs["crop_name"],
                    inputs["activator"],
                    inputs["ratio"],
                    inputs["carb_temp"],
                    inputs["act_temp"],
                    inputs["act_time"],
                    "เติม" if inputs["n_doped"] else "ไม่เติม",
                    inputs["meas_temp"],
                    res["uptake_mmol_g"],
                    res["uptake_mg_g"],
                    res["ci80_low"],
                    res["ci80_high"],
                    res["status_label"],
                    " | ".join(res["ood_reasons"]) if res["ood_reasons"] else "อยู่ในขอบเขตข้อมูลฝึก",
                    " | ".join(f"{s['label']} ({s['impact']:+.2f})" for s in shap_items),
                ]
            ],
        )
        dl1, dl2 = st.columns(2, gap="medium")
        with dl1:
            st.download_button(
                label="ดาวน์โหลดรายงาน (.pdf)",
                data=pred_pdf_bytes,
                file_name="co2_screening_report.pdf",
                mime="application/pdf",
                key="pred_download_pdf",
                use_container_width=True,
                help="ดาวน์โหลดรายงานสรุปผลการคัดกรองฉบับสมบูรณ์เป็นไฟล์ PDF",
            )
        with dl2:
            st.download_button(
                label="ดาวน์โหลดตารางผล (.csv)",
                data=pred_csv_bytes,
                file_name=f"co2_prediction_{inputs['meas_temp']}C.csv",
                mime="text/csv",
                key="pred_download_csv",
                use_container_width=True,
                help="ดาวน์โหลดค่าตัวแปรตั้งต้น ค่าทำนาย ช่วงทำนาย 80% และคะแนน SHAP เป็นไฟล์ CSV (รองรับภาษาไทยใน Excel)",
            )

        # Phone screens stack the columns, so the result card ends up far below the inputs.
        # Pin a compact result bar to the bottom of the screen (phones only) so slider changes are visible.
        lab_mode_label = "มีผลแล็บ" if int(selected_level) == 2 else "สภาวะการผลิต"
        st.markdown(
            "<style>"
            ".mobile-result-bar{display:none;}"
            "@media (max-width: 640px){"
            ".mobile-result-bar{display:flex; position:fixed; left:0; right:0; bottom:0; z-index:999990;"
            "align-items:center; justify-content:space-between; gap:0.6rem;"
            "padding:0.55rem 0.9rem calc(0.55rem + env(safe-area-inset-bottom));"
            "background:#23533A; color:#FFFFFF; box-shadow:0 -4px 14px rgba(0,0,0,0.18);"
            "font-size:0.82rem; line-height:1.3;}"
            ".mobile-result-bar .mrb-num{font-size:1.25rem; font-weight:700; font-family:monospace;}"
            ".mobile-result-bar .mrb-sub{opacity:0.85; font-size:0.74rem;}"
            ".mobile-result-bar a{color:#FFFFFF !important; text-decoration:underline; white-space:nowrap;}"
            "[data-testid='stMainBlockContainer']{padding-bottom:5.5rem !important;}"
            "}"
            "</style>"
            "<div class='mobile-result-bar'>"
            "<div>"
            f"<div>ค่าทำนาย <span class='mrb-num'>{uptake:.2f}</span> mmol/g</div>"
            f"<div class='mrb-sub'>ช่วง 80% {ci_low:.2f}–{ci_high:.2f} · {lab_mode_label}</div>"
            "</div>"
            "<a href='#res-result'>ดูรายละเอียด ↓</a>"
            "</div>",
            unsafe_allow_html=True,
        )


def _render_researcher_recommend_tab() -> None:
    _restore_widget_state("_recommend_state_backup", _RECOMMEND_WIDGET_KEYS)
    crop_names = [c["name"] for c in ui_data.FARMER_CROPS]

    with st.container(key="rec_filter_panel"):
        st.markdown("<div class='panel-heading'>ข้อจำกัดของห้องปฏิบัติการสำหรับการค้นหาสภาวะเหมาะสม</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            rec_crop = st.selectbox(
                "ชีวมวลตั้งต้น",
                options=crop_names,
                format_func=ui_data.crop_display_label,
                key="res_rec_crop",
                help="เลือกชีวมวลเกษตรตั้งต้นที่ต้องการค้นหา 5 สูตรการผลิตที่มีค่าดูดซับ CO2 สูงสุด",
            )
            _render_crop_note_box(rec_crop)
            default_rec_acts = [a for a in ("KOH", "K2CO3", "H3PO4") if a in ui_data.ACTIVATOR_LIST]
            if "res_rec_acts" in st.session_state:
                st.session_state["res_rec_acts"] = [
                    a for a in st.session_state["res_rec_acts"] if a in ui_data.ACTIVATOR_LIST
                ]
            rec_acts = st.multiselect(
                "สารกระตุ้นที่มีในห้องปฏิบัติการ",
                options=ui_data.ACTIVATOR_LIST,
                default=default_rec_acts,
                key="res_rec_acts",
                help="เลือกสารกระตุ้นที่ห้องปฏิบัติการพร้อมใช้งาน ระบบจะจัดอันดับเฉพาะสูตรที่ใช้สารเหล่านี้",
            )
        with c2:
            rec_max_temp = st.slider(
                "อุณหภูมิสูงสุดของเตาเผา (°C)",
                min_value=500,
                max_value=850,
                value=800,
                step=50,
                format="%d °C",
                key="res_rec_max_temp",
                help="จำกัดเพดานอุณหภูมิสูงสุดของเตาเผา เพื่อไม่ให้ระบบแนะนำสภาวะที่เตาทำไม่ถึง",
            )
            rec_meas_temp = st.radio(
                "อุณหภูมิวัดผลอ้างอิง",
                options=[25, 0],
                format_func=lambda t: "25 °C (อุณหภูมิห้อง 298 K)" if t == 25 else f"{t} °C (273 K)",
                horizontal=True,
                key="res_rec_meas_temp",
                help="เลือกอุณหภูมิอ้างอิงสำหรับเปรียบเทียบค่าทำนายการดูดซับ CO2 (25 °C สำหรับใช้งานจริง หรือ 0 °C สำหรับเทียบงานวิจัย)",
            )
            rec_level = 1

    _backup_widget_state("_recommend_state_backup", _RECOMMEND_WIDGET_KEYS)

    current_params = {
        "crop_name": rec_crop,
        "max_temp": int(rec_max_temp),
        "activators": list(rec_acts),
        "meas_temp": int(rec_meas_temp),
        "level": int(rec_level),
    }

    if not rec_acts:
        st.warning("กรุณาเลือกสารกระตุ้นอย่างน้อย 1 ชนิด เพื่อจัดอันดับ 5 สภาวะที่เหมาะสมที่สุด")

    run_clicked = st.button(
        "เริ่มแนะนำสภาวะ",
        type="primary",
        key="rec_run_btn",
        use_container_width=True,
        disabled=not rec_acts,
    )

    if run_clicked and rec_acts:
        with st.spinner("กำลังค้นหาสภาวะที่เหมาะสมที่สุด (สูงสุด 5 สูตร)…"):
            top5 = ui_data.get_researcher_top5(
                crop_name=rec_crop,
                max_temp=int(rec_max_temp),
                activators=list(rec_acts),
                meas_temp=int(rec_meas_temp),
                level=int(rec_level),
            )
        st.session_state["rec_last_result"] = {
            "params": current_params,
            "top5": top5,
        }

    last_res = st.session_state.get("rec_last_result")
    if last_res is None:
        st.info("ตั้งค่าข้อจำกัดของห้องปฏิบัติการด้านบน แล้วกดปุ่ม «เริ่มแนะนำสภาวะ» เพื่อค้นหาสูตรที่เหมาะสมที่สุด (สูงสุด 5 สูตร)")
        return

    saved_params = last_res["params"]
    top5 = last_res["top5"]
    if saved_params != current_params:
        st.caption("ค่าตัวแปรตั้งต้นมีการเปลี่ยนแปลง กรุณากดปุ่ม «เริ่มแนะนำสภาวะ» เพื่อคำนวณผลลัพธ์ใหม่")

    if not top5:
        st.info("ไม่พบสภาวะในขอบเขตข้อมูลฝึกภายใต้ข้อจำกัดนี้ ลองเพิ่มอุณหภูมิสูงสุดของเตาเผาหรือเลือกสารกระตุ้นเพิ่มเติม")
        return

    disp_crop = saved_params["crop_name"]
    disp_max_temp = saved_params["max_temp"]
    disp_meas_temp = saved_params["meas_temp"]
    n_rows = len(top5)

    st.markdown(
        f"<div style='font-size:0.98rem; font-weight:600; color:#16211B; margin:0.5rem 0 0.35rem 0;'>"
        f"{n_rows} สภาวะการผลิตที่เหมาะสมที่สุดสำหรับ {html.escape(disp_crop)} (ไม่เกิน {disp_max_temp} °C, วัดที่ {disp_meas_temp} °C)"
        "</div>",
        unsafe_allow_html=True,
    )
    if len(top5) >= 2:
        spread = float(top5[0]["uptake_mmol_g"]) - float(top5[-1]["uptake_mmol_g"])
        half_width = max((float(r["ci80_high"]) - float(r["ci80_low"])) / 2.0 for r in top5)
        spread_note = (
            f"หมายเหตุ: อันดับ 1 ({top5[0]['uptake_mmol_g']:.2f}) กับอันดับ {n_rows} ({top5[-1]['uptake_mmol_g']:.2f}) "
            f"ต่างกัน {spread:.2f} mmol/g ซึ่งน้อยกว่าความกว้างครึ่งช่วงทำนาย (±{half_width:.2f} mmol/g) · "
            if spread < half_width
            else ""
        )
        st.caption(
            f"{spread_note}โหมดแนะนำประเมินจากสภาวะการผลิต (ไม่มีผลแล็บ) โดยเรียงสูตรที่น่าเชื่อถือขึ้นก่อน — ใช้คัดกรองก่อนทดลอง ไม่ใช่แทนการวัดจริง"
        )

    rows_html: list[str] = []
    for r in top5:
        row_cls = " class='row-highlight'" if r["rank"] == 1 else ""
        n_txt = r.get("n_doped_text") or ("เติม" if r["n_doped"] else "ไม่เติม")
        row_half_width = (float(r["ci80_high"]) - float(r["ci80_low"])) / 2.0
        conf_html = (
            f"<span style='color:#B45309; font-weight:600;'>{html.escape(r['confidence'])}</span>"
            if r["confidence"] == "ช่วงกว้าง ควรระวัง"
            else html.escape(r["confidence"])
        )
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td class='num'>{r['rank']}</td>"
            f"<td><strong>{html.escape(r['activator'])}</strong></td>"
            f"<td class='num'>{html.escape(r['ratio_str'])}</td>"
            f"<td class='num'>{r['act_temp']} °C</td>"
            f"<td class='num'>{r['act_time']:.1f} ชม.</td>"
            f"<td>{n_txt}</td>"
            f"<td class='num'><strong>{r['uptake_mmol_g']:.2f}</strong></td>"
            f"<td class='num'>{r['ci80_low']:.2f}–{r['ci80_high']:.2f} (±{row_half_width:.2f})</td>"
            f"<td>{conf_html}</td>"
            "</tr>"
        )

    table_html = (
        "<div class='table-wrap'>"
        "<table class='ed-table'>"
        "<thead><tr>"
        "<th class='num'>อันดับ</th>"
        "<th>สารกระตุ้น</th>"
        "<th class='num'>อัตราส่วน</th>"
        "<th class='num'>อุณหภูมิกระตุ้น</th>"
        "<th class='num'>เวลา</th>"
        "<th>ไนโตรเจน</th>"
        "<th class='num'>ค่าทำนาย (mmol/g)</th>"
        "<th class='num'>ช่วงทำนาย 80%</th>"
        "<th>ความเชื่อมั่น</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    table_notes: list[str] = []
    if any(len(r.get("merged_activators") or []) > 1 for r in top5):
        table_notes.append(
            "สารกระตุ้นแบบ «A หรือ B» หมายถึงเลือกใช้ตัวใดตัวหนึ่ง (ไม่ต้องผสมกัน) "
            "โมเดลทำนายได้ค่าเท่ากันเพราะข้อมูลฝึกของสารเหล่านี้มีน้อย"
        )
    if any(r.get("n_either") for r in top5):
        table_notes.append(
            "ไนโตรเจน «เลือกได้» หมายถึงจะเติมหรือไม่เติมไนโตรเจนก็ได้ เพราะสูตรเดียวกันให้ค่าทำนายต่างกันไม่เกิน 0.05 mmol/g "
            "จึงรวมไว้แถวเดียว"
        )
    if n_rows < 5:
        table_notes.append(
            f"พบสูตรที่ให้ผลต่างกันจริง {n_rows} สูตร สูตรอื่นภายใต้ข้อจำกัดนี้ให้ค่าทำนายซ้ำกับสูตรในตาราง "
            "ลองเพิ่มอุณหภูมิสูงสุดของเตาหรือเลือกสารกระตุ้นเพิ่มเพื่อดูตัวเลือกอื่น"
        )
    for note in table_notes:
        st.caption(note)

    rec_csv_bytes = _rows_to_csv_bytes(
        headers=[
            "rank",
            "biomass",
            "activator",
            "ratio_str",
            "act_temp_C",
            "act_time_h",
            "n_doped",
            "meas_temp_C",
            "predicted_mmol_g",
            "predicted_mg_g",
            "ci80_low",
            "ci80_high",
            "confidence",
            "reason",
        ],
        rows=[
            [
                r["rank"],
                disp_crop,
                r["activator"],
                r["ratio_str"],
                r["act_temp"],
                r["act_time"],
                r.get("n_doped_text") or ("เติม" if r["n_doped"] else "ไม่เติม"),
                disp_meas_temp,
                r["uptake_mmol_g"],
                r["uptake_mg_g"],
                r["ci80_low"],
                r["ci80_high"],
                r["confidence"],
                r["reason"],
            ]
            for r in top5
        ],
    )
    rec_pdf_bytes = pdf_report.build_recommend_pdf(disp_crop, disp_max_temp, disp_meas_temp, top5)
    dl1, dl2 = st.columns(2, gap="medium")
    with dl1:
        st.download_button(
            label=f"ดาวน์โหลดรายงาน {n_rows} สภาวะแนะนำ (.pdf)",
            data=rec_pdf_bytes,
            file_name=f"co2_top5_recommendations_{disp_meas_temp}C.pdf",
            mime="application/pdf",
            key="rec_download_pdf",
            use_container_width=True,
            help="ดาวน์โหลดรายงานสภาวะการผลิตที่เหมาะสมที่สุดพร้อมช่วงทำนาย 80% และเหตุผลเชิงกลไกเป็นไฟล์ PDF",
        )
    with dl2:
        st.download_button(
            label=f"ดาวน์โหลดตาราง {n_rows} สภาวะแนะนำ (.csv)",
            data=rec_csv_bytes,
            file_name=f"co2_top5_recommendations_{disp_meas_temp}C.csv",
            mime="text/csv",
            key="rec_download_csv",
            use_container_width=True,
            help="ดาวน์โหลดตารางสภาวะการผลิตที่เหมาะสมที่สุดพร้อมช่วงทำนาย 80% และเหตุผลเชิงกลไกเป็นไฟล์ CSV",
        )

    for r in top5:
        label = (
            f"อันดับ {r['rank']}: {r['activator']} ที่ {r['act_temp']} °C "
            f"(อัตราส่วน {r['ratio_str']}, ทำนาย {r['uptake_mmol_g']:.2f} mmol/g)"
        )
        with st.expander(label, expanded=(r["rank"] == 1)):
            st.markdown(
                f"**เหตุผลเชิงกลไก (ข้อมูลทั่วไปจากงานวิจัย ไม่ใช่ผลจากโมเดล):** {r['reason']}\n\n"
                f"**ค่าเทียบเท่าน้ำหนัก:** `{r['uptake_mg_g']:.1f} mg CO2 / g` "
                f"(ช่วงทำนาย 80% `{r['ci80_low']:.2f} – {r['ci80_high']:.2f} mmol/g`)"
            )


def _render_benchmark_tab() -> None:
    """Render real training evaluation, P0-P3 benchmarks, SHAP importances, and training ranges."""
    info = ui_data.get_model_summary()
    p3_rows = ui_data.get_p3_summary()

    st.markdown(
        "<div style='font-size:1.02rem; font-weight:600; color:#16211B; margin:0.2rem 0 0.6rem 0;'>"
        "สรุปผลโมเดลที่ฝึกจริง (สภาวะการผลิตล้วน · รวมผลแล็บ)"
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    for col, lv_key, title in (
        (c1, "level1", "Random Forest (Synthesis-Only)"),
        (c2, "level2", "Random Forest (Synthesis + Pore/Char)"),
    ):
        meta = info.get(lv_key, {})
        with col:
            st.markdown(
                "<div class='result-sheet'>"
                f"<div class='result-heading'>{html.escape(title)}</div>"
                f"<div style='font-size:0.88rem; color:#2C3A32; line-height:1.6;'>"
                f"<strong>ระยะครึ่งช่วงทำนาย 80% (ฐานอ้างอิง):</strong> <span class='mono-inline'>±{meta.get('q_hat_80', 0):.2f} mmol/g</span><br>"
                f"<strong>Calibration n / DOI:</strong> <span class='mono-inline'>{meta.get('calibration_n', '-')}</span> / "
                f"<span class='mono-inline'>{meta.get('calibration_doi_count', '-')}</span> (Train DOI: {meta.get('training_doi_count', '-')})<br>"
                f"<strong>Numeric features:</strong> <span class='mono-inline'>{len(meta.get('kept_num_cols', []))}</span> · "
                f"<strong>Categorical:</strong> <span class='mono-inline'>{len(meta.get('cat_cols', []))}</span>"
                "</div></div>",
                unsafe_allow_html=True,
            )

    if p3_rows:
        st.markdown(
            "<div style='font-size:0.98rem; font-weight:600; color:#16211B; margin:0.9rem 0 0.5rem 0;'>"
            "ผลการประเมินชุดทดสอบล็อกเวลา (P3 Holdout · n=58)"
            "</div>",
            unsafe_allow_html=True,
        )
        p3_html_rows = "".join(
            "<tr>"
            f"<td><strong>{html.escape(str(r.get('Level', '')))}</strong></td>"
            f"<td>{html.escape(str(r.get('Best_Model', '')))}</td>"
            f"<td class='num'>{float(r['P3_R2']):.4f}</td>"
            f"<td class='num'>{float(r['P3_RMSE']):.4f}</td>"
            f"<td class='num'>{float(r['P3_MAE']):.4f}</td>"
            f"<td class='num'>{float(r['P3_Spearman_rho']):.4f}</td>"
            f"<td class='num'>{float(r['P3_PICP_80']):.4f}</td>"
            f"<td class='num'>{float(r['P3_MPIW_80']):.4f}</td>"
            "</tr>"
            for r in p3_rows
        )
        st.markdown(
            "<div class='table-wrap'><table class='ed-table'><thead><tr>"
            "<th>Level</th><th>Best Model</th><th class='num'>R²</th><th class='num'>RMSE</th>"
            "<th class='num'>MAE</th><th class='num'>Spearman ρ</th><th class='num'>PICP 80%</th><th class='num'>MPIW 80%</th>"
            f"</tr></thead><tbody>{p3_html_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    bench_level = st.radio(
        "เลือกระดับข้อมูลสำหรับตาราง Benchmark, SHAP และขอบเขตข้อมูลฝึก",
        options=[1, 2],
        format_func=lambda lv: "สภาวะการผลิตล้วน (Random Forest)" if lv == 1 else "รวมผลแล็บ (Random Forest)",
        horizontal=True,
        key="bench_level_radio",
    )
    bench_label = "สภาวะการผลิตล้วน" if int(bench_level) == 1 else "รวมผลแล็บ"

    bench_rows = ui_data.get_benchmark_rows(level=int(bench_level))
    if bench_rows:
        b_html_rows = "".join(
            "<tr>"
            f"<td><strong>{html.escape(r['model'])}</strong></td>"
            f"<td class='num'>{html.escape(r['p0_random'])}</td>"
            f"<td class='num'>{html.escape(r['p1_group_doi'])}</td>"
            f"<td class='num'>{html.escape(r['p2_leave_biomass'])}</td>"
            f"<td class='num'>{html.escape(r['p3_temporal'])}</td>"
            f"<td class='num'>{html.escape(r['leakage_gap'])}</td>"
            "</tr>"
            for r in bench_rows
        )
        st.markdown(
            "<div style='font-size:0.96rem; font-weight:600; color:#16211B; margin:0.8rem 0 0.4rem 0;'>"
            f"ผลเปรียบเทียบ 7 โมเดล (P0 / P1 / P2 / P3 · {bench_label})"
            "</div>"
            "<div class='table-wrap'><table class='ed-table'><thead><tr>"
            "<th>Model</th><th class='num'>P0 Random R²</th><th class='num'>P1 Group-DOI R²</th>"
            "<th class='num'>P2 Leave-Biomass R²</th><th class='num'>P3 Holdout R²</th><th class='num'>Leakage Gap</th>"
            f"</tr></thead><tbody>{b_html_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    s_col, r_col = st.columns(2, gap="medium")
    with s_col:
        shap_rows = ui_data.get_shap_global(level=int(bench_level), top_n=8)
        s_html = "".join(
            f"<tr><td>{html.escape(str(r['feature']))}</td><td class='num'>{float(r['mean_abs_shap']):.4f}</td></tr>"
            for r in shap_rows
        )
        st.markdown(
            f"<div style='font-size:0.96rem; font-weight:600; color:#16211B; margin:0.8rem 0 0.4rem 0;'>"
            f"Top Global SHAP ({bench_label})</div>"
            "<div class='table-wrap'><table class='ed-table'><thead><tr>"
            "<th>Feature</th><th class='num'>Mean |SHAP|</th>"
            f"</tr></thead><tbody>{s_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )
    with r_col:
        range_rows = ui_data.get_training_scope_rows(level=int(bench_level))
        r_html = "".join(
            f"<tr><td>{html.escape(r['parameter'])}</td><td class='num'>{html.escape(str(r.get('min_max', r.get('supported_range', ''))))}</td><td>{html.escape(r['unit'])}</td></tr>"
            for r in range_rows
        )
        st.markdown(
            f"<div style='font-size:0.96rem; font-weight:600; color:#16211B; margin:0.8rem 0 0.4rem 0;'>"
            f"ขอบเขตตัวแปรฝึกจริง ({bench_label})</div>"
            "<div class='table-wrap'><table class='ed-table'><thead><tr>"
            "<th>Parameter</th><th class='num'>Range</th><th>Unit</th>"
            f"</tr></thead><tbody>{r_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )


def _switch_mode(target_mode: str) -> None:
    current = st.session_state.get("active_mode", MODE_PREDICT)
    if current == target_mode:
        return
    if current == MODE_PREDICT:
        _backup_widget_state("_predict_state_backup", _PREDICT_WIDGET_KEYS)
    else:
        _backup_widget_state("_recommend_state_backup", _RECOMMEND_WIDGET_KEYS)
    st.session_state["active_mode"] = target_mode


def main() -> None:
    st.set_page_config(
        page_title="ระบบคัดกรองถ่านกัมมันต์ดูดซับ CO2",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()
    _render_masthead()

    if "active_mode" not in st.session_state:
        st.session_state["active_mode"] = MODE_PREDICT
    active_mode = st.session_state["active_mode"]

    with st.container(key="mode_nav"):
        col_m1, col_m2 = st.columns(2, gap="small")
        with col_m1:
            st.button(
                MODE_PREDICT,
                key="mode_btn_predict",
                type="primary" if active_mode == MODE_PREDICT else "secondary",
                use_container_width=True,
                on_click=_switch_mode,
                args=(MODE_PREDICT,),
            )
        with col_m2:
            st.button(
                MODE_RECOMMEND,
                key="mode_btn_recommend",
                type="primary" if active_mode == MODE_RECOMMEND else "secondary",
                use_container_width=True,
                on_click=_switch_mode,
                args=(MODE_RECOMMEND,),
            )

    if active_mode == MODE_PREDICT:
        _render_researcher_predict_tab()
    else:
        _render_researcher_recommend_tab()


if __name__ == "__main__":
    main()
