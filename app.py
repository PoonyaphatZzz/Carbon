"""ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์จากชีวมวลเหลือทิ้งทางการเกษตร
โครงงานวิทยาศาสตร์ YSC 2027 รหัส 29YCSC01720T
โรงเรียนวิทยาศาสตร์จุฬาภรณราชวิทยาลัย ลพบุรี
"""

from __future__ import annotations

import base64
from datetime import datetime
import html
from pathlib import Path

import streamlit as st

import mock_engine

APP_DIR = Path(__file__).resolve().parent
BG_IMAGE_PATH = APP_DIR / "assets" / "bg_real.jpg"
CUSTOM_PRESET_LABEL = "กำหนดสภาวะเองตามการทดลอง"
CO2_MOLAR_MASS = 44.01  # g/mol -> mmol/g * 44.01 = mg/g

CONFIDENCE_PALETTE = {
    "high": {
        "color": "#1E6B43",
        "bg": "#EDF7F1",
        "border": "#B8DEC7",
        "tag": "อยู่ในขอบเขตข้อมูลฝึก",
    },
    "medium": {
        "color": "#9A6700",
        "bg": "#FEF7E6",
        "border": "#ECD49B",
        "tag": "ใกล้ขอบเขตข้อมูลฝึก",
    },
    "ood": {
        "color": "#B42318",
        "bg": "#FDF0EF",
        "border": "#EFC0BC",
        "tag": "นอกขอบเขตข้อมูลฝึก",
    },
}


@st.cache_data(show_spinner=False)
def _encode_image_base64(path_str: str, mtime_ns: int) -> str:
    del mtime_ns  # cache invalidation key
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _get_background_base64() -> str | None:
    try:
        if BG_IMAGE_PATH.is_file():
            stat = BG_IMAGE_PATH.stat()
            if stat.st_size > 1024:
                return _encode_image_base64(str(BG_IMAGE_PATH), stat.st_mtime_ns)
    except OSError:
        return None
    return None


def _inject_styles() -> None:
    bg_b64 = _get_background_base64()
    if bg_b64:
        backdrop_rule = (
            'background-image: linear-gradient(180deg, rgba(24, 29, 25, 0.30) 0%, '
            'rgba(20, 25, 22, 0.44) 100%), '
            f'url("data:image/jpeg;base64,{bg_b64}");'
        )
    else:
        backdrop_rule = (
            "background: linear-gradient(180deg, #3A423B 0%, #2B322D 100%);"
        )

    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');

:root {{
    --paper-bg: #FAFAF8;
    --card-bg: #FFFFFF;
    --subtle-bg: #F2F4F1;
    --ink-primary: #1C201E;
    --ink-secondary: #434D47;
    --ink-muted: #58635C;
    --border-line: #E2E5E2;
    --border-strong: #CCD3CD;
    --forest: #23533A;
    --forest-dark: #1A3F2C;
    --font-thai: 'IBM Plex Sans Thai', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}

.stApp {{
    background: transparent !important;
    color: var(--ink-primary);
    font-family: var(--font-thai);
}}

.stApp::before {{
    content: "";
    position: fixed;
    inset: -28px;
    {backdrop_rule}
    background-size: cover;
    background-position: center center;
    background-repeat: no-repeat;
    filter: blur(14px) saturate(0.94);
    transform: scale(1.04);
    z-index: 0;
    pointer-events: none;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    height: 1.5rem;
}}

[data-testid="stAppDeployButton"],
[data-testid="collapsedControl"] {{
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
    max-width: 1080px !important;
    margin: 1.25rem auto 2.5rem auto !important;
    padding: 2rem 2.4rem 2.2rem 2.4rem !important;
    background: rgba(250, 250, 248, 0.965) !important;
    border: 1px solid rgba(216, 221, 216, 0.95);
    border-radius: 6px;
    box-shadow: 0 10px 30px rgba(15, 20, 17, 0.22);
}}

h1, h2, h3, h4, p, li, label, input, button, td, th,
[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],
[data-baseweb="tab"],
[data-baseweb="select"] {{
    font-family: var(--font-thai);
    color: var(--ink-primary);
}}

[data-testid="stIconMaterial"],
.material-symbols-rounded {{
    font-family: "Material Symbols Rounded" !important;
}}

/* Masthead */
.lab-masthead {{
    border-bottom: 1px solid var(--border-line);
    padding-bottom: 1.05rem;
    margin-bottom: 1rem;
}}
.lab-title {{
    font-size: 1.52rem;
    font-weight: 600;
    line-height: 1.38;
    color: var(--ink-primary);
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.01em;
}}
.lab-meta {{
    font-size: 0.91rem;
    color: var(--ink-secondary);
    margin: 0 0 0.28rem 0;
    line-height: 1.5;
}}
.lab-code {{
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--forest);
    background: #EAF1EC;
    border: 1px solid #C9DBD0;
    padding: 0.08rem 0.45rem;
    border-radius: 3px;
}}
.lab-desc {{
    font-size: 0.87rem;
    color: var(--ink-muted);
    margin: 0;
    line-height: 1.55;
}}

/* Tabs */
[data-baseweb="tab-list"] {{
    gap: 1.6rem !important;
    border-bottom: 1px solid var(--border-line) !important;
    background: transparent !important;
    padding-bottom: 0 !important;
}}
[data-baseweb="tab"] {{
    height: 2.75rem !important;
    padding: 0.4rem 0.15rem !important;
    font-size: 0.98rem !important;
    font-weight: 500 !important;
    color: var(--ink-secondary) !important;
    background: transparent !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--forest) !important;
    font-weight: 600 !important;
}}
[data-baseweb="tab-highlight"] {{
    background-color: var(--forest) !important;
    height: 2px !important;
}}

/* Form controls */
[data-testid="stWidgetLabel"] p {{
    font-size: 0.91rem !important;
    font-weight: 500 !important;
    color: var(--ink-primary) !important;
}}
[data-baseweb="select"] > div {{
    background-color: var(--card-bg) !important;
    border-color: var(--border-strong) !important;
    border-radius: 4px !important;
}}
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {{
    font-family: var(--font-mono) !important;
}}

/* Step & Result panels */
.step-header {{
    font-size: 0.97rem;
    font-weight: 600;
    color: var(--forest);
    border-bottom: 1px solid var(--border-line);
    padding-bottom: 0.38rem;
    margin: 0.2rem 0 0.7rem 0;
}}
.preset-note {{
    font-size: 0.84rem;
    color: var(--ink-muted);
    margin-top: 0.15rem;
}}
.result-sheet {{
    background: var(--card-bg);
    border: 1px solid var(--border-line);
    border-top: 3px solid var(--forest);
    border-radius: 5px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.9rem;
}}
.result-heading {{
    font-size: 0.90rem;
    font-weight: 500;
    color: var(--ink-secondary);
    margin: 0 0 0.35rem 0;
}}
.uptake-row {{
    display: flex;
    align-items: baseline;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-bottom: 0.2rem;
}}
.uptake-num {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 2.35rem;
    font-weight: 600;
    color: var(--ink-primary);
    line-height: 1.1;
}}
.uptake-unit {{
    font-family: var(--font-mono);
    font-size: 1.02rem;
    font-weight: 500;
    color: var(--forest);
}}
.uptake-caption {{
    font-size: 0.87rem;
    color: var(--ink-muted);
    margin: 0 0 0.9rem 0;
}}
.mono-val {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}}

/* Interval box */
.ci-box {{
    background: var(--subtle-bg);
    border: 1px solid var(--border-line);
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
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--ink-secondary);
}}
.ci-range {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink-primary);
}}
.ci-track {{
    position: relative;
    height: 8px;
    background: #DFE4DF;
    border-radius: 3px;
    overflow: hidden;
}}
.ci-band {{
    position: absolute;
    top: 0;
    bottom: 0;
    background: #8FB39E;
    border-radius: 2px;
}}
.ci-point {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: var(--forest-dark);
}}
.ci-scale {{
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--ink-muted);
    margin-top: 0.28rem;
}}

/* Confidence banner */
.conf-banner {{
    border-radius: 5px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.9rem;
}}
.conf-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    flex-wrap: wrap;
}}
.conf-status {{
    font-size: 0.94rem;
    font-weight: 600;
}}
.conf-dist {{
    font-family: var(--font-mono);
    font-size: 0.80rem;
    color: var(--ink-secondary);
}}
.ood-list {{
    margin: 0.5rem 0 0 1.15rem;
    padding: 0;
    font-size: 0.87rem;
    line-height: 1.55;
}}
.ood-list li {{
    margin-bottom: 0.2rem;
}}

/* SHAP panel */
.shap-panel {{
    background: var(--card-bg);
    border: 1px solid var(--border-line);
    border-radius: 5px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 0.9rem;
}}
.shap-title {{
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin: 0 0 0.2rem 0;
}}
.shap-sub {{
    font-size: 0.83rem;
    color: var(--ink-muted);
    margin: 0 0 0.75rem 0;
}}
.shap-row {{
    display: grid;
    grid-template-columns: minmax(175px, 1.35fr) minmax(130px, 1.45fr) 74px;
    align-items: center;
    gap: 0.65rem;
    padding: 0.34rem 0;
    border-bottom: 1px solid #EFF1EF;
}}
.shap-row:last-child {{
    border-bottom: none;
}}
.shap-feat {{
    font-size: 0.84rem;
    color: var(--ink-primary);
    line-height: 1.35;
}}
.shap-feat-val {{
    color: var(--ink-muted);
    font-size: 0.80rem;
}}
.shap-bar-wrap {{
    position: relative;
    height: 12px;
    background: #F3F5F2;
    border-radius: 2px;
}}
.shap-zero {{
    position: absolute;
    left: 50%;
    top: -2px;
    bottom: -2px;
    width: 1px;
    background: #9AA59E;
}}
.shap-bar-pos {{
    position: absolute;
    top: 1px;
    bottom: 1px;
    left: 50%;
    background: #23533A;
    border-radius: 0 2px 2px 0;
}}
.shap-bar-neg {{
    position: absolute;
    top: 1px;
    bottom: 1px;
    background: #9E3B2E;
    border-radius: 2px 0 0 2px;
}}
.shap-imp {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.82rem;
    font-weight: 500;
    text-align: right;
}}
.shap-bullets {{
    margin: 0.75rem 0 0 1.15rem;
    padding: 0;
    font-size: 0.85rem;
    color: var(--ink-secondary);
    line-height: 1.6;
}}
.shap-bullets li {{
    margin-bottom: 0.25rem;
}}

/* Academic tables */
.lab-table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--border-line);
    border-radius: 5px;
    background: var(--card-bg);
    margin: 0.5rem 0 1rem 0;
}}
.lab-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}}
.lab-table th {{
    background: var(--subtle-bg);
    color: var(--ink-primary);
    font-weight: 600;
    text-align: left;
    padding: 0.62rem 0.8rem;
    border-bottom: 1px solid var(--border-strong);
}}
.lab-table td {{
    padding: 0.58rem 0.8rem;
    border-bottom: 1px solid #ECEFEC;
    color: var(--ink-primary);
    vertical-align: top;
}}
.lab-table tr:last-child td {{
    border-bottom: none;
}}
.lab-table td.num,
.lab-table th.num {{
    text-align: right;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}}
.lab-table td.gap-cell {{
    background: #FDF7E8;
    color: #7D5200;
    font-weight: 600;
}}
.lab-table tr.top-model td {{
    background: #F4F9F6;
}}
.lab-table tr.top-model td.gap-cell {{
    background: #FBF2DC;
}}

/* Notice banner */
.proto-note {{
    background: #F4F6F4;
    border: 1px solid var(--border-strong);
    border-left: 3px solid var(--forest);
    border-radius: 4px;
    padding: 0.72rem 0.95rem;
    font-size: 0.87rem;
    color: var(--ink-secondary);
    line-height: 1.55;
    margin-bottom: 1rem;
}}

/* Buttons */
[data-testid="stDownloadButton"] button {{
    background-color: var(--forest) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--forest-dark) !important;
    border-radius: 4px !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
    transition: background-color 150ms ease !important;
}}
[data-testid="stDownloadButton"] button p,
[data-testid="stDownloadButton"] button span {{
    color: #FFFFFF !important;
}}
[data-testid="stDownloadButton"] button:hover {{
    background-color: var(--forest-dark) !important;
}}
button:focus-visible,
input:focus-visible,
[tabindex]:focus-visible {{
    outline: 2px solid var(--forest) !important;
    outline-offset: 2px !important;
}}

/* Footer */
.lab-footer {{
    border-top: 1px solid var(--border-line);
    margin-top: 1.6rem;
    padding-top: 0.8rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.79rem;
    color: var(--ink-muted);
}}
.lab-footer a {{
    color: var(--forest);
    text-decoration: underline;
}}

/* Farmer / Easy Mode */
.farmer-intro {{
    background: var(--subtle-bg);
    border: 1px solid var(--border-line);
    border-radius: 5px;
    padding: 0.85rem 1.1rem;
    margin: 0.4rem 0 1.1rem 0;
    font-size: 0.93rem;
    color: var(--ink-secondary);
    line-height: 1.6;
}}
.farmer-card {{
    background: var(--card-bg);
    border: 1px solid var(--border-line);
    border-left: 4px solid var(--forest);
    border-radius: 5px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
}}
.farmer-card-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}}
.farmer-rank {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--forest);
}}
.farmer-badge {{
    display: inline-block;
    font-size: 0.84rem;
    font-weight: 600;
    padding: 0.16rem 0.62rem;
    border-radius: 3px;
    border: 1px solid;
}}
.farmer-headline {{
    font-size: 1.22rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin: 0 0 0.3rem 0;
    line-height: 1.4;
}}
.farmer-summary {{
    font-size: 0.88rem;
    color: var(--ink-muted);
    margin: 0 0 0.85rem 0;
}}
.farmer-steps {{
    margin: 0;
    padding: 0;
    list-style: none;
}}
.farmer-steps li {{
    font-size: 0.95rem;
    color: var(--ink-primary);
    line-height: 1.65;
    padding: 0.28rem 0;
    border-top: 1px dashed var(--border-line);
}}
.farmer-steps li:first-child {{
    border-top: none;
}}
.farmer-detail-bar {{
    margin-top: 0.9rem;
    padding: 0.72rem 0.95rem;
    background: var(--subtle-bg);
    border: 1px solid var(--border-line);
    border-radius: 4px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem 1.4rem;
    font-size: 0.88rem;
    color: var(--ink-secondary);
}}
.farmer-conf-pill {{
    display: inline-block;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.14rem 0.55rem;
    border-radius: 3px;
    border: 1px solid;
}}

@media (max-width: 768px) {{
    [data-testid="stMainBlockContainer"],
    .main .block-container {{
        margin: 0.5rem !important;
        padding: 1.2rem 1rem !important;
    }}
    .shap-row {{
        grid-template-columns: 1fr;
        gap: 0.25rem;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def _apply_preset_values(preset_name: str) -> None:
    cfg = mock_engine.PRESETS.get(preset_name)
    if not cfg:
        return
    st.session_state["pred_biomass"] = str(cfg["biomass"])
    st.session_state["pred_activator"] = str(cfg["activator"])
    st.session_state["pred_ratio"] = float(cfg["ratio"])
    st.session_state["pred_carb_temp"] = int(cfg["carb_temp"])
    st.session_state["pred_act_temp"] = int(cfg["act_temp"])
    st.session_state["pred_act_time"] = float(cfg["act_time"])
    st.session_state["pred_n_doped"] = bool(cfg["n_doped"])
    st.session_state["pred_meas_temp"] = int(cfg["meas_temp"])


def _init_predict_state() -> None:
    if "pred_initialized" in st.session_state:
        return
    first_preset = next(iter(mock_engine.PRESETS))
    st.session_state["selected_preset"] = first_preset
    _apply_preset_values(first_preset)
    st.session_state["pred_initialized"] = True


def _on_preset_selected() -> None:
    chosen = st.session_state.get("selected_preset", "")
    if chosen in mock_engine.PRESETS:
        _apply_preset_values(chosen)


def _on_manual_input_change() -> None:
    chosen = st.session_state.get("selected_preset", "")
    cfg = mock_engine.PRESETS.get(chosen)
    if not cfg:
        return
    matches = (
        st.session_state.get("pred_biomass") == cfg["biomass"]
        and st.session_state.get("pred_activator") == cfg["activator"]
        and abs(float(st.session_state.get("pred_ratio", 0.0)) - float(cfg["ratio"])) < 1e-6
        and int(st.session_state.get("pred_carb_temp", 0)) == int(cfg["carb_temp"])
        and int(st.session_state.get("pred_act_temp", 0)) == int(cfg["act_temp"])
        and abs(float(st.session_state.get("pred_act_time", 0.0)) - float(cfg["act_time"])) < 1e-6
        and bool(st.session_state.get("pred_n_doped")) == bool(cfg["n_doped"])
        and int(st.session_state.get("pred_meas_temp", 25)) == int(cfg["meas_temp"])
    )
    if not matches:
        st.session_state["selected_preset"] = CUSTOM_PRESET_LABEL


def _build_printable_report_html(inputs: dict, result: dict) -> str:
    uptake = result["uptake_mmol_g"]
    mg_g = uptake * CO2_MOLAR_MASS
    ci_low = result["ci80_low"]
    ci_high = result["ci80_high"]
    conf_key = result["confidence_level"]
    palette = CONFIDENCE_PALETTE.get(conf_key, CONFIDENCE_PALETTE["high"])
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    ood_items_html = ""
    if result["ood_reasons"]:
        li_rows = "".join(f"<li>{html.escape(r)}</li>" for r in result["ood_reasons"])
        ood_items_html = (
            "<div class='section-note'><strong>ข้อสังเกตด้านขอบเขตข้อมูลฝึก:</strong>"
            f"<ul>{li_rows}</ul></div>"
        )

    shap_rows_html = "".join(
        "<tr>"
        f"<td>{html.escape(item['feature'])}</td>"
        f"<td>{html.escape(item['value_str'])}</td>"
        f"<td class='num'>{item['impact']:+.2f}</td>"
        f"<td>{html.escape(item['sentence'])}</td>"
        "</tr>"
        for item in result["shap_contributions"]
    )

    n_doped_label = "เติมไนโตรเจน (เช่น ยูเรีย)" if inputs["n_doped"] else "ไม่เติมไนโตรเจน"

    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>รายงานผลการคัดกรองการดูดซับ CO2 - 29YCSC01720T</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');
body {{
    font-family: 'IBM Plex Sans Thai', sans-serif;
    color: #1C201E;
    background: #FFFFFF;
    max-width: 820px;
    margin: 24px auto;
    padding: 0 20px;
    line-height: 1.55;
    font-size: 14px;
}}
h1 {{ font-size: 20px; margin: 0 0 4px 0; color: #1C201E; }}
h2 {{ font-size: 15px; margin: 18px 0 8px 0; color: #23533A; border-bottom: 1px solid #DCE1DC; padding-bottom: 4px; }}
.meta {{ font-size: 13px; color: #4A544E; margin-bottom: 14px; }}
.print-bar {{ margin-bottom: 16px; padding: 10px 12px; background: #F2F4F1; border: 1px solid #DCE1DC; border-radius: 4px; display: flex; justify-content: space-between; align-items: center; }}
.print-btn {{ background: #23533A; color: #FFFFFF; border: none; padding: 6px 14px; border-radius: 4px; font-family: inherit; font-size: 13px; cursor: pointer; }}
.summary-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 12px 0; }}
.box {{ border: 1px solid #DCE1DC; border-radius: 4px; padding: 12px 14px; }}
.big-val {{ font-family: 'IBM Plex Mono', monospace; font-size: 24px; font-weight: 600; color: #1C201E; }}
.status-box {{ background: {palette['bg']}; border: 1px solid {palette['border']}; border-left: 4px solid {palette['color']}; padding: 10px 12px; border-radius: 4px; margin: 10px 0; }}
.status-title {{ font-weight: 600; color: {palette['color']}; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 13px; }}
th, td {{ border: 1px solid #DCE1DC; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #F2F4F1; font-weight: 600; }}
td.num, th.num {{ font-family: 'IBM Plex Mono', monospace; text-align: right; }}
.section-note ul {{ margin: 6px 0 0 18px; padding: 0; }}
.footer {{ margin-top: 22px; font-size: 12px; color: #58635C; border-top: 1px solid #E2E5E2; padding-top: 8px; }}
@media print {{
    .print-bar {{ display: none; }}
    body {{ margin: 0; padding: 0; max-width: none; }}
}}
</style>
</head>
<body>
<div class="print-bar">
    <span>เอกสารสรุปผลการคัดกรองเบื้องต้น สามารถกดสั่งพิมพ์หรือบันทึกเป็น PDF ได้ทันที</span>
    <button class="print-btn" onclick="window.print()">สั่งพิมพ์ / บันทึกเป็น PDF</button>
</div>
<h1>ใบสรุปผลการคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์</h1>
<div class="meta">
    โครงงานสาขาวิทยาการคอมพิวเตอร์ รหัส 29YCSC01720T (YSC 2027) | โรงเรียนวิทยาศาสตร์จุฬาภรณราชวิทยาลัย ลพบุรี<br>
    วันเวลาที่บันทึกผล: {html.escape(timestamp_str)} น.
</div>

<div class="summary-grid">
    <div class="box">
        <div>ค่าทำนายการดูดซับ CO2 (ที่ 1 bar, {inputs['meas_temp']} °C)</div>
        <div class="big-val">{uptake:.2f} mmol/g</div>
        <div>เทียบเท่า {mg_g:.1f} mg CO2 / g ถ่านกัมมันต์</div>
    </div>
    <div class="box">
        <div>ช่วงความไม่แน่นอน 80% (Conformal Interval)</div>
        <div class="big-val">{ci_low:.2f} – {ci_high:.2f} mmol/g</div>
        <div>ค่าฐานเฉลี่ยชุดข้อมูล (Base value): {result['base_value']:.2f} mmol/g</div>
    </div>
</div>

<div class="status-box">
    <div class="status-title">{html.escape(result['status_label'])} (ระยะห่างทางสถิติ Mahalanobis: {result['mahalanobis_dist']:.2f})</div>
    {ood_items_html}
</div>

<h2>1. สภาวะการสังเคราะห์และวัดผลที่ใช้คัดกรอง</h2>
<table>
    <tr><th>ตัวแปร</th><th>ค่าที่กำหนด</th></tr>
    <tr><td>กลุ่มวัตถุดิบชีวมวล</td><td>{html.escape(inputs['biomass'])}</td></tr>
    <tr><td>ชนิดสารกระตุ้น</td><td>{html.escape(inputs['activator'])}</td></tr>
    <tr><td>การเติมสารไนโตรเจน</td><td>{html.escape(n_doped_label)}</td></tr>
    <tr><td>อัตราส่วนสารกระตุ้นต่อชีวมวล (โดยน้ำหนัก)</td><td>{inputs['ratio']:.1f} : 1</td></tr>
    <tr><td>อุณหภูมิคาร์บอไนซ์ขั้นต้น</td><td>{inputs['carb_temp']} °C</td></tr>
    <tr><td>อุณหภูมิกระตุ้น</td><td>{inputs['act_temp']} °C</td></tr>
    <tr><td>เวลากระตุ้น</td><td>{inputs['act_time']:.1f} ชั่วโมง</td></tr>
    <tr><td>อุณหภูมิขณะวัดการดูดซับ CO2 (ที่ 1 bar)</td><td>{inputs['meas_temp']} °C</td></tr>
</table>

<h2>2. เหตุผลประกอบการทำนายรายตัวแปร (SHAP Contributions)</h2>
<table>
    <tr><th>ตัวแปร</th><th>สภาวะ</th><th class="num">ผลกระทบ (mmol/g)</th><th>คำอธิบายเชิงกลไก</th></tr>
    {shap_rows_html}
</table>

<div class="footer">
    หมายเหตุ: ผลการคำนวณนี้ใช้สำหรับการคัดกรองสภาวะสังเคราะห์เบื้องต้นก่อนการทดลองจริงในห้องปฏิบัติการ ควรพิจารณาร่วมกับสถานะขอบเขตข้อมูลฝึกและข้อจำกัดด้านความปลอดภัยของเตาเผาและสารเคมี
</div>
</body>
</html>"""


def _render_predict_tab() -> None:
    _init_predict_state()

    preset_options = list(mock_engine.PRESETS.keys()) + [CUSTOM_PRESET_LABEL]
    with st.container(border=True):
        p_col1, p_col2 = st.columns([3, 2], gap="medium")
        with p_col1:
            st.selectbox(
                "เลือกค่าตั้งต้นจากชีวมวลที่พบบ่อย",
                options=preset_options,
                key="selected_preset",
                on_change=_on_preset_selected,
                help="เลือกชุดสภาวะอ้างอิงจากงานวิจัยเพื่อเติมค่าเริ่มต้นอัตโนมัติ จากนั้นสามารถปรับแถบเลื่อนแต่ละตัวแปรเพิ่มเติมได้",
            )
        with p_col2:
            st.markdown(
                "<div class='preset-note'>เลือกชุดสภาวะตัวอย่างเพื่อเริ่มต้นอย่างรวดเร็ว "
                "หรือปรับเปลี่ยนตัวแปรด้านล่างตามแผนการทดลองจริงของห้องปฏิบัติการ</div>",
                unsafe_allow_html=True,
            )

    col_in, col_out = st.columns([5, 6], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("<div class='step-header'>1. วัตถุดิบชีวมวล</div>", unsafe_allow_html=True)
            st.selectbox(
                "กลุ่มชีวมวลเหลือทิ้งทางการเกษตร",
                options=mock_engine.BIOMASS_GROUPS,
                key="pred_biomass",
                on_change=_on_manual_input_change,
                help="สัดส่วนลิกนิน เซลลูโลส และปริมาณเถ้าซิลิกาตามธรรมชาติของชีวมวลแต่ละกลุ่มส่งผลโดยตรงต่อปริมาตรรูพรุนไมโครพอร์",
            )

        with st.container(border=True):
            st.markdown(
                "<div class='step-header'>2. สารกระตุ้นและการเติมไนโตรเจน</div>",
                unsafe_allow_html=True,
            )
            st.selectbox(
                "ชนิดสารกระตุ้น",
                options=mock_engine.ACTIVATORS,
                key="pred_activator",
                on_change=_on_manual_input_change,
                help="สารกระตุ้นกลุ่มด่าง (KOH, K2CO3) เด่นด้านรูพรุนขนาดเล็กกว่า 0.7 nm ส่วน ZnCl2 และ H3PO4 ใช้ความร้อนต่ำกว่า",
            )
            st.checkbox(
                "เติมสารไนโตรเจน เช่น ยูเรีย",
                key="pred_n_doped",
                on_change=_on_manual_input_change,
                help="การเติมหมู่ฟังก์ชันไนโตรเจนที่มีสมบัติเป็นเบสบนผิวคาร์บอนช่วยเพิ่มแรงดึงดูดกับโมเลกุล CO2",
            )

        with st.container(border=True):
            st.markdown(
                "<div class='step-header'>3. สภาวะการเผาและวัดผล</div>",
                unsafe_allow_html=True,
            )
            st.slider(
                "อัตราส่วนสารกระตุ้นต่อชีวมวล (โดยน้ำหนัก)",
                min_value=0.5,
                max_value=4.5,
                step=0.1,
                format="%.1f",
                key="pred_ratio",
                on_change=_on_manual_input_change,
                help="อัตราส่วนมวลสารกระตุ้นต่อมวลสารตั้งต้น ช่วงที่พบบ่อยคือ 1.0–3.0 หากสูงเกินไปผนังรูพรุนอาจถูกกัดกร่อนจนยุบตัว",
            )
            st.slider(
                "อุณหภูมิคาร์บอไนซ์ (°C)",
                min_value=300,
                max_value=700,
                step=10,
                format="%d °C",
                key="pred_carb_temp",
                on_change=_on_manual_input_change,
                help="อุณหภูมิเผาเตรียมถ่านชาร์ในบรรยากาศเฉื่อยเพื่อไล่สารระเหยก่อนขั้นตอนกระตุ้น (ควรต่ำกว่าอุณหภูมิกระตุ้น)",
            )
            st.slider(
                "อุณหภูมิกระตุ้น (°C)",
                min_value=400,
                max_value=950,
                step=10,
                format="%d °C",
                key="pred_act_temp",
                on_change=_on_manual_input_change,
                help="อุณหภูมิหลักในการเปิดรูพรุนไมโครพอร์ ควรเลือกให้เหมาะกับชนิดสารกระตุ้นและขีดจำกัดของเตาเผา",
            )
            st.slider(
                "เวลากระตุ้น (ชม.)",
                min_value=0.5,
                max_value=4.0,
                step=0.1,
                format="%.1f ชม.",
                key="pred_act_time",
                on_change=_on_manual_input_change,
                help="ระยะเวลาคงอุณหภูมิสูงสุดในเตาเผาระหว่างการกระตุ้น (โดยทั่วไป 1.0–2.0 ชั่วโมง)",
            )
            st.radio(
                "อุณหภูมิที่วัดการดูดซับ CO2 (ที่ความดัน 1 bar)",
                options=[25, 0],
                format_func=lambda t: f"{t} °C ({'อุณหภูมิห้องมาตรฐาน' if t == 25 else 'อ่างน้ำแข็ง 273 K'})",
                horizontal=True,
                key="pred_meas_temp",
                on_change=_on_manual_input_change,
                help="การดูดซับทางกายภาพของ CO2 คายความร้อน ค่าการดูดซับที่ 0 °C จึงสูงกว่าที่ 25 °C ประมาณ 1.4–1.5 เท่า",
            )

    inputs = {
        "biomass": st.session_state["pred_biomass"],
        "activator": st.session_state["pred_activator"],
        "ratio": float(st.session_state["pred_ratio"]),
        "carb_temp": int(st.session_state["pred_carb_temp"]),
        "act_temp": int(st.session_state["pred_act_temp"]),
        "act_time": float(st.session_state["pred_act_time"]),
        "n_doped": bool(st.session_state["pred_n_doped"]),
        "meas_temp": int(st.session_state["pred_meas_temp"]),
    }
    res = mock_engine.predict_uptake(inputs)

    with col_out:
        uptake = res["uptake_mmol_g"]
        mg_g = uptake * CO2_MOLAR_MASS
        ci_low = res["ci80_low"]
        ci_high = res["ci80_high"]
        scale_max = 10.0
        left_pct = max(0.0, min(100.0, (ci_low / scale_max) * 100.0))
        right_pct = max(left_pct + 1.0, min(100.0, (ci_high / scale_max) * 100.0))
        width_pct = right_pct - left_pct
        point_pct = max(0.0, min(99.5, (uptake / scale_max) * 100.0))

        result_card_html = (
            "<div class='result-sheet'>"
            f"<div class='result-heading'>ค่าทำนายความสามารถในการดูดซับ CO2 (ที่ความดัน 1 bar, {inputs['meas_temp']} °C)</div>"
            "<div class='uptake-row'>"
            f"<span class='uptake-num'>{uptake:.2f}</span>"
            "<span class='uptake-unit'>mmol/g</span>"
            "</div>"
            f"<div class='uptake-caption'>เทียบเท่าน้ำหนักแก๊สคาร์บอนไดออกไซด์ <span class='mono-val'>{mg_g:.1f} mg/g</span> ถ่านกัมมันต์</div>"
            "<div class='ci-box'>"
            "<div class='ci-top'>"
            "<span class='ci-label'>ช่วงความไม่แน่นอน 80% (80% Conformal Interval)</span>"
            f"<span class='ci-range'>{ci_low:.2f} – {ci_high:.2f} mmol/g</span>"
            "</div>"
            "<div class='ci-track'>"
            f"<div class='ci-band' style='left:{left_pct:.1f}%; width:{width_pct:.1f}%;'></div>"
            f"<div class='ci-point' style='left:{point_pct:.1f}%;'></div>"
            "</div>"
            "<div class='ci-scale'><span>0.0</span><span>2.5</span><span>5.0</span><span>7.5</span><span>10.0 mmol/g</span></div>"
            "</div>"
            "</div>"
        )
        st.markdown(result_card_html, unsafe_allow_html=True)

        conf_key = res["confidence_level"]
        pal = CONFIDENCE_PALETTE.get(conf_key, CONFIDENCE_PALETTE["high"])
        reasons_html = ""
        if res["ood_reasons"]:
            items = "".join(f"<li>{html.escape(reason)}</li>" for reason in res["ood_reasons"])
            reasons_html = f"<ul class='ood-list'>{items}</ul>"
        else:
            reasons_html = (
                "<div style='font-size:0.84rem; color:#355844; margin-top:0.3rem;'>"
                "สภาวะการสังเคราะห์ทั้งหมดอยู่ในช่วงที่มีข้อมูลงานวิจัยรองรับอย่างเพียงพอ</div>"
            )

        conf_html = (
            f"<div class='conf-banner' style='background:{pal['bg']}; border:1px solid {pal['border']}; border-left:4px solid {pal['color']};'>"
            "<div class='conf-header'>"
            f"<span class='conf-status' style='color:{pal['color']};'>สถานะความเชื่อมั่น: {html.escape(res['status_label'])}</span>"
            f"<span class='conf-dist'>ระยะห่าง Mahalanobis: {res['mahalanobis_dist']:.2f}</span>"
            "</div>"
            f"{reasons_html}"
            "</div>"
        )
        st.markdown(conf_html, unsafe_allow_html=True)

        contribs = res["shap_contributions"]
        max_abs = max((abs(c["impact"]) for c in contribs), default=0.5)
        max_abs = max(max_abs, 0.25)

        bar_rows: list[str] = []
        bullet_rows: list[str] = []
        for item in contribs:
            imp = float(item["impact"])
            half_span_pct = min(48.0, (abs(imp) / max_abs) * 48.0)
            if imp >= 0:
                bar_el = f"<div class='shap-bar-pos' style='width:{half_span_pct:.1f}%;'></div>"
                imp_color = "#1E6B43"
            else:
                left_pos = 50.0 - half_span_pct
                bar_el = (
                    f"<div class='shap-bar-neg' style='left:{left_pos:.1f}%; width:{half_span_pct:.1f}%;'></div>"
                )
                imp_color = "#9E3B2E"

            bar_rows.append(
                "<div class='shap-row'>"
                f"<div class='shap-feat'>{html.escape(item['feature'])} "
                f"<span class='shap-feat-val'>({html.escape(item['value_str'])})</span></div>"
                f"<div class='shap-bar-wrap'><div class='shap-zero'></div>{bar_el}</div>"
                f"<div class='shap-imp' style='color:{imp_color};'>{imp:+.2f}</div>"
                "</div>"
            )
            bullet_rows.append(f"<li>{html.escape(item['sentence'])}</li>")

        shap_html = (
            "<div class='shap-panel'>"
            "<div class='shap-title'>เหตุผลประกอบการทำนาย (SHAP รายกรณี)</div>"
            f"<div class='shap-sub'>เทียบจากค่าฐานเฉลี่ยชุดข้อมูลฝึก <span class='mono-val'>{res['base_value']:.2f} mmol/g</span> "
            "(แถบสีเขียวทางขวา = เพิ่มการดูดซับ, แถบสีแดงอิฐทางซ้าย = ลดการดูดซับ)</div>"
            f"{''.join(bar_rows)}"
            f"<ul class='shap-bullets'>{''.join(bullet_rows)}</ul>"
            "</div>"
        )
        st.markdown(shap_html, unsafe_allow_html=True)

        report_html = _build_printable_report_html(inputs, res)
        st.download_button(
            label="ดาวน์โหลดสรุปผลการคัดกรอง (.html สำหรับสั่งพิมพ์ PDF)",
            data=report_html.encode("utf-8"),
            file_name=f"YSC2027_29YCSC01720T_screening_{inputs['meas_temp']}C.html",
            mime="text/html",
            use_container_width=True,
        )


def _render_recommend_tab() -> None:
    st.markdown(
        "<div class='proto-note'>ระบุวัตถุดิบและข้อจำกัดจริงของห้องปฏิบัติการ (เช่น ขีดจำกัดอุณหภูมิเตาเผาและสารเคมีที่มีอยู่) "
        "ระบบจะคัดกรองเฉพาะสภาวะที่อยู่ในขอบเขตข้อมูลฝึกและเรียงลำดับ 5 สภาวะที่เหมาะสมที่สุด</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2 = st.columns([5, 5], gap="medium")
        with c1:
            rec_biomass = st.selectbox(
                "ชีวมวลที่มีในห้องปฏิบัติการหรือพื้นที่",
                options=mock_engine.BIOMASS_GROUPS,
                key="rec_biomass",
                help="เลือกวัตถุดิบชีวมวลหลักที่ต้องการนำไปแปรรูปเป็นถ่านกัมมันต์",
            )
            rec_activators = st.multiselect(
                "สารกระตุ้นที่มีในห้องปฏิบัติการ",
                options=mock_engine.ACTIVATORS,
                default=["KOH", "K2CO3", "H3PO4"],
                key="rec_activators",
                help="เลือกสารเคมีหรือระบบแก๊สที่มีพร้อมใช้งานเพื่อจำกัดคำแนะนำให้ทำได้จริง",
            )
        with c2:
            rec_max_temp = st.slider(
                "อุณหภูมิสูงสุดของเตาเผาที่ทำได้ (°C)",
                min_value=500,
                max_value=900,
                value=800,
                step=50,
                format="%d °C",
                key="rec_max_temp",
                help="ระบบจะไม่แนะนำสภาวะการกระตุ้นที่เกินอุณหภูมิสูงสุดของเตาเผาที่ระบุ",
            )
            rec_meas_temp = st.radio(
                "อุณหภูมิใช้งานหรือวัดผลเป้าหมาย",
                options=[25, 0],
                format_func=lambda t: f"{t} °C ({'อุณหภูมิห้อง 298 K' if t == 25 else '0 °C / 273 K'})",
                horizontal=True,
                key="rec_meas_temp",
                help="เลือกอุณหภูมิอ้างอิงที่ต้องการเปรียบเทียบความสามารถในการดูดซับ CO2 ที่ 1 bar",
            )

    if not rec_activators:
        st.warning("กรุณาเลือกสารกระตุ้นที่มีในห้องปฏิบัติการอย่างน้อย 1 ชนิด เพื่อค้นหาสภาวะการผลิตที่เหมาะสม")
        return

    recs = mock_engine.recommend_conditions(
        biomass=rec_biomass,
        max_temp=int(rec_max_temp),
        activators=list(rec_activators),
        meas_temp=int(rec_meas_temp),
    )

    if not recs:
        st.info(
            "ไม่พบสภาวะการผลิตที่อยู่ในขอบเขตข้อมูลฝึกภายใต้ข้อจำกัดนี้ "
            "(เช่น สารกระตุ้นที่เลือกต้องการอุณหภูมิสูงกว่าขีดจำกัดเตาเผา) "
            "แนะนำให้เพิ่มอุณหภูมิสูงสุดของเตาเผา หรือเพิ่มตัวเลือกสารกระตุ้นกลุ่มอุณหภูมิปานกลาง เช่น ZnCl2 หรือ H3PO4"
        )
        return

    st.markdown(
        f"#### 5 สภาวะการผลิตที่เหมาะสมที่สุดสำหรับ {html.escape(rec_biomass)} (ไม่เกิน {rec_max_temp} °C, วัดที่ {rec_meas_temp} °C)"
    )

    rows_html: list[str] = []
    for r in recs:
        n_txt = "เติมไนโตรเจน" if r["n_doped"] else "ไม่เติม"
        row_cls = " class='top-model'" if r["rank"] == 1 else ""
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td class='num'>{r['rank']}</td>"
            f"<td><strong>{html.escape(r['activator'])}</strong></td>"
            f"<td class='num'>{r['ratio']:.1f} : 1</td>"
            f"<td class='num'>{r['act_temp']} °C</td>"
            f"<td class='num'>{r['act_time']:.1f} ชม.</td>"
            f"<td>{n_txt}</td>"
            f"<td class='num'><strong>{r['uptake_mmol_g']:.2f}</strong></td>"
            f"<td class='num'>{r['ci80_low']:.2f} – {r['ci80_high']:.2f}</td>"
            "</tr>"
        )

    table_html = (
        "<div class='lab-table-wrap'><table class='lab-table'>"
        "<thead><tr>"
        "<th class='num'>อันดับ</th>"
        "<th>สารกระตุ้น</th>"
        "<th class='num'>อัตราส่วน (มวล)</th>"
        "<th class='num'>อุณหภูมิกระตุ้น</th>"
        "<th class='num'>เวลากระตุ้น</th>"
        "<th>การเติมไนโตรเจน</th>"
        "<th class='num'>ค่าดูดซับคาดการณ์ (mmol/g)</th>"
        "<th class='num'>ช่วงความไม่แน่นอน 80%</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("##### รายละเอียดและเหตุผลประกอบการคัดเลือกแต่ละสภาวะ")
    for r in recs:
        n_txt = "เติมสารไนโตรเจนร่วมด้วย" if r["n_doped"] else "ไม่เติมสารไนโตรเจน"
        mg_val = r["uptake_mmol_g"] * CO2_MOLAR_MASS
        title = (
            f"อันดับ {r['rank']}: {r['activator']} อัตราส่วน {r['ratio']:.1f}:1 ที่ {r['act_temp']} °C "
            f"({r['act_time']:.1f} ชม., {n_txt}) — คาดการณ์ {r['uptake_mmol_g']:.2f} mmol/g"
        )
        with st.expander(title, expanded=(r["rank"] <= 2)):
            st.markdown(
                f"- **ค่าการดูดซับคาดการณ์ที่ 1 bar ({rec_meas_temp} °C):** `{r['uptake_mmol_g']:.2f} mmol/g` "
                f"(เทียบเท่า `{mg_val:.1f} mg CO2/g`)  \n"
                f"- **ช่วงความไม่แน่นอน 80%:** `{r['ci80_low']:.2f} – {r['ci80_high']:.2f} mmol/g` "
                f"(คัดกรองเฉพาะสภาวะที่ไม่อยู่นอกขอบเขตข้อมูลฝึก)  \n"
                f"- **เหตุผลทางเทคนิคและความเหมาะสมในห้องปฏิบัติการ:** {html.escape(r['reason'])}"
            )


def _render_benchmark_tab() -> None:
    df_bench = mock_engine.get_benchmark_df()
    note_text = df_bench.attrs.get(
        "note",
        "ตัวเลขจำลองสำหรับต้นแบบส่วนติดต่อผู้ใช้ อยู่ระหว่างรอผลล็อกโมเดลจริง",
    )

    st.markdown(
        "<div class='proto-note'><strong>หมายเหตุสถานะข้อมูลต้นแบบ:</strong> "
        f"{html.escape(note_text)} — แสดงโครงสร้างการทดสอบเพื่อชี้ให้เห็นผลของการรั่วไหลข้อมูลจากบทความวิจัยเดียวกัน "
        "(Data Leakage) เมื่อเปรียบเทียบระหว่างการสุ่มแบ่งข้อมูลทั่วไป (P0) กับการแบ่งกลุ่มตาม DOI ของงานวิจัย (P1)</div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### ตารางเปรียบเทียบสมรรถนะ 7 โมเดลตามเกณฑ์การแบ่งข้อมูล (ค่า R²)")

    bench_rows: list[str] = []
    for idx, row in df_bench.iterrows():
        row_cls = " class='top-model'" if idx == 0 else ""
        bench_rows.append(
            f"<tr{row_cls}>"
            f"<td><strong>{html.escape(str(row['Model']))}</strong></td>"
            f"<td class='num'>{float(row['P0_Random']):.2f}</td>"
            f"<td class='num'><strong>{float(row['P1_Group_DOI']):.2f}</strong></td>"
            f"<td class='num'>{float(row['P2_Leave_Biomass']):.2f}</td>"
            f"<td class='num'>{float(row['P3_Temporal']):.2f}</td>"
            f"<td class='num gap-cell'>+{float(row['Leakage_Gap']):.2f}</td>"
            "</tr>"
        )

    bench_html = (
        "<div class='lab-table-wrap'><table class='lab-table'>"
        "<thead><tr>"
        "<th>โมเดลการเรียนรู้ของเครื่อง</th>"
        "<th class='num'>P0: สุ่มข้อมูลทั่วไป (Random Split)</th>"
        "<th class='num'>P1: แบ่งกลุ่มตามบทความ (Group by DOI)</th>"
        "<th class='num'>P2: ทดสอบข้ามกลุ่มชีวมวล</th>"
        "<th class='num'>P3: แบ่งตามลำดับปีที่ตีพิมพ์</th>"
        "<th class='num'>Leakage Gap (P0 − P1)</th>"
        "</tr></thead>"
        f"<tbody>{''.join(bench_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(bench_html, unsafe_allow_html=True)

    st.caption(
        "คำอธิบายเกณฑ์การประเมิน: ค่า Leakage Gap (P0 − P1) สะท้อนความคลาดเคลื่อนเกินจริงเมื่อตัวอย่างจากบทความวิจัยเดียวกันถูกสุ่มแยกไปอยู่ทั้งชุดฝึกและชุดทดสอบ "
        "โครงงานนี้จึงยึดเกณฑ์ P1 (Group by DOI) เป็นเกณฑ์ตัดสินหลักในการคัดเลือกโมเดล"
    )

    st.markdown("#### ขอบเขตข้อมูลฝึกและช่วงสภาวะที่โมเดลรองรับ")
    ranges = mock_engine.get_training_ranges()
    range_rows = "".join(
        "<tr>"
        f"<td><strong>{html.escape(item['parameter'])}</strong></td>"
        f"<td class='mono-val'>{html.escape(item['min_max'])}</td>"
        f"<td>{html.escape(item['unit'])}</td>"
        f"<td>{html.escape(item['note'])}</td>"
        "</tr>"
        for item in ranges
    )
    range_html = (
        "<div class='lab-table-wrap'><table class='lab-table'>"
        "<thead><tr>"
        "<th>ตัวแปรสภาวะการผลิตและการวัดผล</th>"
        "<th>ช่วงข้อมูลที่รองรับ</th>"
        "<th>หน่วย</th>"
        "<th>หมายเหตุทางเทคนิค</th>"
        "</tr></thead>"
        f"<tbody>{range_rows}</tbody>"
        "</table></div>"
    )
    st.markdown(range_html, unsafe_allow_html=True)


def _render_farmer_mode() -> None:
    grade_styles = {
        "ดีมาก": ("#1E6B43", "#EDF7F1", "#B8DEC7"),
        "ดี": ("#23533A", "#F0F5F2", "#C9DBD0"),
        "พอใช้": ("#9A6700", "#FEF7E6", "#ECD49B"),
    }
    conf_styles = {
        "green": ("#1E6B43", "#EDF7F1", "#B8DEC7"),
        "amber": ("#9A6700", "#FEF7E6", "#ECD49B"),
    }

    st.markdown(
        "<div class='farmer-intro'>"
        "เลือกวัสดุเหลือทิ้งทางการเกษตรและอุปกรณ์ที่คุณมี ระบบจะแนะนำวิธีทำถ่านกัมมันต์ที่เหมาะสมที่สุด "
        "3 อันดับแรก พร้อมขั้นตอนการทำที่อ่านเข้าใจง่าย"
        "</div>",
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "เลือกรูปแบบการกรอกข้อมูล",
        options=["แบบรวดเร็ว (2 ขั้น)", "แบบกำหนดเอง (3 ช่อง)"],
        horizontal=True,
        key="farmer_input_mode",
    )

    biomass_options = list(mock_engine.FARMER_BIOMASS_MAP.keys())
    selected_activators: list[str] = []
    max_temp = 700

    if input_mode == "แบบรวดเร็ว (2 ขั้น)":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            selected_biomass = st.selectbox(
                "1. เลือกวัสดุเหลือทิ้งที่มี",
                options=biomass_options,
                index=0,
                key="farmer_fast_biomass",
            )
        with col2:
            equip_options = list(mock_engine.EQUIPMENT_LEVELS.keys())
            selected_equip = st.selectbox(
                "2. เลือกระดับเตาเผาและอุปกรณ์ที่มี",
                options=equip_options,
                index=0,
                key="farmer_fast_equip",
            )
        equip_cfg = mock_engine.EQUIPMENT_LEVELS[selected_equip]
        max_temp = int(equip_cfg["max_temp"])
        selected_activators = list(equip_cfg["activators"])
    else:
        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            selected_biomass = st.selectbox(
                "1. เลือกวัสดุเหลือทิ้งที่มี",
                options=biomass_options,
                index=0,
                key="farmer_custom_biomass",
            )
        with col2:
            selected_activators = st.multiselect(
                "2. เลือกสารที่หาได้",
                options=mock_engine.ACTIVATORS,
                default=["KOH", "K2CO3", "CO2 (กายภาพ)"],
                key="farmer_custom_activators",
            )
        with col3:
            max_temp = st.slider(
                "3. อุณหภูมิเตาสูงสุด (°C)",
                min_value=500,
                max_value=850,
                value=700,
                step=50,
                key="farmer_custom_temp",
            )

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    view_mode = st.radio(
        "รูปแบบการแสดงผลลัพธ์",
        options=["มุมมองเข้าใจง่าย", "มุมมองละเอียด"],
        horizontal=True,
        key="farmer_view_mode",
    )

    if not selected_activators:
        st.info("กรุณาเลือกสารที่หาได้อย่างน้อย 1 ชนิด เพื่อดูสูตรแนะนำ")
        return

    recipes = mock_engine.recommend_for_farmer(
        biomass_group=selected_biomass,
        max_temp=max_temp,
        activators=selected_activators,
        meas_temp=25,
    )

    if not recipes:
        st.info("ไม่พบสูตรที่เหมาะสมในช่วงอุณหภูมิและสารที่เลือก กรุณาลองปรับอุณหภูมิหรือเพิ่มชนิดสาร")
        return

    st.markdown(
        f"<div class='step-header'>สูตรแนะนำ {len(recipes)} อันดับแรกสำหรับ{html.escape(selected_biomass)}</div>",
        unsafe_allow_html=True,
    )

    show_detail = view_mode == "มุมมองละเอียด"
    for r in recipes:
        grade = str(r.get("grade", "พอใช้"))
        g_color, g_bg, g_border = grade_styles.get(grade, grade_styles["พอใช้"])
        steps_li = "".join(f"<li>{html.escape(step)}</li>" for step in r.get("steps_thai", []))

        detail_html = ""
        if show_detail:
            c_color, c_bg, c_border = conf_styles.get(
                str(r.get("status_color", "amber")), conf_styles["amber"]
            )
            detail_html = (
                "<div class='farmer-detail-bar'>"
                f"<span>ค่าการดูดซับ: <strong class='mono-val'>{r['uptake_mmol_g']:.2f} mmol/g</strong></span>"
                f"<span>ช่วงคาดการณ์ (80%): <strong class='mono-val'>{r['ci80_low']:.2f} – {r['ci80_high']:.2f} mmol/g</strong></span>"
                f"<span class='farmer-conf-pill' style='color:{c_color}; background:{c_bg}; border-color:{c_border};'>"
                f"{html.escape(str(r.get('status_text', '')))}</span>"
                "</div>"
            )

        card_html = (
            "<div class='farmer-card'>"
            "<div class='farmer-card-top'>"
            f"<span class='farmer-rank'>สูตรแนะนำอันดับที่ {int(r['rank'])}</span>"
            f"<span class='farmer-badge' style='color:{g_color}; background:{g_bg}; border-color:{g_border};'>"
            f"ระดับคุณภาพ: {html.escape(grade)}</span>"
            "</div>"
            f"<div class='farmer-headline'>จับ CO2 ได้ประมาณ {r['co2_kg_per_ton']:.1f} กก. ต่อถ่าน 1 ตัน</div>"
            f"<div class='farmer-summary'>วิธีกระตุ้น: {html.escape(str(r['activator']))} | "
            f"อุณหภูมิเผา {int(r['act_temp'])} °C | เวลา {r['act_time']:.1f} ชม.</div>"
            f"<ul class='farmer-steps'>{steps_li}</ul>"
            f"{detail_html}"
            "</div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="คัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์ (29YCSC01720T)",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    masthead_html = (
        "<div class='lab-masthead'>"
        "<h1 class='lab-title'>ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์จากชีวมวลเหลือทิ้งทางการเกษตร</h1>"
        "<div class='lab-meta'><span class='lab-code'>29YCSC01720T</span> "
        "โครงงานสาขาวิทยาการคอมพิวเตอร์ (YSC 2027) | "
        "โรงเรียนวิทยาศาสตร์จุฬาภรณราชวิทยาลัย ลพบุรี</div>"
        "<p class='lab-desc'>ประเมินค่าการดูดซับแก๊สคาร์บอนไดออกไซด์ที่ความดัน 1 bar พร้อมช่วงความไม่แน่นอน 80% "
        "การตรวจสอบสภาวะนอกขอบเขตข้อมูลฝึก และคำอธิบายผลกระทบรายตัวแปรสำหรับวางแผนการเผากระตุ้นในห้องปฏิบัติการ</p>"
        "</div>"
    )
    st.markdown(masthead_html, unsafe_allow_html=True)

    app_mode = st.radio(
        "โหมดการใช้งาน",
        options=[
            "โหมดใช้งานง่าย (สำหรับเกษตรกร / ผู้ใช้ทั่วไป)",
            "โหมดนักวิจัย (สำหรับผู้เชี่ยวชาญ)",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="app_mode",
    )

    if app_mode == "โหมดใช้งานง่าย (สำหรับเกษตรกร / ผู้ใช้ทั่วไป)":
        _render_farmer_mode()
    else:
        tab_predict, tab_recommend, tab_benchmark = st.tabs(
            [
                "ทำนายค่าการดูดซับ",
                "แนะนำสภาวะการผลิต",
                "ข้อมูลฐานและเกณฑ์เปรียบเทียบ",
            ]
        )

        with tab_predict:
            _render_predict_tab()
        with tab_recommend:
            _render_recommend_tab()
        with tab_benchmark:
            _render_benchmark_tab()

    footer_html = (
        "<div class='lab-footer'>"
        "<span>โครงงาน 29YCSC01720T — สาขาวิทยาการคอมพิวเตอร์ โรงเรียนวิทยาศาสตร์จุฬาภรณราชวิทยาลัย ลพบุรี</span>"
        "<span>ภาพพื้นหลัง: กะลาและเปลือกมะพร้าว เกาะหมาก จ.ตราด โดย Vyacheslav Argenberg "
        "(<a href='https://commons.wikimedia.org/wiki/File:Koh_Mak_(island),_Thailand,_Coconut_shells.jpg' target='_blank' rel='noopener noreferrer'>CC BY 4.0</a>)</span>"
        "</div>"
    )
    st.markdown(footer_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
