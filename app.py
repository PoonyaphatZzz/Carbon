"""ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์จากชีวมวลเหลือทิ้งทางการเกษตร"""

from __future__ import annotations

import base64
import csv
from datetime import datetime
import html
import io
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
    padding-bottom: 0.95rem;
    margin-bottom: 1rem;
}}
.lab-title {{
    font-size: 1.52rem;
    font-weight: 600;
    line-height: 1.38;
    color: var(--ink-primary);
    margin: 0;
    letter-spacing: -0.01em;
}}

/* Pure CSS hover/focus tooltips */
.tip {{
    position: relative;
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    margin-left: 0.32rem;
    cursor: help;
}}
.tip-badge {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 17px;
    height: 17px;
    border-radius: 50%;
    background: #EAF1EC;
    border: 1px solid #B8DEC7;
    color: var(--forest);
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1;
    user-select: none;
    transition: background-color 120ms ease, color 120ms ease;
}}
.tip:hover .tip-badge,
.tip:focus .tip-badge,
.tip:focus-within .tip-badge {{
    background: var(--forest);
    color: #FFFFFF;
    border-color: var(--forest-dark);
}}
.tip-bubble {{
    visibility: hidden;
    opacity: 0;
    pointer-events: none;
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%);
    width: max-content;
    max-width: min(290px, 78vw);
    padding: 0.55rem 0.75rem;
    background: #1C201E;
    color: #FAFAF8;
    font-family: var(--font-thai);
    font-size: 0.80rem;
    font-weight: 400;
    line-height: 1.5;
    text-align: left;
    white-space: normal;
    border-radius: 5px;
    box-shadow: 0 6px 18px rgba(15, 20, 17, 0.24);
    z-index: 999;
    transition: opacity 120ms ease, visibility 120ms ease;
}}
.tip-bubble::after {{
    content: "";
    position: absolute;
    top: 100%;
    left: 50%;
    transform: translateX(-50%);
    border: 5px solid transparent;
    border-top-color: #1C201E;
}}
.tip-left .tip-bubble {{
    left: 0;
    transform: none;
}}
.tip-left .tip-bubble::after {{
    left: 6px;
    transform: none;
}}
.tip-right .tip-bubble {{
    left: auto;
    right: 0;
    transform: none;
}}
.tip-right .tip-bubble::after {{
    left: auto;
    right: 6px;
    transform: none;
}}
.tip:hover .tip-bubble,
.tip:focus .tip-bubble,
.tip:focus-within .tip-bubble {{
    visibility: visible;
    opacity: 1;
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
[data-baseweb="tab-panel"] {{
    overflow: visible !important;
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
    st.session_state["pred_measure_pressure"] = float(cfg.get("measure_pressure", 1.0))


def _init_predict_state() -> None:
    if "pred_initialized" in st.session_state:
        return
    first_preset = next(iter(mock_engine.PRESETS))
    st.session_state["selected_preset"] = first_preset
    st.session_state["pred_model_level"] = 1
    st.session_state["pred_s_bet"] = 1200.0
    st.session_state["pred_v_total"] = 0.65
    st.session_state["pred_v_micro"] = 0.45
    st.session_state["pred_use_proximate"] = False
    st.session_state["pred_raw_C"] = 47.0
    st.session_state["pred_raw_N"] = 1.0
    st.session_state["pred_raw_O"] = 44.0
    st.session_state["pred_char_N"] = 1.5
    st.session_state["pred_char_O"] = 18.0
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


def _tooltip_html(
    text: str,
    align: str = "center",
    aria_label: str = "คำอธิบายเพิ่มเติม",
) -> str:
    """Return a pure-CSS hover/focus '?' tooltip badge and bubble."""
    cls = "tip"
    if align in ("left", "right"):
        cls += f" tip-{align}"
    return (
        f"<span class='{cls}' tabindex='0' role='button' aria-label='{html.escape(aria_label)}'>"
        "<span class='tip-badge' aria-hidden='true'>?</span>"
        f"<span class='tip-bubble'>{html.escape(text)}</span>"
        "</span>"
    )


def _build_prediction_csv(inputs: dict, result: dict) -> bytes:
    """Build UTF-8 BOM CSV bytes for a single Prediction Mode evaluation."""
    uptake = float(result["uptake_mmol_g"])
    mg_g = round(uptake * CO2_MOLAR_MASS, 1)
    top_shap = "; ".join(
        f"{c['feature']} ({c['value_str']}): {float(c['impact']):+.2f} mmol/g"
        for c in result["shap_contributions"][:5]
    )
    ood_text = " | ".join(result["ood_reasons"]) if result["ood_reasons"] else "อยู่ในขอบเขตข้อมูลฝึก"

    fieldnames = [
        "model_level",
        "model_name",
        "biomass",
        "activator",
        "ratio",
        "carb_temp_C",
        "act_temp_C",
        "act_time_h",
        "n_doped",
        "meas_temp_C",
        "measure_pressure_bar",
        "S_BET_m2_g",
        "V_total_cm3_g",
        "V_micro_cm3_g",
        "CO2_uptake_mmol_g",
        "CO2_uptake_mg_g",
        "CI80_low",
        "CI80_high",
        "confidence_level",
        "mahalanobis_dist",
        "ood_reasons",
        "top_shap_factors",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerow(
        {
            "model_level": result.get("model_level", 1),
            "model_name": result.get("model_name", "RF"),
            "biomass": inputs["biomass"],
            "activator": inputs["activator"],
            "ratio": f"{float(inputs['ratio']):.1f}",
            "carb_temp_C": int(inputs["carb_temp"]),
            "act_temp_C": int(inputs["act_temp"]),
            "act_time_h": f"{float(inputs['act_time']):.1f}",
            "n_doped": "เติมไนโตรเจน" if inputs["n_doped"] else "ไม่เติม",
            "meas_temp_C": int(inputs["meas_temp"]),
            "measure_pressure_bar": f"{float(inputs.get('measure_pressure', 1.0)):.2f}",
            "S_BET_m2_g": f"{float(inputs['S_BET']):.1f}" if "S_BET" in inputs else "",
            "V_total_cm3_g": f"{float(inputs['V_total']):.3f}" if "V_total" in inputs else "",
            "V_micro_cm3_g": f"{float(inputs['V_micro']):.3f}" if "V_micro" in inputs else "",
            "CO2_uptake_mmol_g": f"{uptake:.2f}",
            "CO2_uptake_mg_g": f"{mg_g:.1f}",
            "CI80_low": f"{float(result['ci80_low']):.2f}",
            "CI80_high": f"{float(result['ci80_high']):.2f}",
            "confidence_level": result["confidence_level"],
            "mahalanobis_dist": f"{float(result['mahalanobis_dist']):.2f}",
            "ood_reasons": ood_text,
            "top_shap_factors": top_shap,
        }
    )
    return buf.getvalue().encode("utf-8-sig")


def _build_recommend_csv(biomass: str, meas_temp: int, recs: list[dict]) -> bytes:
    """Build UTF-8 BOM CSV bytes for the Top-5 recommended conditions."""
    fieldnames = [
        "rank",
        "biomass",
        "activator",
        "ratio",
        "act_temp_C",
        "act_time_h",
        "n_doped",
        "meas_temp_C",
        "predicted_mmol_g",
        "ci80_low",
        "ci80_high",
        "reason",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in recs:
        writer.writerow(
            {
                "rank": int(r["rank"]),
                "biomass": biomass,
                "activator": r["activator"],
                "ratio": f"{float(r['ratio']):.1f}",
                "act_temp_C": int(r["act_temp"]),
                "act_time_h": f"{float(r['act_time']):.1f}",
                "n_doped": "เติมไนโตรเจน" if r["n_doped"] else "ไม่เติม",
                "meas_temp_C": int(meas_temp),
                "predicted_mmol_g": f"{float(r['uptake_mmol_g']):.2f}",
                "ci80_low": f"{float(r['ci80_low']):.2f}",
                "ci80_high": f"{float(r['ci80_high']):.2f}",
                "reason": r["reason"],
            }
        )
    return buf.getvalue().encode("utf-8-sig")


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
    pressure_val = float(inputs.get("measure_pressure", 1.0))
    model_level = int(result.get("model_level", 1))
    model_name = str(result.get("model_name", "RF"))
    level2_rows = ""
    if model_level == 2 and "S_BET" in inputs:
        level2_rows = (
            f"<tr><td>พื้นที่ผิวจำเพาะ (S_BET)</td><td>{float(inputs['S_BET']):.1f} m²/g</td></tr>"
            f"<tr><td>ปริมาตรรูพรุนรวม (V_total)</td><td>{float(inputs['V_total']):.3f} cm³/g</td></tr>"
            f"<tr><td>ปริมาตรไมโครพอร์ (V_micro)</td><td>{float(inputs['V_micro']):.3f} cm³/g</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>รายงานผลการคัดกรองการดูดซับ CO2 ของถ่านกัมมันต์</title>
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
    วันเวลาที่บันทึกผล: {html.escape(timestamp_str)} น. | โมเดล: Level {model_level} ({html.escape(model_name)})
</div>

<div class="summary-grid">
    <div class="box">
        <div>ค่าทำนายการดูดซับ CO2 (ที่ {pressure_val:.2f} bar, {inputs['meas_temp']} °C)</div>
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
    <tr><td>อุณหภูมิขณะวัดการดูดซับ CO2</td><td>{inputs['meas_temp']} °C ที่ {pressure_val:.2f} bar</td></tr>
    {level2_rows}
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
            st.radio(
                "ระดับโมเดล ML ที่ใช้ทำนาย",
                options=[1, 2],
                format_func=lambda lvl: (
                    "Level 1: ก่อนสังเคราะห์ (RF)"
                    if lvl == 1
                    else "Level 2: หลังวิเคราะห์รูพรุน (LightGBM)"
                ),
                horizontal=True,
                key="pred_model_level",
                help="Level 1 ใช้เฉพาะสภาวะการสังเคราะห์ (Random Forest); Level 2 เพิ่มข้อมูลพื้นผิวและรูพรุน S_BET, V_total, V_micro (LightGBM) เพื่อลดช่วงความไม่แน่นอน",
            )

    selected_level = int(st.session_state.get("pred_model_level", 1))
    col_in, col_out = st.columns([5, 6], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("<div class='step-header'>1. วัตถุดิบชีวมวล</div>", unsafe_allow_html=True)
            st.selectbox(
                "กลุ่มชีวมวลเหลือทิ้งทางการเกษตร",
                options=mock_engine.BIOMASS_GROUPS,
                key="pred_biomass",
                on_change=_on_manual_input_change,
                help="ประเภทพืชหรือเศษวัสดุการเกษตรที่ใช้ทำถ่าน แต่ละชนิดมีโครงสร้างเนื้อไม้และแร่ธาตุต่างกัน ทำให้ดูดซับ CO2 ได้ไม่เท่ากัน",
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
                help="สารเคมีหรือแก๊สที่ใช้ช่วยกัดเปิดรูพรุนเล็กๆ ในเนื้อถ่าน (KOH และ K2CO3 ให้รูพรุนละเอียดสูง ส่วน ZnCl2 และ H3PO4 ใช้ความร้อนต่ำกว่า)",
            )
            st.checkbox(
                "เติมสารไนโตรเจน เช่น ยูเรีย",
                key="pred_n_doped",
                on_change=_on_manual_input_change,
                help="การผสมสารที่มีไนโตรเจน (เช่น ปุ๋ยยูเรีย) ช่วยเพิ่มจุดยึดเกาะบนผิวถ่าน ทำให้จับโมเลกุล CO2 ได้ดีขึ้น",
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
                help="สัดส่วนน้ำหนักสารกระตุ้นต่อน้ำหนักถ่าน (ทั่วไปใช้ 1.0–3.0 เท่า หากใส่สูงเกินไปผนังรูพรุนอาจถูกกัดจนยุบตัว)",
            )
            st.slider(
                "อุณหภูมิคาร์บอไนซ์ (°C)",
                min_value=300,
                max_value=700,
                step=10,
                format="%d °C",
                key="pred_carb_temp",
                on_change=_on_manual_input_change,
                help="อุณหภูมิเผาไล่ความชื้นและควันเพื่อทำถ่านตั้งต้นก่อนนำไปกระตุ้น (ควรต่ำกว่าอุณหภูมิกระตุ้น)",
            )
            st.slider(
                "อุณหภูมิกระตุ้น (°C)",
                min_value=400,
                max_value=950,
                step=10,
                format="%d °C",
                key="pred_act_temp",
                on_change=_on_manual_input_change,
                help="อุณหภูมิหลักที่ใช้เผาเปิดรูพรุนในเนื้อถ่าน ควรเลือกให้เหมาะกับสารกระตุ้นและความสามารถของเตาเผา",
            )
            st.slider(
                "เวลากระตุ้น (ชม.)",
                min_value=0.5,
                max_value=4.0,
                step=0.1,
                format="%.1f ชม.",
                key="pred_act_time",
                on_change=_on_manual_input_change,
                help="ระยะเวลาที่คงอุณหภูมิสูงสุดไว้ในเตาเผาเพื่อเปิดรูพรุน (ทั่วไปใช้ 1.0–2.0 ชั่วโมง)",
            )
            st.radio(
                "อุณหภูมิที่วัดการดูดซับ CO2",
                options=[25, 0],
                format_func=lambda t: f"{t} °C ({'อุณหภูมิห้องมาตรฐาน' if t == 25 else 'อ่างน้ำแข็ง 273 K'})",
                horizontal=True,
                key="pred_meas_temp",
                on_change=_on_manual_input_change,
                help="อุณหภูมิขณะทดสอบการดูดซับแก๊ส (ที่ 0 °C ถ่านจะดูดซับ CO2 ได้มากกว่าที่อุณหภูมิห้อง 25 °C ประมาณ 1.4–1.5 เท่า)",
            )
            st.slider(
                "ความดันที่วัดการดูดซับ CO2 (bar)",
                min_value=0.10,
                max_value=1.00,
                step=0.05,
                format="%.2f bar",
                key="pred_measure_pressure",
                help="ความดันแก๊ส CO2 ขณะวัดค่า (มาตรฐานบรรยากาศ ~1.00 bar หรือสภาวะก๊าซไอเสีย ~0.15 bar)",
            )

        if selected_level == 2:
            with st.container(border=True):
                st.markdown(
                    "<div class='step-header'>4. คุณสมบัติพื้นผิวและรูพรุน (Level 2 — LightGBM)</div>",
                    unsafe_allow_html=True,
                )
                l2_c1, l2_c2, l2_c3 = st.columns(3, gap="small")
                with l2_c1:
                    st.number_input(
                        "S_BET (m²/g)",
                        min_value=50.0,
                        max_value=3500.0,
                        step=50.0,
                        format="%.1f",
                        key="pred_s_bet",
                        help="พื้นที่ผิวจำเพาะ BET ของถ่านกัมมันต์ (ช่วงข้อมูลฝึก 89 – 3,314.5 m²/g)",
                    )
                with l2_c2:
                    st.number_input(
                        "V_total (cm³/g)",
                        min_value=0.05,
                        max_value=3.00,
                        step=0.05,
                        format="%.3f",
                        key="pred_v_total",
                        help="ปริมาตรรูพรุนรวม (ช่วงข้อมูลฝึก 0.067 – 2.58 cm³/g)",
                    )
                with l2_c3:
                    st.number_input(
                        "V_micro (cm³/g)",
                        min_value=0.01,
                        max_value=1.50,
                        step=0.05,
                        format="%.3f",
                        key="pred_v_micro",
                        help="ปริมาตรไมโครพอร์ (ช่วงข้อมูลฝึก 0.053 – 1.01 cm³/g)",
                    )
                st.checkbox(
                    "ระบุองค์ประกอบธาตุเพิ่มเติม (raw C/N/O และ char N/O)",
                    key="pred_use_proximate",
                    help="หากไม่ระบุ ระบบจะเติมค่ามัธยฐานตามกลุ่มชีวมวลจากชุดข้อมูลฝึกโดยอัตโนมัติ",
                )
                if st.session_state.get("pred_use_proximate"):
                    el_c1, el_c2, el_c3 = st.columns(3, gap="small")
                    with el_c1:
                        st.number_input("raw_C (%)", min_value=20.0, max_value=70.0, step=1.0, format="%.1f", key="pred_raw_C")
                    with el_c2:
                        st.number_input("raw_N (%)", min_value=0.1, max_value=5.0, step=0.1, format="%.2f", key="pred_raw_N")
                    with el_c3:
                        st.number_input("raw_O (%)", min_value=20.0, max_value=75.0, step=1.0, format="%.1f", key="pred_raw_O")
                    el_c4, el_c5 = st.columns(2, gap="small")
                    with el_c4:
                        st.number_input("char_N (%)", min_value=0.0, max_value=10.0, step=0.1, format="%.2f", key="pred_char_N")
                    with el_c5:
                        st.number_input("char_O (%)", min_value=5.0, max_value=55.0, step=1.0, format="%.1f", key="pred_char_O")

    inputs = {
        "biomass": st.session_state["pred_biomass"],
        "activator": st.session_state["pred_activator"],
        "ratio": float(st.session_state["pred_ratio"]),
        "carb_temp": int(st.session_state["pred_carb_temp"]),
        "act_temp": int(st.session_state["pred_act_temp"]),
        "act_time": float(st.session_state["pred_act_time"]),
        "n_doped": bool(st.session_state["pred_n_doped"]),
        "meas_temp": int(st.session_state["pred_meas_temp"]),
        "measure_pressure": float(st.session_state["pred_measure_pressure"]),
    }
    if selected_level == 2:
        inputs["S_BET"] = float(st.session_state["pred_s_bet"])
        inputs["V_total"] = float(st.session_state["pred_v_total"])
        inputs["V_micro"] = float(st.session_state["pred_v_micro"])
        if st.session_state.get("pred_use_proximate"):
            inputs["raw_C"] = float(st.session_state["pred_raw_C"])
            inputs["raw_N"] = float(st.session_state["pred_raw_N"])
            inputs["raw_O"] = float(st.session_state["pred_raw_O"])
            inputs["char_N"] = float(st.session_state["pred_char_N"])
            inputs["char_O"] = float(st.session_state["pred_char_O"])

    res = mock_engine.predict_uptake(inputs, level=selected_level)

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

        tip_mmol = _tooltip_html(
            "มิลลิโมลต่อกรัม (mmol/g) คือหน่วยวัดปริมาณแก๊ส CO2 ที่ถ่านกัมมันต์ 1 กรัมดูดซับได้ "
            "เช่น 4.0 mmol/g เท่ากับจับ CO2 ได้ประมาณ 176 มิลลิกรัม (หรือ 176 กิโลกรัมต่อถ่าน 1 ตัน)",
            align="left",
            aria_label="คำอธิบายหน่วย mmol/g",
        )
        tip_ci = _tooltip_html(
            "ช่วงความเชื่อมั่น 80% (Conformal Prediction) คือช่วงค่าที่ระบบมั่นใจอย่างน้อย 80% "
            "ว่าผลการทดลองจริงจะตกอยู่ในช่วงนี้ ยิ่งช่วงแคบแสดงว่าข้อมูลอ้างอิงในย่านนี้มีความแน่นอนสูง",
            align="left",
            aria_label="คำอธิบายช่วงความเชื่อมั่น 80%",
        )
        tip_ood = _tooltip_html(
            "การตรวจสอบนอกขอบเขต (OOD) ช่วยเตือนเมื่อสภาวะที่กรอกแปลกไปจากสูตรที่เคยมีในงานวิจัยอ้างอิง "
            "ทำให้รู้ล่วงหน้าว่าค่าทำนายมีความเสี่ยงคลาดเคลื่อนหรือไม่",
            align="left",
            aria_label="คำอธิบายการตรวจสอบนอกขอบเขต OOD",
        )
        tip_mahal = _tooltip_html(
            "ระยะห่าง Mahalanobis ใช้วัดว่าสภาวะที่กรอกอยู่ห่างจากกลุ่มข้อมูลงานวิจัยเดิมมากแค่ไหน "
            "ค่ายิ่งน้อย (< 2.4) ยิ่งใกล้เคียงข้อมูลจริง หากเกิน 3.8 ถือว่าอยู่นอกขอบเขตข้อมูลฝึก",
            align="right",
            aria_label="คำอธิบายระยะห่าง Mahalanobis",
        )
        tip_shap = _tooltip_html(
            "กราฟ SHAP แสดงให้เห็นว่าแต่ละปัจจัยช่วย 'เพิ่ม' (แถบสีเขียวขวา) หรือ 'ลด' (แถบสีแดงซ้าย) "
            "ความสามารถในการดูดซับ CO2 มากน้อยแค่ไหน เมื่อเทียบกับค่าเฉลี่ยของงานวิจัยทั้งหมด",
            align="left",
            aria_label="คำอธิบายกราฟ SHAP",
        )

        result_card_html = (
            "<div class='result-sheet'>"
            f"<div class='result-heading'>ค่าทำนายความสามารถในการดูดซับ CO2 "
            f"(ที่ความดัน {inputs['measure_pressure']:.2f} bar, {inputs['meas_temp']} °C)</div>"
            "<div class='uptake-row'>"
            f"<span class='uptake-num'>{uptake:.2f}</span>"
            f"<span class='uptake-unit'>mmol/g {tip_mmol}</span>"
            "</div>"
            f"<div class='uptake-caption'>เทียบเท่าน้ำหนักแก๊สคาร์บอนไดออกไซด์ <span class='mono-val'>{mg_g:.1f} mg/g</span> ถ่านกัมมันต์ "
            f"• โมเดล <strong>Level {res.get('model_level', 1)} ({html.escape(str(res.get('model_name', 'RF')))})</strong> "
            f"• q̂₈₀ = ±{float(res.get('q_hat_80', 1.26)):.2f} mmol/g</div>"
            "<div class='ci-box'>"
            "<div class='ci-top'>"
            f"<span class='ci-label'>ช่วงความเชื่อมั่น 80% (Conformal Prediction) {tip_ci}</span>"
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
            f"<span class='conf-status' style='color:{pal['color']};'>สถานะความเชื่อมั่น: {html.escape(res['status_label'])} {tip_ood}</span>"
            f"<span class='conf-dist'>ระยะห่าง Mahalanobis: {res['mahalanobis_dist']:.2f} {tip_mahal}</span>"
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
            f"<div class='shap-title'>เหตุผลประกอบการทำนาย (กราฟ SHAP รายกรณี) {tip_shap}</div>"
            f"<div class='shap-sub'>เทียบจากค่าฐานเฉลี่ยชุดข้อมูลฝึก <span class='mono-val'>{res['base_value']:.2f} mmol/g</span> "
            "(แถบสีเขียวทางขวา = เพิ่มการดูดซับ, แถบสีแดงอิฐทางซ้าย = ลดการดูดซับ)</div>"
            f"{''.join(bar_rows)}"
            f"<ul class='shap-bullets'>{''.join(bullet_rows)}</ul>"
            "</div>"
        )
        st.markdown(shap_html, unsafe_allow_html=True)

        report_html = _build_printable_report_html(inputs, res)
        predict_csv_bytes = _build_prediction_csv(inputs, res)
        dl_col1, dl_col2 = st.columns(2, gap="small")
        with dl_col1:
            st.download_button(
                label="ดาวน์โหลดสรุปผลการคัดกรอง (.html สำหรับสั่งพิมพ์ PDF)",
                data=report_html.encode("utf-8"),
                file_name=f"co2_screening_{inputs['meas_temp']}C.html",
                mime="text/html",
                use_container_width=True,
                help="ดาวน์โหลดรายงานสรุปผลแบบหน้าเดียว เพื่อเปิดพิมพ์หรือบันทึกเป็นไฟล์ PDF",
            )
        with dl_col2:
            st.download_button(
                label="ดาวน์โหลดตารางผลลัพธ์การทำนาย (.csv)",
                data=predict_csv_bytes,
                file_name=f"co2_prediction_{inputs['meas_temp']}C.csv",
                mime="text/csv",
                use_container_width=True,
                help="ดาวน์โหลดตารางค่าทำนาย ช่วงความเชื่อมั่น และปัจจัย SHAP เป็นไฟล์ CSV (รองรับภาษาไทยใน Excel)",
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

    tip_rec_mmol = _tooltip_html(
        "ค่าทำนายเป็นหน่วย mmol/g (ปริมาณ CO2 ที่ถ่าน 1 กรัมจับได้) พร้อมช่วงความเชื่อมั่น 80% จาก Conformal Prediction",
        align="left",
        aria_label="คำอธิบายหน่วยและช่วงความเชื่อมั่น",
    )
    st.markdown(
        f"<h4 style='margin:0.4rem 0 0.5rem 0;'>5 สภาวะการผลิตที่เหมาะสมที่สุดสำหรับ {html.escape(rec_biomass)} "
        f"(ไม่เกิน {rec_max_temp} °C, วัดที่ {rec_meas_temp} °C) {tip_rec_mmol}</h4>",
        unsafe_allow_html=True,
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

    recommend_csv_bytes = _build_recommend_csv(rec_biomass, int(rec_meas_temp), recs)
    st.download_button(
        label="ดาวน์โหลดรายการ 5 สภาวะแนะนำ (.csv)",
        data=recommend_csv_bytes,
        file_name=f"co2_top5_recommended_{int(rec_meas_temp)}C.csv",
        mime="text/csv",
        help="ดาวน์โหลดตารางสภาวะการผลิตแนะนำ 5 อันดับแรกเป็นไฟล์ CSV (รองรับภาษาไทยใน Excel)",
    )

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


def _fmt_metric(val: object) -> str:
    try:
        fval = float(val)
        if fval != fval:  # NaN
            return "—"
        return f"{fval:.4f}"
    except (TypeError, ValueError):
        return "—"


def _render_metrics_tab() -> None:
    model_info = mock_engine.get_model_info()
    p3_eval = mock_engine.get_p3_evaluation()
    l1_info = model_info.get("level1", {})
    l2_info = model_info.get("level2", {})

    st.markdown(
        "<div class='proto-note'>"
        "<strong>สถานะโมเดล ML จริง (Active Trained Models):</strong> "
        f"Level 1 ใช้ <strong>{html.escape(str(l1_info.get('model_name', 'RF')))}</strong> (ก่อนสังเคราะห์, "
        f"q̂₈₀ = ±{float(l1_info.get('q_hat_80', 1.2613)):.4f} mmol/g) และ "
        f"Level 2 ใช้ <strong>{html.escape(str(l2_info.get('model_name', 'LightGBM')))}</strong> (หลังวิเคราะห์รูพรุน, "
        f"q̂₈₀ = ±{float(l2_info.get('q_hat_80', 0.9718)):.4f} mmol/g) "
        f"— ฝึกบนข้อมูลจริง {int(l1_info.get('training_doi_count', 31))} DOIs (427 แถว), "
        f"ปรับเทียบ Conformal {int(l1_info.get('calibration_doi_count', 8))} DOIs ({int(l1_info.get('calibration_n', 49))} แถว), "
        "และประเมินบนชุดทดสอบล็อก P3 Temporal Holdout (58 แถว)"
        "</div>",
        unsafe_allow_html=True,
    )

    if p3_eval:
        c1, c2 = st.columns(2, gap="medium")
        for col, row in zip([c1, c2], p3_eval):
            with col:
                lvl_label = "Level 1 (ก่อนสังเคราะห์)" if "1" in str(row.get("Level", "")) else "Level 2 (หลังวิเคราะห์รูพรุน)"
                st.markdown(
                    "<div class='result-sheet' style='margin-bottom:0.8rem;'>"
                    f"<div class='result-heading'>{html.escape(lvl_label)} — {html.escape(str(row.get('Best_Model', '')))}</div>"
                    "<div style='display:grid; grid-template-columns:repeat(3, 1fr); gap:0.5rem; margin-top:0.5rem; font-size:0.86rem;'>"
                    f"<div><span style='color:#4A544E;'>P3 R²</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_R2'))}</strong></div>"
                    f"<div><span style='color:#4A544E;'>P3 RMSE</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_RMSE'))}</strong></div>"
                    f"<div><span style='color:#4A544E;'>P3 MAE</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_MAE'))}</strong></div>"
                    f"<div><span style='color:#4A544E;'>Spearman ρ</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_Spearman_rho'))}</strong></div>"
                    f"<div><span style='color:#4A544E;'>PICP (80%)</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_PICP_80'))}</strong></div>"
                    f"<div><span style='color:#4A544E;'>MPIW (80%)</span><br><strong class='mono-val'>{_fmt_metric(row.get('P3_MPIW_80'))}</strong></div>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )

    level_choice = st.radio(
        "เลือกระดับโมเดลที่ต้องการดูรายละเอียด Benchmark และความสำคัญตัวแปร (SHAP)",
        options=[1, 2],
        format_func=lambda lvl: "Level 1 — Random Forest (RF)" if lvl == 1 else "Level 2 — LightGBM",
        horizontal=True,
        key="metrics_level_choice",
    )

    col_bench, col_shap = st.columns([6, 5], gap="large")
    with col_bench:
        st.markdown("##### ตารางเปรียบเทียบโมเดล (P0 / P1 / P2 / P3 Temporal & Leakage Gap)")
        bench_df = mock_engine.get_benchmark_df(level=int(level_choice))
        rows_html: list[str] = []
        best_model = str((l1_info if level_choice == 1 else l2_info).get("model_name", ""))
        for _, r in bench_df.iterrows():
            m_name = str(r.get("Model", ""))
            cls = " class='top-model'" if m_name == best_model else ""
            rows_html.append(
                f"<tr{cls}>"
                f"<td><strong>{html.escape(m_name)}</strong></td>"
                f"<td class='num'>{_fmt_metric(r.get('P0_Random'))}</td>"
                f"<td class='num'>{_fmt_metric(r.get('P1_Group_DOI'))}</td>"
                f"<td class='num'>{_fmt_metric(r.get('P2_Leave_Biomass'))}</td>"
                f"<td class='num'>{_fmt_metric(r.get('P3_Temporal'))}</td>"
                f"<td class='num'>{_fmt_metric(r.get('Leakage_Gap'))}</td>"
                "</tr>"
            )
        bench_html = (
            "<div class='lab-table-wrap'><table class='lab-table'>"
            "<thead><tr>"
            "<th>Model</th>"
            "<th class='num'>P0 Random</th>"
            "<th class='num'>P1 Group DOI</th>"
            "<th class='num'>P2 Leave-Biomass</th>"
            "<th class='num'>P3 Temporal</th>"
            "<th class='num'>Leakage Gap</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table></div>"
        )
        st.markdown(bench_html, unsafe_allow_html=True)

    with col_shap:
        st.markdown("##### อันดับความสำคัญตัวแปร (Global Mean |SHAP|)")
        shap_items = mock_engine.get_shap_importance(level=int(level_choice), top_n=10)
        max_shap = max((float(x["mean_abs_shap"]) for x in shap_items), default=1.0) or 1.0
        shap_rows: list[str] = []
        for item in shap_items:
            val = float(item["mean_abs_shap"])
            pct = min(100.0, (val / max_shap) * 100.0)
            shap_rows.append(
                "<div style='display:grid; grid-template-columns:1.4fr 1.6fr 0.6fr; align-items:center; gap:0.5rem; margin-bottom:0.42rem; font-size:0.84rem;'>"
                f"<div class='mono-val' style='overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>{html.escape(str(item['feature']))}</div>"
                "<div style='background:#ECEFEA; border-radius:3px; height:10px; overflow:hidden;'>"
                f"<div style='background:#23533A; width:{pct:.1f}%; height:100%;'></div></div>"
                f"<div class='mono-val' style='text-align:right;'>{val:.4f}</div>"
                "</div>"
            )
        st.markdown(
            f"<div class='shap-panel'>{''.join(shap_rows)}</div>",
            unsafe_allow_html=True,
        )

    with st.expander(f"ขอบเขตข้อมูลฝึกจริงของ Level {level_choice} (Training Ranges)", expanded=False):
        ranges = mock_engine.get_training_ranges(level=int(level_choice))
        range_rows = "".join(
            "<tr>"
            f"<td><strong>{html.escape(r['parameter'])}</strong></td>"
            f"<td class='num'>{html.escape(r['min_max'])}</td>"
            f"<td>{html.escape(r['unit'])}</td>"
            f"<td>{html.escape(r['note'])}</td>"
            "</tr>"
            for r in ranges
        )
        st.markdown(
            "<div class='lab-table-wrap'><table class='lab-table'>"
            "<thead><tr><th>ตัวแปร</th><th class='num'>ช่วงข้อมูลฝึก</th><th>หน่วย</th><th>หมายเหตุ</th></tr></thead>"
            f"<tbody>{range_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    masthead_html = (
        "<div class='lab-masthead'>"
        "<h1 class='lab-title'>ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์จากชีวมวลเหลือทิ้งทางการเกษตร</h1>"
        "<div style='font-size:0.86rem; color:#23533A; margin-top:0.28rem;'>"
        "ขับเคลื่อนด้วยโมเดล ML ที่ฝึกจริง: Level 1 Random Forest (ก่อนสังเคราะห์) และ Level 2 LightGBM (หลังวิเคราะห์รูพรุน) พร้อม Conformal Prediction 80%"
        "</div>"
        "</div>"
    )
    st.markdown(masthead_html, unsafe_allow_html=True)

    tab_predict, tab_recommend, tab_metrics = st.tabs(["โหมดทำนาย", "โหมดแนะนำ", "ประสิทธิภาพโมเดล"])

    with tab_predict:
        _render_predict_tab()
    with tab_recommend:
        _render_recommend_tab()
    with tab_metrics:
        _render_metrics_tab()

    footer_html = (
        "<div class='lab-footer'>"
        "<span>ระบบคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์จากชีวมวล</span>"
        "<span>ภาพพื้นหลัง: กะลาและเปลือกมะพร้าว เกาะหมาก จ.ตราด โดย Vyacheslav Argenberg "
        "(<a href='https://commons.wikimedia.org/wiki/File:Koh_Mak_(island),_Thailand,_Coconut_shells.jpg' target='_blank' rel='noopener noreferrer'>CC BY 4.0</a>)</span>"
        "</div>"
    )
    st.markdown(footer_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
