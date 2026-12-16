"""Pure-Python bilingual (Thai/English) PDF report generator using fpdf2 + uharfbuzz."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any

from fpdf import FPDF
from fpdf.enums import Align, XPos, YPos
from fpdf.fonts import FontFace

_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_FONT_REGULAR = _FONT_DIR / "Sarabun-Regular.ttf"
_FONT_BOLD = _FONT_DIR / "Sarabun-Bold.ttf"
_FONT_FAMILY = "Sarabun"

_C_PRIMARY = (31, 77, 54)      # #1F4D36
_C_TEXT = (22, 33, 27)         # #16211B
_C_MUTED = (85, 97, 90)        # #55615A
_C_BORDER = (220, 223, 216)    # #DCDFD8
_C_SURFACE = (247, 246, 241)   # #F7F6F1
_C_WHITE = (255, 255, 255)
_C_HIGHLIGHT = (238, 246, 241) # #EEF6F1

_STATUS_COLORS: dict[str, dict[str, tuple[int, int, int]]] = {
    "high": {
        "text": (31, 77, 54),
        "bg": (238, 246, 241),
        "border": (184, 214, 195),
    },
    "medium": {
        "text": (146, 64, 14),
        "bg": (254, 247, 230),
        "border": (232, 201, 135),
    },
    "low": {
        "text": (180, 83, 9),
        "bg": (255, 244, 229),
        "border": (230, 184, 138),
    },
    "ood": {
        "text": (153, 27, 27),
        "bg": (253, 236, 236),
        "border": (229, 169, 169),
    },
}

_THAI_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")

_CROP_EN_MAP: dict[str, str] = {
    "เปลือกแข็ง/เมล็ด (เช่น กะลามะพร้าว)": "Hard Shell / Seed (e.g., coconut shell)",
    "เปลือกผลไม้ (เช่น ส้มโอ ทุเรียน กล้วย)": "Fruit Peel (e.g., pomelo, durian, banana)",
    "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)": "Straw–Husk–Bagasse (e.g., bagasse, rice husk, rice straw, corncob)",
    "อื่น ๆ (เช่น ไม้ไผ่ เศษไม้)": "Other Biomass (e.g., bamboo, wood waste)",
    "กะลามะพร้าว": "Coconut Shell",
    "เปลือกผลไม้ (ส้มโอ ทุเรียน กล้วย)": "Fruit Peel (Pomelo, Durian, Banana)",
    "เปลือกส้มโอและผลไม้": "Fruit Peel",
    "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)": "Fruit Peel",
    "ชานอ้อย": "Sugarcane Bagasse",
    "แกลบและฟางข้าว": "Rice Husk & Straw",
    "ซังข้าวโพด": "Corncob",
    "ไม้ไผ่และเศษไม้": "Bamboo & Wood Waste",
    "เปลือกแข็ง/เมล็ด": "Hard Shell / Seed",
    "เปลือกผลไม้": "Fruit Peel",
    "ฟาง-แกลบ-ชานอ้อย": "Straw–Husk–Bagasse",
    "อื่น ๆ": "Other Biomass",
    "อื่นๆ": "Other Biomass",
    "อื่น": "Other Biomass",
    "ไม้/อื่นๆ": "Wood / Other Biomass",
    "สาหร่าย": "Algae",
}

_ACTIVATOR_EN_MAP: dict[str, str] = {
    "CO2 (กายภาพ)": "CO2 (Physical)",
    "CO2 (ไอน้ำ/ก๊าซ)": "CO2 (Gas/Steam)",
    "Steam (กายภาพ)": "Steam (Physical)",
}

_STATUS_LABELS_EN: dict[str, str] = {
    "high": "High Reliability (Within training range with lab measurements)",
    "medium": "Caution (Near range boundary or limited training samples)",
    "low": "Preliminary Trend Estimate (No BET / porosity lab data)",
    "ood": "Out of Training Range (Interpret prediction with caution)",
}

_CONFIDENCE_EN_MAP: dict[str, str] = {
    "ความเชื่อมั่นสูง": "High Reliability",
    "ควรระวัง (ตัวอย่างจำกัด)": "Caution (Limited Samples)",
    "แนวโน้มเบื้องต้น": "Preliminary Trend",
    "ช่วงกว้าง ควรระวัง": "Wide Interval — Caution",
    "นอกขอบเขตข้อมูล": "Out of Training Range",
}

_THAI_TO_EN_PHRASES: tuple[tuple[str, str], ...] = (
    (
        "อุณหภูมิคาร์บอไนซ์สูงกว่าหรือเท่ากับอุณหภูมิกระตุ้น ซึ่งเป็นสภาวะที่ผิดปกติในการสังเคราะห์",
        "Carbonization temperature is >= activation temperature, an atypical synthesis condition",
    ),
    (
        "พื้นที่ผิว S_BET ต่ำกว่า 150 m²/g (ข้อมูลฝึกมีน้อย ความคลาดเคลื่อนสูง)",
        "BET surface area (S_BET) is below 150 m²/g (sparse training data; higher uncertainty)",
    ),
    (
        "เหมาะสำหรับคัดกรองสภาวะก่อนทดลองจริง หากต้องการผลแม่นยำขึ้นให้กรอกค่า S_BET หรือปริมาตรรูพรุน",
        "Suitable for initial screening only; enter BET surface area (S_BET) or pore volume for higher accuracy",
    ),
    (
        "สภาวะการสังเคราะห์รวมอยู่ใกล้ขอบการกระจายตัวของชุดข้อมูลฝึก",
        "Combined synthesis conditions lie near the boundary of the training data distribution",
    ),
    ("เพื่อให้ผลรวมตรงกับค่าทำนาย", "so contributions match the predicted uptake"),
    ("อยู่นอกช่วงข้อมูลฝึก", "is outside the training data range"),
    ("อยู่ใกล้ขอบเขตของชุดข้อมูลฝึก", "is near the training data boundary"),
    ("ตัวแปรอื่นรวม", "Other Factors (Net Residual)"),
    ("การเติมสารไนโตรเจน (N-doping)", "Nitrogen Doping (N-doping)"),
    ("อัตราส่วนสารกระตุ้นต่อชีวมวล", "Impregnation Ratio (Agent : Biomass)"),
    ("อุณหภูมิขณะวัดการดูดซับ", "Adsorption Temperature"),
    ("ความดันขณะวัดการดูดซับ", "Adsorption Pressure"),
    ("กลุ่มวัตถุดิบชีวมวล", "Biomass Group"),
    ("ชนิดสารกระตุ้น", "Activating Agent"),
    ("อุณหภูมิคาร์บอไนซ์", "Carbonization Temperature"),
    ("อุณหภูมิกระตุ้น", "Activation Temperature"),
    ("เวลากระตุ้น", "Activation Time"),
    ("พื้นที่ผิวจำเพาะ (S_BET)", "BET Surface Area (S_BET)"),
    ("ปริมาตรรูพรุนรวม (V_total)", "Total Pore Volume (V_total)"),
    ("ปริมาตรไมโครพอร์ (V_micro)", "Micropore Volume (V_micro)"),
    ("ปริมาณคาร์บอนตั้งต้น (raw_C)", "Raw Biomass Carbon (raw_C)"),
    ("ปริมาณไนโตรเจนตั้งต้น (raw_N)", "Raw Biomass Nitrogen (raw_N)"),
    ("ปริมาณออกซิเจนตั้งต้น (raw_O)", "Raw Biomass Oxygen (raw_O)"),
    ("ปริมาณไนโตรเจนในถ่าน (char_N)", "Biochar Nitrogen (char_N)"),
    ("ปริมาณออกซิเจนในถ่าน (char_O)", "Biochar Oxygen (char_O)"),
    ("เพิ่มค่าทำนาย", "increases prediction"),
    ("ลดค่าทำนาย", "decreases prediction"),
    ("ไม่เติมไนโตรเจน", "Un-doped"),
    ("เติมไนโตรเจน", "N-doped"),
    (" ชม.", " h"),
)

_ACT_REASONS_TH_TO_EN: tuple[tuple[str, str], ...] = (
    (
        "ช่วยกัดกร่อนผนังคาร์บอนให้เกิดรูพรุนขนาดเล็กกว่า 0.7 nm ได้ดีเยี่ยม",
        "KOH chemical etching generates abundant ultramicropores (< 0.7 nm) favorable for CO2 capture.",
    ),
    (
        "ด่างแก่ที่ช่วยกัดกร่อนสร้างรูพรุนขนาดเล็กได้ดีและมีต้นทุนต่ำกว่า KOH",
        "NaOH provides strong alkaline etching for micropore development at lower reagent cost than KOH.",
    ),
    (
        "เปิดรูพรุนไมโครพอร์ได้ดีโดยกัดกร่อนเตาน้อยกว่าด่างแก่",
        "K2CO3 develops microporosity with milder reactor corrosion than strong hydroxide alkalis.",
    ),
    (
        "ช่วยดึงน้ำและสร้างรูพรุนได้ดีในช่วงอุณหภูมิต่ำถึงปานกลาง",
        "ZnCl2 promotes dehydration and cross-linking to form pores at low-to-moderate activation temperatures.",
    ),
    (
        "เกิดพันธะฟอสเฟตช่วยคงผลผลิตถ่านที่อุณหภูมิปานกลางและล้างออกง่าย",
        "H3PO4 forms phosphate linkages that preserve carbon yield at moderate temperatures and wash out easily.",
    ),
    (
        "กระตุ้นทางกายภาพด้วยแก๊ส CO2 โดยไม่ใช้สารเคมีกัดกร่อนและไม่เกิดน้ำเสียด่าง",
        "Physical activation with CO2 gas develops porosity without corrosive chemical reagents or alkaline wastewater.",
    ),
    (
        "กระตุ้นทางกายภาพด้วยไอน้ำ ช่วยเปิดรูพรุนโดยไม่ใช้สารเคมีกัดกร่อนและไม่เกิดน้ำเสียด่าง",
        "Physical activation with steam opens micropores without corrosive chemical reagents or alkaline wastewater.",
    ),
    (
        "ช่วยพัฒนาโครงสร้างรูพรุนสำหรับดักจับ CO2",
        "Develops porous carbon structure suitable for CO2 adsorption.",
    ),
)


def _norm_lang(lang: str | None) -> str:
    return "en" if str(lang or "th").strip().lower() == "en" else "th"


def _contains_thai(text: str) -> bool:
    return bool(_THAI_CHAR_RE.search(text))


def _is_gas_activator(activator: str) -> bool:
    return activator in ("CO2", "Steam") or str(activator).startswith("CO2") or str(activator).startswith("Steam")


def _lookup_crop_en_from_ui_data(crop_name: str) -> str | None:
    try:
        from web import ui_data as _ui_data  # type: ignore
    except ImportError:
        try:
            import ui_data as _ui_data  # type: ignore
        except ImportError:
            return None
    for item in getattr(_ui_data, "FARMER_CROPS", ()):
        if item.get("name") == crop_name and item.get("name_en"):
            return str(item["name_en"])
    return None


def _localize_crop_name(crop_name: str, lang: str) -> str:
    raw = str(crop_name or "").strip()
    if _norm_lang(lang) != "en" or not raw:
        return raw

    ui_en = _lookup_crop_en_from_ui_data(raw)
    if ui_en:
        return ui_en
    if raw in _CROP_EN_MAP:
        return _CROP_EN_MAP[raw]

    for th_key in sorted(_CROP_EN_MAP, key=len, reverse=True):
        if th_key in raw:
            return _CROP_EN_MAP[th_key]

    return "Agricultural Biomass" if _contains_thai(raw) else raw


def _localize_activator(activator: str, lang: str) -> str:
    raw = str(activator or "").strip()
    if _norm_lang(lang) != "en" or not raw:
        return raw
    if raw in _ACTIVATOR_EN_MAP:
        return _ACTIVATOR_EN_MAP[raw]
    out = raw.replace(" หรือ ", " or ")
    if _contains_thai(out):
        for th_key, en_val in _ACTIVATOR_EN_MAP.items():
            out = out.replace(th_key, en_val)
    return out


def _replace_thai_phrases_en(text: str) -> str:
    out = text
    for th_phrase, en_phrase in _THAI_TO_EN_PHRASES:
        if th_phrase in out:
            out = out.replace(th_phrase, en_phrase)
    for th_crop in sorted(_CROP_EN_MAP, key=len, reverse=True):
        if th_crop in out:
            out = out.replace(th_crop, _CROP_EN_MAP[th_crop])
    return out


def _localize_ood_reason(reason: str, lang: str) -> str:
    text = str(reason or "").strip()
    if _norm_lang(lang) != "en" or not _contains_thai(text):
        return text

    m_limited = re.match(
        r"^สารกระตุ้น\s+(.+?)\s+มีจำนวนตัวอย่างในชุดข้อมูลฝึกจำกัด\s*\(<\s*15\s*แถว\)$",
        text,
    )
    if m_limited:
        act = _localize_activator(m_limited.group(1), "en")
        return f"Activating agent {act} has limited training samples (< 15 records)"

    translated = _replace_thai_phrases_en(text)
    translated = re.sub(r"\s{2,}", " ", translated).strip()
    if _contains_thai(translated):
        return "Synthesis parameters require caution relative to training data distribution."
    return translated


def _localize_status_label(status_label: str, tier: str, lang: str) -> str:
    label = str(status_label or "").strip()
    if _norm_lang(lang) != "en":
        return label
    if label and not _contains_thai(label):
        return label
    return _STATUS_LABELS_EN.get(tier, _STATUS_LABELS_EN["low"])


def _localize_shap_text(text: str, lang: str) -> str:
    val = str(text or "").strip()
    if _norm_lang(lang) != "en" or not _contains_thai(val):
        return val
    out = _replace_thai_phrases_en(val)
    out = out.replace("Other Factors (Net Residual) increases prediction", "Other factors increase prediction")
    out = out.replace("Other Factors (Net Residual) decreases prediction", "Other factors decrease prediction")
    if _contains_thai(out):
        out = re.sub(r"[\u0e00-\u0e7f]+(?:\s*[\u0e00-\u0e7f]+)*", "", out)
        out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out or "Additional model factor"


def _localize_ratio_str(ratio_str: str, activator: str, ratio_val: Any, lang: str) -> str:
    raw = str(ratio_str or "").strip()
    if _norm_lang(lang) != "en":
        return raw
    if raw and not _contains_thai(raw):
        return raw
    if _is_gas_activator(activator) or "ไม่ใช้สารเคมี" in raw:
        return "Gas (0.0)"
    try:
        return f"{float(ratio_val):.1f} : 1"
    except (TypeError, ValueError):
        return "—"


def _localize_n_table_text(row: dict[str, Any], lang: str) -> str:
    raw_txt = str(row.get("n_doped_text") or "").strip()
    if _norm_lang(lang) != "en":
        return raw_txt or ("เติม" if row.get("n_doped") else "ไม่เติม")
    if raw_txt and not _contains_thai(raw_txt):
        return raw_txt
    th_map = {"เลือกได้": "Optional", "เติม": "N-doped", "ไม่เติม": "Un-doped"}
    if raw_txt in th_map:
        return th_map[raw_txt]
    if row.get("n_either"):
        return "Optional"
    return "N-doped" if row.get("n_doped") else "Un-doped"


def _localize_confidence(conf: str, lang: str) -> str:
    text = str(conf or "").strip()
    if _norm_lang(lang) != "en":
        return text
    if text and not _contains_thai(text):
        return text
    if text.startswith("แนวโน้มเบื้องต้น"):
        return "Preliminary Trend"
    return _CONFIDENCE_EN_MAP.get(text, "Preliminary Trend")


def _localize_recommend_reason(reason: str, row: dict[str, Any], max_temp: int, lang: str) -> str:
    text = str(reason or "").strip()
    if _norm_lang(lang) != "en" or not _contains_thai(text):
        return text

    act_temp = row.get("act_temp", "")
    core = "Develops porous carbon structure suitable for CO2 adsorption."
    for th_core, en_core in _ACT_REASONS_TH_TO_EN:
        if th_core in text:
            core = en_core
            break

    if row.get("n_either"):
        n_note = "N-doping is optional (predicted difference <= 0.05 mmol/g)."
    elif row.get("n_doped"):
        n_note = "Combined with nitrogen doping to introduce basic surface sites for chemical CO2 affinity."
    else:
        n_note = "Focuses on pure micropore development without nitrogen doping."

    merged = row.get("merged_activators") or []
    merge_note = ""
    if len(merged) > 1:
        merged_en = " or ".join(_localize_activator(str(a), "en") for a in merged)
        merge_note = (
            f" Use either {merged_en} individually (not as a mixture); "
            "limited training samples cause identical model predictions."
        )

    return f"{core} Activated at {act_temp} °C (within {max_temp} °C furnace limit). {n_note}{merge_note}"


class _CarbonPDF(FPDF):
    """A4 PDF document configured with bundled Sarabun font and HarfBuzz shaping."""

    def __init__(self, lang: str = "th") -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.lang = _norm_lang(lang)
        if not _FONT_REGULAR.exists() or not _FONT_BOLD.exists():
            raise FileNotFoundError(
                f"Bundled font files not found in {_FONT_DIR}"
            )
        self.add_font(_FONT_FAMILY, "", str(_FONT_REGULAR))
        self.add_font(_FONT_FAMILY, "B", str(_FONT_BOLD))
        self.set_text_shaping(True)
        self.set_margins(left=14, top=14, right=14)
        self.set_auto_page_break(auto=True, margin=15)
        self.add_page()
        self.set_font(_FONT_FAMILY, "", 10)
        self.set_text_color(*_C_TEXT)

    def footer(self) -> None:
        self.set_y(-11)
        self.set_font(_FONT_FAMILY, "", 8)
        self.set_text_color(*_C_MUTED)
        footer_text = (
            f"Page {self.page_no()} / {{nb}}"
            if self.lang == "en"
            else f"หน้า {self.page_no()} / {{nb}}"
        )
        self.cell(
            0,
            5,
            footer_text,
            align="R",
        )

    def section_heading(self, title: str) -> None:
        self.ln(3)
        self.set_font(_FONT_FAMILY, "B", 11.5)
        self.set_text_color(*_C_PRIMARY)
        self.cell(0, 6.5, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        y = self.get_y()
        self.set_draw_color(*_C_BORDER)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(2.5)
        self.set_text_color(*_C_TEXT)

    def note_banner(self, text: str) -> None:
        self.set_fill_color(*_C_SURFACE)
        self.set_draw_color(*_C_BORDER)
        self.set_font(_FONT_FAMILY, "", 8.8)
        self.set_text_color(*_C_MUTED)
        self.multi_cell(
            0,
            4.8,
            text,
            border=1,
            fill=True,
            padding=2.5,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_text_color(*_C_TEXT)


def _draw_header(pdf: _CarbonPDF, title: str, subtitle: str) -> None:
    pdf.set_font(_FONT_FAMILY, "B", 14.5)
    pdf.set_text_color(*_C_TEXT)
    pdf.multi_cell(0, 6.5, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(0.8)
    pdf.set_font(_FONT_FAMILY, "", 9)
    pdf.set_text_color(*_C_MUTED)
    pdf.multi_cell(0, 4.8, subtitle, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)
    pdf.set_text_color(*_C_TEXT)


def _safe_float(val: Any, default: float | None = 0.0) -> float | None:
    if val is None or (isinstance(val, str) and not val.strip()):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return default if num != num else num


def _safe_int(val: Any, default: int | None = 0) -> int | None:
    if val is None or (isinstance(val, str) and not val.strip()) or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        num = _safe_float(val, default=None)
        if num is None or num in (float("inf"), float("-inf")):
            return default
        return int(num)


def _fmt_temp(val: Any) -> str:
    num = _safe_float(val, default=None)
    if num is None:
        return "–"
    return f"{int(num)} °C" if num.is_integer() else f"{num:g} °C"


def build_predict_pdf(
    inputs: dict[str, Any],
    res: dict[str, Any],
    lang: str = "th",
) -> bytes:
    """Build a Thai or English PDF summary report for a single CO2 adsorption prediction."""
    norm_lang = _norm_lang(lang)
    is_en = norm_lang == "en"
    pdf = _CarbonPDF(lang=norm_lang)
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    model_level = int(res.get("model_level", 1) or 1)
    model_name = str(res.get("model_name", "RF"))

    if is_en:
        mode_desc = f"With Lab Data ({model_name})" if model_level == 2 else f"Synthesis-Only ({model_name})"
        _draw_header(
            pdf,
            "CO2 Adsorption Screening Summary for Biomass-Derived Activated Carbon",
            (
                f"Agricultural Biomass Activated Carbon Screening System | "
                f"{mode_desc} | Generated: {timestamp_str}"
            ),
        )
    else:
        mode_desc = f"รวมผลแล็บ ({model_name})" if model_level == 2 else f"สภาวะการผลิตล้วน ({model_name})"
        _draw_header(
            pdf,
            "ใบสรุปผลการคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์",
            (
                f"ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตร | "
                f"โมเดล{mode_desc} | "
                f"วันที่บันทึก: {timestamp_str} น."
            ),
        )

    # Two side-by-side KPI boxes
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    gap = 4.0
    box_w = (usable_w - gap) / 2.0
    box_h = 24.0
    top_y = pdf.get_y()
    left_x = pdf.l_margin
    right_x = left_x + box_w + gap

    meas_temp_disp = _fmt_temp(inputs.get("meas_temp", 25))
    uptake_mmol = float(_safe_float(res.get("uptake_mmol_g"), 0.0) or 0.0)
    uptake_mg = float(_safe_float(res.get("uptake_mg_g"), 0.0) or 0.0)
    ci_low = float(_safe_float(res.get("ci80_low"), 0.0) or 0.0)
    ci_high = float(_safe_float(res.get("ci80_high"), 0.0) or 0.0)
    base_val = float(_safe_float(res.get("base_value"), 0.0) or 0.0)

    # Left box: Predicted uptake
    pdf.set_fill_color(*_C_WHITE)
    pdf.set_draw_color(*_C_BORDER)
    pdf.rect(left_x, top_y, box_w, box_h, style="DF")
    pdf.set_xy(left_x + 3.5, top_y + 2.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(
        box_w - 7,
        4.5,
        f"Predicted CO2 Uptake (1 bar, {meas_temp_disp})" if is_en else f"ค่าทำนายการดูดซับ CO2 (1 bar, {meas_temp_disp})",
    )
    pdf.set_xy(left_x + 3.5, top_y + 8.0)
    pdf.set_font(_FONT_FAMILY, "B", 16)
    pdf.set_text_color(*_C_PRIMARY)
    pdf.cell(box_w - 7, 7.5, f"{uptake_mmol:.2f} mmol/g")
    pdf.set_xy(left_x + 3.5, top_y + 16.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_TEXT)
    pdf.cell(
        box_w - 7,
        4.5,
        (
            f"Equivalent to {uptake_mg:.1f} mg CO2 / g activated carbon"
            if is_en
            else f"เทียบเท่า {uptake_mg:.1f} mg CO2 / g ถ่านกัมมันต์"
        ),
    )

    # Right box: 80% Prediction Interval
    pdf.set_fill_color(*_C_WHITE)
    pdf.set_draw_color(*_C_BORDER)
    pdf.rect(right_x, top_y, box_w, box_h, style="DF")
    pdf.set_xy(right_x + 3.5, top_y + 2.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(
        box_w - 7,
        4.5,
        "80% Prediction Interval" if is_en else "ช่วงทำนาย 80% (Prediction Interval)",
    )
    pdf.set_xy(right_x + 3.5, top_y + 8.0)
    pdf.set_font(_FONT_FAMILY, "B", 16)
    pdf.set_text_color(*_C_TEXT)
    pdf.cell(box_w - 7, 7.5, f"{ci_low:.2f} – {ci_high:.2f} mmol/g")
    pdf.set_xy(right_x + 3.5, top_y + 16.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(
        box_w - 7,
        4.5,
        (
            f"Baseline Value: {base_val:.2f} mmol/g"
            if is_en
            else f"ค่าฐานอ้างอิงชุดข้อมูล (Base value): {base_val:.2f} mmol/g"
        ),
    )

    pdf.set_xy(left_x, top_y + box_h + 3.5)

    # Reliability status & Range Check box
    tier = str(res.get("status_tier", "high"))
    pal = _STATUS_COLORS.get(tier, _STATUS_COLORS["high"])
    status_label = _localize_status_label(str(res.get("status_label", "")), tier, norm_lang)
    ood_reasons = [
        _localize_ood_reason(str(r), norm_lang)
        for r in res.get("ood_reasons", [])
        if r
    ]

    status_lines = [status_label] if status_label else []
    if ood_reasons:
        for reason in ood_reasons:
            status_lines.append(f"• {reason}")
    else:
        status_lines.append(
            "• Within training data range (In-distribution)"
            if is_en
            else "• อยู่ในขอบเขตข้อมูลฝึก (In-distribution)"
        )

    pdf.set_fill_color(*pal["bg"])
    pdf.set_draw_color(*pal["border"])
    pdf.set_font(_FONT_FAMILY, "B", 9.5)
    pdf.set_text_color(*pal["text"])
    box_start_y = pdf.get_y()
    pdf.multi_cell(
        0,
        5.0,
        "\n".join(status_lines),
        border=1,
        fill=True,
        padding=3.0,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    box_end_y = pdf.get_y()
    # Accent bar on left edge
    pdf.set_fill_color(*pal["text"])
    pdf.rect(left_x, box_start_y, 1.4, box_end_y - box_start_y, style="F")

    pdf.ln(2.5)
    pdf.note_banner(
        (
            "Benchmark Reference (Strict Biomass-Holdout): "
            "With Lab Data (BET / Porosity) R² = 0.53 | Synthesis-Only (no lab data) R² = 0.24 "
            "— for preliminary pre-experimental screening only, not a substitute for laboratory testing."
        )
        if is_en
        else (
            "หมายเหตุเกณฑ์อ้างอิง (ทดสอบแยกตามชนิดชีวมวล): "
            "รวมผลแล็บ BET/รูพรุน R² = 0.53 | สภาวะการผลิตล้วน (ไม่มีผลแล็บ) R² = 0.24 "
            "— ใช้คัดกรองเบื้องต้นก่อนทดลอง ไม่ใช่แทนการวัดจริง"
        )
    )

    # Section 1: Synthesis inputs table
    pdf.section_heading(
        "1. Synthesis & Adsorption Measurement Conditions"
        if is_en
        else "1. สภาวะสังเคราะห์และการวัดผล"
    )
    raw_activator = str(inputs.get("activator", ""))
    activator_disp = _localize_activator(raw_activator, norm_lang)
    crop_disp = _localize_crop_name(str(inputs.get("crop_name", "")), norm_lang)
    is_gas = _is_gas_activator(raw_activator)

    ratio_val = _safe_float(inputs.get("ratio"), default=None)
    act_time_val = _safe_float(inputs.get("act_time"), default=None)
    carb_temp_disp = _fmt_temp(inputs.get("carb_temp"))
    act_temp_disp = _fmt_temp(inputs.get("act_temp"))

    if is_en:
        if is_gas:
            ratio_str = "No chemical agent (0.0)"
        elif ratio_val is None:
            ratio_str = "–"
        else:
            ratio_str = f"{ratio_val:.1f} : 1"
        act_time_str = "–" if act_time_val is None else f"{act_time_val:.1f} hours"
        n_txt = "N-doped (e.g., urea)" if inputs.get("n_doped") else "Un-doped"
        input_rows = [
            ("Biomass Feedstock", crop_disp),
            ("Activating Agent", activator_disp),
            ("Nitrogen Doping (N-doping)", n_txt),
            ("Impregnation Ratio (Agent : Biomass)", ratio_str),
            ("Carbonization Temperature", carb_temp_disp),
            ("Activation Temperature", act_temp_disp),
            ("Activation Time", act_time_str),
            ("Adsorption Temperature", meas_temp_disp),
        ]
        col1_hdr, col2_hdr = "Parameter", "Specified Value"
    else:
        if is_gas:
            ratio_str = "ไม่ใช้สารเคมี (0.0)"
        elif ratio_val is None:
            ratio_str = "–"
        else:
            ratio_str = f"{ratio_val:.1f} : 1"
        act_time_str = "–" if act_time_val is None else f"{act_time_val:.1f} ชั่วโมง"
        n_txt = "เติมไนโตรเจน (เช่น ยูเรีย)" if inputs.get("n_doped") else "ไม่เติมไนโตรเจน"
        input_rows = [
            ("ชีวมวลตั้งต้น", crop_disp),
            ("สารกระตุ้น", activator_disp),
            ("การเติมไนโตรเจน", n_txt),
            ("อัตราส่วนสารกระตุ้นต่อชีวมวล", ratio_str),
            ("อุณหภูมิคาร์บอไนซ์", carb_temp_disp),
            ("อุณหภูมิกระตุ้น", act_temp_disp),
            ("เวลากระตุ้น", act_time_str),
            ("อุณหภูมิวัดการดูดซับ", meas_temp_disp),
        ]
        col1_hdr, col2_hdr = "ตัวแปร", "ค่าที่กำหนด"

    header_style = FontFace(emphasis="BOLD", color=_C_TEXT, fill_color=_C_SURFACE)
    pdf.set_font(_FONT_FAMILY, "", 9.0)
    pdf.set_draw_color(*_C_BORDER)
    with pdf.table(
        col_widths=(68, 114),
        headings_style=header_style,
        line_height=4.7,
        padding=(1.4, 2.0),
        text_align=(Align.L, Align.L),
        borders_layout="ALL",
    ) as table:
        hdr = table.row()
        hdr.cell(col1_hdr)
        hdr.cell(col2_hdr)
        for k, v in input_rows:
            row = table.row()
            row.cell(k)
            row.cell(v)

    # Section 2: SHAP table
    pdf.section_heading(
        "2. Feature Attribution (SHAP)"
        if is_en
        else "2. เหตุผลประกอบการทำนายรายตัวแปร (SHAP)"
    )
    shap_items = [
        item
        for item in res.get("shap_items", [])
        if abs(round(float(_safe_float(item.get("impact"), 0.0) or 0.0), 2)) > 0
    ]
    if shap_items:
        pdf.set_font(_FONT_FAMILY, "", 8.7)
        shap_widths = (57, 29, 96) if is_en else (52, 28, 102)
        with pdf.table(
            col_widths=shap_widths,
            headings_style=header_style,
            line_height=4.5,
            padding=(1.35, 1.8),
            text_align=(Align.L, Align.R, Align.L),
            borders_layout="ALL",
        ) as table:
            hdr = table.row()
            if is_en:
                hdr.cell("Feature & Condition")
                hdr.cell("Impact (mmol/g)")
                hdr.cell("Attribution Details")
            else:
                hdr.cell("ตัวแปรและสภาวะ")
                hdr.cell("ผลกระทบ (mmol/g)")
                hdr.cell("คำอธิบายเชิงกลไก")
            for item in shap_items:
                impact = float(_safe_float(item.get("impact"), 0.0) or 0.0)
                row = table.row()
                row.cell(_localize_shap_text(str(item.get("label", "")), norm_lang))
                row.cell(f"{impact:+.2f}")
                row.cell(_localize_shap_text(str(item.get("reason", "")), norm_lang))
    else:
        pdf.set_font(_FONT_FAMILY, "", 9.2)
        pdf.set_text_color(*_C_MUTED)
        pdf.cell(
            0,
            6,
            (
                "No individual feature contributes more than ±0.00 mmol/g net impact."
                if is_en
                else "ไม่มีตัวแปรที่มีผลกระทบสุทธิมากกว่า ±0.00 mmol/g"
            ),
        )

    return bytes(pdf.output())


def build_recommend_pdf(
    crop_name: str,
    max_temp: int,
    meas_temp: int,
    top5: list[dict[str, Any]],
    lang: str = "th",
) -> bytes:
    """Build a Thai or English PDF report for the top-5 recommended synthesis conditions."""
    norm_lang = _norm_lang(lang)
    is_en = norm_lang == "en"
    pdf = _CarbonPDF(lang=norm_lang)
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    crop_disp = _localize_crop_name(crop_name, norm_lang)

    if is_en:
        _draw_header(
            pdf,
            f"Top {len(top5)} Recommended Synthesis Conditions for {crop_disp} (≤ {max_temp} °C, measured at {meas_temp} °C)",
            f"Agricultural Biomass Activated Carbon Screening System | Generated: {timestamp_str}",
        )
    else:
        _draw_header(
            pdf,
            f"{len(top5)} สภาวะการผลิตที่เหมาะสมที่สุดสำหรับ {crop_disp} (ไม่เกิน {max_temp} °C, วัดที่ {meas_temp} °C)",
            f"ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตร | วันที่บันทึก: {timestamp_str} น.",
        )

    spread_note = ""
    if len(top5) >= 2:
        first_uptake = _safe_float(top5[0].get("uptake_mmol_g"), default=None)
        last_uptake = _safe_float(top5[-1].get("uptake_mmol_g"), default=None)
        half_widths = [
            (ci_h - ci_l) / 2.0
            for r in top5
            if (ci_h := _safe_float(r.get("ci80_high"), default=None)) is not None
            and (ci_l := _safe_float(r.get("ci80_low"), default=None)) is not None
        ]
        if first_uptake is not None and last_uptake is not None and half_widths:
            spread = first_uptake - last_uptake
            half_width = max(half_widths)
            if spread < half_width:
                if is_en:
                    spread_note = (
                        f"Note: Rank 1 ({first_uptake:.2f}) and "
                        f"Rank {len(top5)} ({last_uptake:.2f}) "
                        f"differ by {spread:.2f} mmol/g, which is smaller than the prediction interval "
                        f"half-width (±{half_width:.2f} mmol/g) · "
                    )
                else:
                    spread_note = (
                        f"หมายเหตุ: อันดับ 1 ({first_uptake:.2f}) "
                        f"กับอันดับ {len(top5)} ({last_uptake:.2f}) "
                        f"ต่างกัน {spread:.2f} mmol/g ซึ่งน้อยกว่าความกว้างครึ่งช่วงทำนาย "
                        f"(±{half_width:.2f} mmol/g) · "
                    )

    if is_en:
        pdf.note_banner(
            f"{spread_note}Recommendation mode evaluates synthesis-only conditions "
            "(no lab data; holdout R² = 0.24 vs. 0.53 with lab data), prioritizing "
            "more reliable formulations — for preliminary screening only, not a substitute for laboratory testing."
        )
        pdf.section_heading(f"1. Comparison of Top {len(top5)} Recommended Synthesis Conditions")
    else:
        pdf.note_banner(
            f"{spread_note}โหมดแนะนำประเมินจากสภาวะการผลิตล้วน (ไม่มีผลแล็บ · R² = 0.24; "
            "เทียบกับแบบมีผลแล็บ R² = 0.53) เรียงสูตรที่น่าเชื่อถือขึ้นก่อน — "
            "ใช้คัดกรองก่อนทดลอง ไม่ใช่แทนการวัดจริง"
        )
        pdf.section_heading(f"1. ตารางเปรียบเทียบ {len(top5)} สภาวะการผลิตที่แนะนำ")

    if not top5:
        pdf.set_font(_FONT_FAMILY, "", 9.5)
        pdf.set_text_color(*_C_MUTED)
        pdf.cell(
            0,
            6,
            (
                "No synthesis conditions matched the specified constraints."
                if is_en
                else "ไม่พบสภาวะที่ตรงตามเงื่อนไขที่กำหนด"
            ),
        )
        return bytes(pdf.output())

    header_style = FontFace(emphasis="BOLD", color=_C_TEXT, fill_color=_C_SURFACE)
    highlight_style = FontFace(fill_color=_C_HIGHLIGHT)
    pdf.set_font(_FONT_FAMILY, "", 8.4)
    pdf.set_draw_color(*_C_BORDER)

    col_widths = (10, 20, 15, 14, 16, 16, 20, 36, 35) if is_en else (11, 18, 16, 16, 15, 16, 22, 34, 34)
    with pdf.table(
        col_widths=col_widths,
        headings_style=header_style,
        line_height=4.8,
        padding=1.6,
        text_align=(
            Align.C,
            Align.L,
            Align.R,
            Align.R,
            Align.R,
            Align.C,
            Align.R,
            Align.R,
            Align.L,
        ),
        borders_layout="ALL",
    ) as table:
        hdr = table.row()
        if is_en:
            hdr.cell("Rank")
            hdr.cell("Activator")
            hdr.cell("Ratio")
            hdr.cell("Temp")
            hdr.cell("Time")
            hdr.cell("N-doping")
            hdr.cell("Predicted")
            hdr.cell("80% Prediction Interval")
            hdr.cell("Reliability")
        else:
            hdr.cell("อันดับ")
            hdr.cell("สารกระตุ้น")
            hdr.cell("อัตราส่วน")
            hdr.cell("อุณหภูมิ")
            hdr.cell("เวลา")
            hdr.cell("N-doping")
            hdr.cell("ค่าทำนาย")
            hdr.cell("ช่วงทำนาย 80%")
            hdr.cell("ระดับความน่าเชื่อถือ")

        time_unit = "hours" if is_en else "ชม."
        for r in top5:
            rank = _safe_int(r.get("rank"), default=None)
            rank_disp = str(rank) if rank is not None else "–"
            act_str = _localize_activator(str(r.get("activator", "")), norm_lang)
            ratio_disp = _localize_ratio_str(
                str(r.get("ratio_str", "")),
                act_str,
                r.get("ratio", 0.0),
                norm_lang,
            )
            n_txt = _localize_n_table_text(r, norm_lang)
            ci_low = _safe_float(r.get("ci80_low"), default=None)
            ci_high = _safe_float(r.get("ci80_high"), default=None)
            if ci_low is not None and ci_high is not None:
                half_w = (ci_high - ci_low) / 2.0
                ci_disp = f"{ci_low:.2f}–{ci_high:.2f} (±{half_w:.2f})"
            else:
                ci_disp = "–"
            act_time = _safe_float(r.get("act_time"), default=None)
            act_time_disp = f"{act_time:.1f} {time_unit}" if act_time is not None else "–"
            uptake = _safe_float(r.get("uptake_mmol_g"), default=None)
            uptake_disp = f"{uptake:.2f} mmol/g" if uptake is not None else "–"
            conf_str = _localize_confidence(str(r.get("confidence", "")), norm_lang)
            row_style = highlight_style if rank == 1 else None
            row = table.row(style=row_style)
            row.cell(rank_disp)
            row.cell(act_str)
            row.cell(ratio_disp)
            row.cell(_fmt_temp(r.get("act_temp")))
            row.cell(act_time_disp)
            row.cell(n_txt)
            row.cell(uptake_disp)
            row.cell(ci_disp)
            row.cell(conf_str)

    pdf.section_heading(
        "2. Mechanistic Rationale (General literature context, not a model output)"
        if is_en
        else "2. เหตุผลเชิงกลไก (ข้อมูลทั่วไปจากงานวิจัย ไม่ใช่ผลจากโมเดล)"
    )
    for r in top5:
        rank = _safe_int(r.get("rank"), default=None)
        rank_disp = str(rank) if rank is not None else "–"
        act = _localize_activator(str(r.get("activator", "")), norm_lang)
        ratio_str = _localize_ratio_str(
            str(r.get("ratio_str", "")),
            act,
            r.get("ratio", 0.0),
            norm_lang,
        )
        act_temp_disp = _fmt_temp(r.get("act_temp"))
        act_time = _safe_float(r.get("act_time"), default=None)
        act_time_disp = f"{act_time:.1f} {time_unit}" if act_time is not None else "–"
        if is_en:
            n_txt = (
                "N-doping optional"
                if r.get("n_either")
                else ("N-doped" if r.get("n_doped") else "Un-doped")
            )
        else:
            n_txt = (
                "เติมหรือไม่เติมไนโตรเจนก็ได้"
                if r.get("n_either")
                else ("เติมไนโตรเจน" if r.get("n_doped") else "ไม่เติมไนโตรเจน")
            )
        uptake = _safe_float(r.get("uptake_mmol_g"), default=None)
        uptake_disp = f"{uptake:.2f} mmol/g" if uptake is not None else "–"
        ci_low = _safe_float(r.get("ci80_low"), default=None)
        ci_high = _safe_float(r.get("ci80_high"), default=None)
        ci_range_disp = (
            f"{ci_low:.2f}–{ci_high:.2f}"
            if (ci_low is not None and ci_high is not None)
            else "–"
        )
        reason = _localize_recommend_reason(str(r.get("reason", "")), r, max_temp, norm_lang)

        pdf.set_fill_color(*(_C_HIGHLIGHT if rank == 1 else _C_WHITE))
        pdf.set_draw_color(*_C_BORDER)
        pdf.set_font(_FONT_FAMILY, "B", 9.0)
        pdf.set_text_color(*_C_PRIMARY)
        if is_en:
            title_line = (
                f"Rank {rank_disp}: {act} ({ratio_str}) | {act_temp_disp} · {act_time_disp} · {n_txt} "
                f"— Predicted {uptake_disp} (80% Prediction Interval: {ci_range_disp})"
            )
        else:
            title_line = (
                f"อันดับ {rank_disp}: {act} ({ratio_str}) | {act_temp_disp} · {act_time_disp} · {n_txt} "
                f"— ค่าทำนาย {uptake_disp} (ช่วงทำนาย 80%: {ci_range_disp})"
            )

        # Keep each rationale card intact on a single page if near page bottom
        usable_card_w = pdf.w - pdf.l_margin - pdf.r_margin - 5.2
        pdf.set_font(_FONT_FAMILY, "B", 9.0)
        t_lines = len(pdf.multi_cell(usable_card_w, 4.6, title_line, dry_run=True, output="LINES"))
        pdf.set_font(_FONT_FAMILY, "", 8.8)
        r_lines = len(pdf.multi_cell(usable_card_w, 4.5, reason, dry_run=True, output="LINES"))
        est_card_h = t_lines * 4.6 + r_lines * 4.5 + 4.4
        if pdf.get_y() + est_card_h > pdf.page_break_trigger:
            pdf.add_page()

        pdf.set_font(_FONT_FAMILY, "B", 9.0)
        pdf.set_text_color(*_C_PRIMARY)
        pdf.multi_cell(
            0,
            4.6,
            title_line,
            border="LTR",
            fill=True,
            padding=(1.6, 2.6, 0.6, 2.6),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font(_FONT_FAMILY, "", 8.8)
        pdf.set_text_color(*_C_TEXT)
        pdf.multi_cell(
            0,
            4.5,
            reason,
            border="LBR",
            fill=True,
            padding=(0.6, 2.6, 1.6, 2.6),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(1.4)

    return bytes(pdf.output())
