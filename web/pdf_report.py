"""Pure-Python Thai PDF report generator using fpdf2 + uharfbuzz."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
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


def _is_gas_activator(activator: str) -> bool:
    return activator in ("CO2", "Steam") or str(activator).startswith("CO2")


class _CarbonPDF(FPDF):
    """A4 PDF document configured with bundled Thai Sarabun font and HarfBuzz shaping."""

    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        if not _FONT_REGULAR.exists() or not _FONT_BOLD.exists():
            raise FileNotFoundError(
                f"Bundled Thai font files not found in {_FONT_DIR}"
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
        self.cell(
            0,
            5,
            f"หน้า {self.page_no()} / {{nb}}",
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


def build_predict_pdf(inputs: dict[str, Any], res: dict[str, Any]) -> bytes:
    """Build a Thai PDF summary report for a single CO2 adsorption prediction."""
    pdf = _CarbonPDF()
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    model_level = res.get("model_level", 1)
    model_name = res.get("model_name", "RF")

    _draw_header(
        pdf,
        "ใบสรุปผลการคัดกรองความสามารถในการดูดซับ CO2 ของถ่านกัมมันต์",
        (
            f"ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตร | "
            f"โมเดล Level {model_level} ({model_name}) | "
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

    meas_temp = inputs.get("meas_temp", 25)
    uptake_mmol = float(res.get("uptake_mmol_g", 0.0))
    uptake_mg = float(res.get("uptake_mg_g", 0.0))
    ci_low = float(res.get("ci80_low", 0.0))
    ci_high = float(res.get("ci80_high", 0.0))
    base_val = float(res.get("base_value", 0.0))

    # Left box: Predicted uptake
    pdf.set_fill_color(*_C_WHITE)
    pdf.set_draw_color(*_C_BORDER)
    pdf.rect(left_x, top_y, box_w, box_h, style="DF")
    pdf.set_xy(left_x + 3.5, top_y + 2.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(box_w - 7, 4.5, f"ค่าทำนายการดูดซับ CO2 (1 bar, {meas_temp} °C)")
    pdf.set_xy(left_x + 3.5, top_y + 8.0)
    pdf.set_font(_FONT_FAMILY, "B", 16)
    pdf.set_text_color(*_C_PRIMARY)
    pdf.cell(box_w - 7, 7.5, f"{uptake_mmol:.2f} mmol/g")
    pdf.set_xy(left_x + 3.5, top_y + 16.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_TEXT)
    pdf.cell(box_w - 7, 4.5, f"เทียบเท่า {uptake_mg:.1f} mg CO2 / g ถ่านกัมมันต์")

    # Right box: 80% Prediction Interval
    pdf.set_fill_color(*_C_WHITE)
    pdf.set_draw_color(*_C_BORDER)
    pdf.rect(right_x, top_y, box_w, box_h, style="DF")
    pdf.set_xy(right_x + 3.5, top_y + 2.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(box_w - 7, 4.5, "ช่วงทำนาย 80% (Prediction Interval)")
    pdf.set_xy(right_x + 3.5, top_y + 8.0)
    pdf.set_font(_FONT_FAMILY, "B", 16)
    pdf.set_text_color(*_C_TEXT)
    pdf.cell(box_w - 7, 7.5, f"{ci_low:.2f} – {ci_high:.2f} mmol/g")
    pdf.set_xy(right_x + 3.5, top_y + 16.5)
    pdf.set_font(_FONT_FAMILY, "", 8.8)
    pdf.set_text_color(*_C_MUTED)
    pdf.cell(box_w - 7, 4.5, f"ค่าฐานอ้างอิงชุดข้อมูล (Base value): {base_val:.2f} mmol/g")

    pdf.set_xy(left_x, top_y + box_h + 3.5)

    # Confidence status & OOD box
    tier = str(res.get("status_tier", "high"))
    pal = _STATUS_COLORS.get(tier, _STATUS_COLORS["high"])
    status_label = str(res.get("status_label", ""))
    ood_reasons = [str(r) for r in res.get("ood_reasons", []) if r]

    status_lines = [status_label] if status_label else []
    if ood_reasons:
        for reason in ood_reasons:
            status_lines.append(f"• {reason}")
    else:
        status_lines.append("• อยู่ในขอบเขตข้อมูลฝึก (In-distribution)")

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
        "หมายเหตุเกณฑ์อ้างอิง (P4 Strict Biomass-Holdout): "
        "Level 2 (มีผลแล็บ BET/รูพรุน) R² = 0.53 | Level 1 (ไม่มีผลแล็บ) R² = 0.24 "
        "— ใช้คัดกรองเบื้องต้นก่อนทดลอง ไม่ใช่แทนการวัดจริง"
    )

    # Section 1: Synthesis inputs table
    pdf.section_heading("1. สภาวะสังเคราะห์และการวัดผล")
    activator = str(inputs.get("activator", ""))
    ratio_str = (
        "ไม่ใช้สารเคมี (0.0)"
        if _is_gas_activator(activator)
        else f"{float(inputs.get('ratio', 0.0)):.1f} : 1"
    )
    n_txt = "เติมไนโตรเจน (เช่น ยูเรีย)" if inputs.get("n_doped") else "ไม่เติมไนโตรเจน"

    input_rows = [
        ("ชีวมวลตั้งต้น", str(inputs.get("crop_name", ""))),
        ("สารกระตุ้น", activator),
        ("การเติมไนโตรเจน", n_txt),
        ("อัตราส่วนสารกระตุ้นต่อชีวมวล", ratio_str),
        ("อุณหภูมิคาร์บอไนซ์", f"{inputs.get('carb_temp', '')} °C"),
        ("อุณหภูมิกระตุ้น", f"{inputs.get('act_temp', '')} °C"),
        ("เวลากระตุ้น", f"{float(inputs.get('act_time', 0.0)):.1f} ชั่วโมง"),
        ("อุณหภูมิวัดการดูดซับ", f"{meas_temp} °C"),
    ]

    header_style = FontFace(emphasis="BOLD", color=_C_TEXT, fill_color=_C_SURFACE)
    pdf.set_font(_FONT_FAMILY, "", 9.2)
    pdf.set_draw_color(*_C_BORDER)
    with pdf.table(
        col_widths=(68, 114),
        headings_style=header_style,
        line_height=5.2,
        padding=2.0,
        text_align=(Align.L, Align.L),
        borders_layout="ALL",
    ) as table:
        hdr = table.row()
        hdr.cell("ตัวแปร")
        hdr.cell("ค่าที่กำหนด")
        for k, v in input_rows:
            row = table.row()
            row.cell(k)
            row.cell(v)

    # Section 2: SHAP table
    pdf.section_heading("2. เหตุผลประกอบการทำนายรายตัวแปร (SHAP)")
    shap_items = [
        item
        for item in res.get("shap_items", [])
        if abs(round(float(item.get("impact", 0.0)), 2)) > 0
    ]
    if shap_items:
        pdf.set_font(_FONT_FAMILY, "", 9.0)
        with pdf.table(
            col_widths=(52, 28, 102),
            headings_style=header_style,
            line_height=5.0,
            padding=2.0,
            text_align=(Align.L, Align.R, Align.L),
            borders_layout="ALL",
        ) as table:
            hdr = table.row()
            hdr.cell("ตัวแปรและสภาวะ")
            hdr.cell("ผลกระทบ (mmol/g)")
            hdr.cell("คำอธิบายเชิงกลไก")
            for item in shap_items:
                impact = float(item.get("impact", 0.0))
                row = table.row()
                row.cell(str(item.get("label", "")))
                row.cell(f"{impact:+.2f}")
                row.cell(str(item.get("reason", "")))
    else:
        pdf.set_font(_FONT_FAMILY, "", 9.2)
        pdf.set_text_color(*_C_MUTED)
        pdf.cell(0, 6, "ไม่มีตัวแปรที่มีผลกระทบสุทธิมากกว่า ±0.00 mmol/g")

    return bytes(pdf.output())


def build_recommend_pdf(
    crop_name: str,
    max_temp: int,
    meas_temp: int,
    top5: list[dict[str, Any]],
) -> bytes:
    """Build a Thai PDF report for the top-5 recommended synthesis conditions."""
    pdf = _CarbonPDF()
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    _draw_header(
        pdf,
        f"{len(top5)} สภาวะการผลิตที่เหมาะสมที่สุดสำหรับ {crop_name} (ไม่เกิน {max_temp} °C, วัดที่ {meas_temp} °C)",
        f"ระบบคัดกรองถ่านกัมมันต์จากชีวมวลเกษตร | วันที่บันทึก: {timestamp_str} น.",
    )

    spread_note = ""
    if len(top5) >= 2:
        spread = float(top5[0]["uptake_mmol_g"]) - float(top5[-1]["uptake_mmol_g"])
        half_width = max(
            (float(r["ci80_high"]) - float(r["ci80_low"])) / 2.0 for r in top5
        )
        if spread < half_width:
            spread_note = (
                f"หมายเหตุ: อันดับ 1 ({float(top5[0]['uptake_mmol_g']):.2f}) "
                f"กับอันดับ {len(top5)} ({float(top5[-1]['uptake_mmol_g']):.2f}) "
                f"ต่างกัน {spread:.2f} mmol/g ซึ่งน้อยกว่าความกว้างครึ่งช่วงทำนาย "
                f"(±{half_width:.2f} mmol/g) · "
            )

    pdf.note_banner(
        f"{spread_note}โหมดแนะนำใช้ Level 1 (ไม่มีผลแล็บ · P4 R² = 0.24; เทียบกับ Level 2 R² = 0.53) "
        "เรียงสูตรที่น่าเชื่อถือขึ้นก่อน — ใช้คัดกรองก่อนทดลอง ไม่ใช่แทนการวัดจริง"
    )

    pdf.section_heading(f"1. ตารางเปรียบเทียบ {len(top5)} สภาวะการผลิตที่แนะนำ")

    if not top5:
        pdf.set_font(_FONT_FAMILY, "", 9.5)
        pdf.set_text_color(*_C_MUTED)
        pdf.cell(0, 6, "ไม่พบสภาวะที่ตรงตามเงื่อนไขที่กำหนด")
        return bytes(pdf.output())

    header_style = FontFace(emphasis="BOLD", color=_C_TEXT, fill_color=_C_SURFACE)
    highlight_style = FontFace(fill_color=_C_HIGHLIGHT)
    pdf.set_font(_FONT_FAMILY, "", 8.4)
    pdf.set_draw_color(*_C_BORDER)

    col_widths = (11, 18, 16, 16, 15, 16, 22, 34, 34)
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
        hdr.cell("อันดับ")
        hdr.cell("สารกระตุ้น")
        hdr.cell("อัตราส่วน")
        hdr.cell("อุณหภูมิ")
        hdr.cell("เวลา")
        hdr.cell("N-doping")
        hdr.cell("ค่าทำนาย")
        hdr.cell("ช่วงทำนาย 80%")
        hdr.cell("ระดับความน่าเชื่อถือ")

        for r in top5:
            rank = int(r.get("rank", 0))
            n_txt = r.get("n_doped_text") or ("เติม" if r.get("n_doped") else "ไม่เติม")
            ci_low = float(r.get("ci80_low", 0.0))
            ci_high = float(r.get("ci80_high", 0.0))
            half_w = (ci_high - ci_low) / 2.0
            row_style = highlight_style if rank == 1 else None
            row = table.row(style=row_style)
            row.cell(str(rank))
            row.cell(str(r.get("activator", "")))
            row.cell(str(r.get("ratio_str", "")))
            row.cell(f"{r.get('act_temp', '')} °C")
            row.cell(f"{float(r.get('act_time', 0.0)):.1f} ชม.")
            row.cell(n_txt)
            row.cell(f"{float(r.get('uptake_mmol_g', 0.0)):.2f} mmol/g")
            row.cell(f"{ci_low:.2f}–{ci_high:.2f} (±{half_w:.2f})")
            row.cell(str(r.get("confidence", "")))

    pdf.section_heading("2. เหตุผลเชิงกลไก (ข้อมูลทั่วไปจากงานวิจัย ไม่ใช่ผลจากโมเดล)")
    for r in top5:
        rank = int(r.get("rank", 0))
        act = str(r.get("activator", ""))
        ratio_str = str(r.get("ratio_str", ""))
        act_temp = r.get("act_temp", "")
        act_time = float(r.get("act_time", 0.0))
        n_txt = (
            "เติมหรือไม่เติมไนโตรเจนก็ได้"
            if r.get("n_either")
            else ("เติมไนโตรเจน" if r.get("n_doped") else "ไม่เติมไนโตรเจน")
        )
        uptake = float(r.get("uptake_mmol_g", 0.0))
        ci_low = float(r.get("ci80_low", 0.0))
        ci_high = float(r.get("ci80_high", 0.0))
        reason = str(r.get("reason", ""))

        pdf.set_fill_color(*(_C_HIGHLIGHT if rank == 1 else _C_WHITE))
        pdf.set_draw_color(*_C_BORDER)
        pdf.set_font(_FONT_FAMILY, "B", 9.2)
        pdf.set_text_color(*_C_PRIMARY)
        title_line = (
            f"อันดับ {rank}: {act} ({ratio_str}) | {act_temp} °C · {act_time:.1f} ชม. · {n_txt} "
            f"— ค่าทำนาย {uptake:.2f} mmol/g (ช่วงทำนาย 80%: {ci_low:.2f}–{ci_high:.2f})"
        )
        pdf.multi_cell(
            0,
            5.0,
            title_line,
            border="LTR",
            fill=True,
            padding=(2.2, 2.8, 0.8, 2.8),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font(_FONT_FAMILY, "", 9.0)
        pdf.set_text_color(*_C_TEXT)
        pdf.multi_cell(
            0,
            4.8,
            reason,
            border="LBR",
            fill=True,
            padding=(0.8, 2.8, 2.2, 2.8),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(2.0)

    return bytes(pdf.output())
