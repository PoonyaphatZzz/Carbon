"""Real-ML data and prediction helpers for ``web/app.py``.

Delegates Level 1 (Random Forest) and Level 2 (LightGBM) predictions,
conformal intervals, OOD checks, feature attributions, benchmarks, and
training ranges to ``ml_engine.py`` backed by ``models/trained/``.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import ml_engine  # noqa: E402

_CO2_MMOL_TO_MG_PER_G = 44.01

# One option per biomass_group the v2 model actually distinguishes (crop names inside a group
# give identical predictions). "name" is the stored option key; examples sit in parentheses.
# "aliases" keep older single-crop names (presets, saved sessions, reports) resolving to their group.
FARMER_CROPS: list[dict] = [
    {
        "id": "hard_shell_seed",
        "name": "เปลือกแข็ง/เมล็ด (เช่น กะลามะพร้าว)",
        "name_en": "Hard Shell / Seed (e.g., coconut shell)",
        "group_label": "เปลือกแข็ง/เมล็ด",
        "group_label_en": "Hard Shell / Seed",
        "model_group": "เปลือกแข็ง/เมล็ด",
        "note": "เปลือกแข็งและเมล็ด เช่น กะลามะพร้าว เนื้อแข็งคาร์บอนคงตัวสูง ให้รูพรุนละเอียดดี",
        "note_en": "Dense shells and seeds such as coconut shell, with high fixed carbon, yielding well-developed fine micropores upon activation.",
        "photo_file": "coconut.jpg",
        "aliases": ["กะลามะพร้าว", "Coconut Shell"],
    },
    {
        "id": "fruit_peel",
        "name": "เปลือกผลไม้ (เช่น ส้มโอ ทุเรียน กล้วย)",
        "name_en": "Fruit Peel (e.g., pomelo, durian, banana)",
        "group_label": "เปลือกผลไม้",
        "group_label_en": "Fruit Peel",
        "model_group": "เปลือกผลไม้",
        "note": "เปลือกผลไม้เหลือทิ้งจากตลาดและโรงงานแปรรูปผลไม้ มีหมู่ฟังก์ชันออกซิเจนตามธรรมชาติ",
        "note_en": "Agro-industrial fruit peel waste naturally rich in oxygen-containing surface functional groups and porous cellulose.",
        "photo_file": "pomelo.jpg",
        "aliases": [
            "เปลือกผลไม้ (ส้มโอ ทุเรียน กล้วย)",
            "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)",
            "Fruit Peel (Pomelo, Durian, Banana)",
        ],
    },
    {
        "id": "straw_husk_bagasse",
        "name": "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)",
        "name_en": "Straw–Husk–Bagasse (e.g., bagasse, rice husk, rice straw, corncob)",
        "group_label": "ฟาง-แกลบ-ชานอ้อย",
        "group_label_en": "Straw–Husk–Bagasse",
        "model_group": "ฟาง-แกลบ-ชานอ้อย",
        "note": "เศษเหลือจากโรงงานน้ำตาล โรงสี แปลงนา และไร่ข้าวโพด มีเส้นใยเซลลูโลสสูง แกลบและฟางมีซิลิกาสูงจึงควรเลือกสารกระตุ้นให้เหมาะ",
        "note_en": "Sugar-mill, rice-mill and field residues rich in cellulose; husk and straw carry high biogenic silica, so activating agent choice matters.",
        "photo_file": "rice_straw.jpg",
        "aliases": [
            "ชานอ้อย", "แกลบและฟางข้าว", "ซังข้าวโพด",
            "Sugarcane Bagasse", "Rice Husk & Straw", "Corncob",
        ],
    },
    {
        "id": "other_biomass",
        "name": "อื่น ๆ (เช่น ไม้ไผ่ เศษไม้)",
        "name_en": "Other Biomass (e.g., bamboo, wood waste)",
        "group_label": "อื่น ๆ",
        "group_label_en": "Other Biomass",
        "model_group": "อื่น ๆ",
        "note": "ชีวมวลที่ไม่อยู่ในสามกลุ่มแรก เช่น เศษไผ่และขี้เลื่อยโรงไม้ ให้โครงสร้างรูพรุนสม่ำเสมอและคงรูปหลังเผาได้ดี",
        "note_en": "Biomass outside the first three groups, such as bamboo offcuts and sawmill sawdust, offering uniform pore structure and good structural retention.",
        "photo_file": "bamboo.jpg",
        "aliases": ["ไม้ไผ่และเศษไม้", "Bamboo & Wood Waste"],
    },
]

_CROP_TO_MODEL_GROUP: dict[str, str] = {
    c["name"]: c["model_group"] for c in FARMER_CROPS
}

_CROP_BY_KEY: dict[str, dict] = {}
for _crop in FARMER_CROPS:
    _CROP_BY_KEY[_crop["name"]] = _crop
    _CROP_BY_KEY[_crop["name_en"]] = _crop
    for _alias in _crop.get("aliases", []):
        _CROP_BY_KEY[_alias] = _crop
        _CROP_TO_MODEL_GROUP[_alias] = _crop["model_group"]

_GROUP_TH_TO_EN: dict[str, str] = {
    "เปลือกแข็ง/เมล็ด": "Hard Shell / Seed",
    "เปลือกผลไม้": "Fruit Peel",
    "ฟาง-แกลบ-ชานอ้อย": "Straw–Husk–Bagasse",
    "อื่น ๆ": "Other Biomass",
    "สาหร่าย": "Algae",
}

# Training rows per biomass_group in the v2 model (models/v2/results/data_used.csv, 512 rows)
TRAIN_ROWS_BY_GROUP: dict[str, int] = {
    "เปลือกแข็ง/เมล็ด": 127,
    "เปลือกผลไม้": 41,
    "ฟาง-แกลบ-ชานอ้อย": 20,
    "อื่น ๆ": 322,
    "สาหร่าย": 2,
}


def _normalize_lang(lang: str | None) -> str:
    return "en" if str(lang or "th").strip().lower().startswith("en") else "th"


def _find_crop(crop_name: str) -> dict | None:
    text = (crop_name or "").strip()
    if not text:
        return None
    exact = _CROP_BY_KEY.get(text)
    if exact is not None:
        return exact
    low = text.lower()
    for crop in FARMER_CROPS:
        if text.startswith(crop["name"]) or low.startswith(crop["name_en"].lower()):
            return crop
    for crop in FARMER_CROPS:
        if crop["name"] in text or crop["name_en"].lower() in low:
            return crop
    for crop in FARMER_CROPS:
        if any(alias in text or alias.lower() in low for alias in crop.get("aliases", [])):
            return crop
    return None


def crop_display_label(crop_name: str, lang: str = "th") -> str:
    """Dropdown label: group name with examples, e.g. 'อื่น ๆ (เช่น ไม้ไผ่ เศษไม้)'."""
    return crop_name_label(crop_name, lang=lang)


def crop_group_label(crop_name: str, lang: str = "th") -> str:
    """Return localized material group label for a crop name or group key."""
    crop = _find_crop(crop_name)
    if _normalize_lang(lang) == "en":
        if crop:
            return str(crop["group_label_en"])
        return _GROUP_TH_TO_EN.get(crop_name, crop_name)
    if crop:
        return str(crop["group_label"])
    return crop_name


def crop_note(crop_name: str, lang: str = "th") -> str:
    """Return localized biomass note for a crop."""
    crop = _CROP_BY_KEY.get(crop_name)
    if not crop:
        return ""
    return str(crop["note_en"] if _normalize_lang(lang) == "en" else crop["note"])


def crop_name_label(crop_name: str, lang: str = "th") -> str:
    """Return localized crop display name without group prefix."""
    crop = _find_crop(crop_name)
    if not crop:
        return crop_name
    return str(crop["name_en"] if _normalize_lang(lang) == "en" else crop["name"])


def crop_train_rows(crop_name: str) -> int | None:
    crop = _find_crop(crop_name)
    group = crop["model_group"] if crop else _CROP_TO_MODEL_GROUP.get(crop_name, "")
    return TRAIN_ROWS_BY_GROUP.get(group)

_ACTIVATOR_TO_ENGINE: dict[str, str] = {
    "KOH": "KOH",
    "K2CO3": "K2CO3",
    "H3PO4": "H3PO4",
    "ZnCl2": "ZnCl2",
    "NaOH": "NaOH",
    "CO2 (ไอน้ำ/ก๊าซ)": "CO2",
    "CO2 (กายภาพ)": "CO2",
    "CO2": "CO2",
    "Steam": "Steam",
    "Other": "Other",
}

_GAS_ACTIVATORS: tuple[str, ...] = ("CO2", "Steam")


def _is_gas_activator(activator: str) -> bool:
    return activator in _GAS_ACTIVATORS or activator.startswith("CO2")


_ACT_REASONS: dict[str, str] = {
    "KOH": "ช่วยกัดกร่อนผนังคาร์บอนให้เกิดรูพรุนขนาดเล็กกว่า 0.7 nm ได้ดีเยี่ยม",
    "NaOH": "ด่างแก่ที่ช่วยกัดกร่อนสร้างรูพรุนขนาดเล็กได้ดีและมีต้นทุนต่ำกว่า KOH",
    "K2CO3": "เปิดรูพรุนไมโครพอร์ได้ดีโดยกัดกร่อนเตาน้อยกว่าด่างแก่",
    "ZnCl2": "ช่วยดึงน้ำและสร้างรูพรุนได้ดีในช่วงอุณหภูมิต่ำถึงปานกลาง",
    "H3PO4": "เกิดพันธะฟอสเฟตช่วยคงผลผลิตถ่านที่อุณหภูมิปานกลางและล้างออกง่าย",
    "CO2": "กระตุ้นทางกายภาพด้วยแก๊ส CO2 โดยไม่ใช้สารเคมีกัดกร่อนและไม่เกิดน้ำเสียด่าง",
    "Steam": "กระตุ้นทางกายภาพด้วยไอน้ำ ช่วยเปิดรูพรุนโดยไม่ใช้สารเคมีกัดกร่อนและไม่เกิดน้ำเสียด่าง",
}

_ACT_REASONS_EN: dict[str, str] = {
    "KOH": "Effectively etches carbon walls via redox and intercalation reactions to generate narrow ultramicropores (< 0.7 nm) ideal for CO2 capture",
    "NaOH": "Strong alkali agent that creates fine microporosity through chemical etching at lower reagent cost than KOH",
    "K2CO3": "Promotes micropore development via milder chemical activation with less furnace corrosion than strong alkalis",
    "ZnCl2": "Acts as a dehydrating template during pyrolysis to build porosity at low-to-moderate activation temperatures",
    "H3PO4": "Forms phosphate cross-links that preserve carbon yield at moderate temperatures and wash out easily",
    "CO2": "Physical gas-phase activation with CO2 that develops microporosity without corrosive reagents or alkaline wastewater",
    "Steam": "Physical steam gasification that opens micropores cleanly without corrosive chemical agents or alkaline effluent",
}

EQUIPMENT_TIERS: dict[str, dict] = {
    "เตาเผาพื้นบ้าน (ไม่เกิน 600 °C)": {
        "max_temp": 600,
        "activators": ["CO2", "Steam", "H3PO4"],
    },
    "เตาคุมอุณหภูมิกลาง (ไม่เกิน 700 °C)": {
        "max_temp": 700,
        "activators": ["K2CO3", "H3PO4", "ZnCl2", "NaOH"],
    },
    "เตาเผาอุณหภูมิสูง (ไม่เกิน 850 °C)": {
        "max_temp": 850,
        "activators": ["KOH", "NaOH", "K2CO3", "H3PO4", "ZnCl2", "CO2", "Steam"],
    },
}

ACTIVATOR_LIST: list[str] = [
    "KOH",
    "NaOH",
    "K2CO3",
    "H3PO4",
    "ZnCl2",
    "CO2",
    "Steam",
]

RESEARCHER_PRESETS: dict[str, dict] = {
    "กำหนดเอง": {},
    "กะลามะพร้าว + KOH (มาตรฐาน)": {
        "crop_name": "เปลือกแข็ง/เมล็ด (เช่น กะลามะพร้าว)",
        "activator": "KOH",
        "ratio": 2.5,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
    "แกลบ + KOH เติมไนโตรเจน": {
        "crop_name": "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)",
        "activator": "KOH",
        "ratio": 2.5,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": True,
        "meas_temp": 25,
    },
    "ซังข้าวโพด + H3PO4 (อุณหภูมิปานกลาง)": {
        "crop_name": "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)",
        "activator": "H3PO4",
        "ratio": 2.0,
        "carb_temp": 450,
        "act_temp": 550,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
    "ไม้ไผ่ + K2CO3 (ลดการกัดกร่อน)": {
        "crop_name": "อื่น ๆ (เช่น ไม้ไผ่ เศษไม้)",
        "activator": "K2CO3",
        "ratio": 2.0,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": True,
        "meas_temp": 25,
    },
    "ชานอ้อย + KOH (กระตุ้นรูพรุนผสม)": {
        "crop_name": "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)",
        "activator": "KOH",
        "ratio": 2.5,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
}

_PRESET_LABELS_EN: dict[str, str] = {
    "กำหนดเอง": "Custom",
    "กะลามะพร้าว + KOH (มาตรฐาน)": "Coconut Shell + KOH (Standard)",
    "แกลบ + KOH เติมไนโตรเจน": "Rice Husk + KOH (N-doped)",
    "ซังข้าวโพด + H3PO4 (อุณหภูมิปานกลาง)": "Corncob + H3PO4 (Moderate Temp)",
    "ไม้ไผ่ + K2CO3 (ลดการกัดกร่อน)": "Bamboo + K2CO3 (Low-Corrosion)",
    "ชานอ้อย + KOH (กระตุ้นรูพรุนผสม)": "Sugarcane Bagasse + KOH (Hierarchical Pores)",
}


def preset_display_label(preset_name: str, lang: str = "th") -> str:
    """Return localized display label for a researcher preset key."""
    if _normalize_lang(lang) == "en":
        return _PRESET_LABELS_EN.get(preset_name, preset_name)
    return preset_name


def _fmt_metric(val: Any) -> str:
    if val is None:
        return "—"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if math.isnan(fval) or math.isinf(fval):
        return "—"
    return f"{fval:.4f}"


def get_benchmark_rows(level: int = 1) -> list[dict[str, str]]:
    """Return real P0/P1/P2/P3 benchmark rows from ``table9_benchmark_P0_P1_P2.csv``."""
    df = ml_engine.get_benchmark_df(level=level)
    rows: list[dict[str, str]] = []
    for rec in df.to_dict("records"):
        rows.append(
            {
                "model": str(rec.get("Model", "")),
                "p0_random": _fmt_metric(rec.get("P0_Random")),
                "p1_group_doi": _fmt_metric(rec.get("P1_Group_DOI")),
                "p2_leave_biomass": _fmt_metric(rec.get("P2_Leave_Biomass")),
                "p3_temporal": _fmt_metric(rec.get("P3_Temporal")),
                "leakage_gap": _fmt_metric(rec.get("Leakage_Gap")),
            }
        )
    return rows


def get_p3_summary() -> list[dict[str, Any]]:
    """Return real P3 holdout evaluation metrics for Level 1 & Level 2."""
    return ml_engine.get_p3_evaluation()


def get_shap_global(level: int = 1, top_n: int = 8) -> list[dict[str, Any]]:
    """Return real global mean |SHAP| feature importances."""
    return ml_engine.get_shap_importance(level=level, top_n=top_n)


def get_training_scope_rows(level: int = 1) -> list[dict[str, str]]:
    """Return real training range bounds from the deployed model artifact."""
    return ml_engine.get_training_ranges(level=level)


def get_model_summary() -> dict[str, Any]:
    """Return deployed Level 1 & Level 2 artifact metadata."""
    return ml_engine.get_model_info()


BENCHMARK_ROWS: list[dict[str, str]] = get_benchmark_rows(level=1)
TRAINING_SCOPE_ROWS: list[dict[str, str]] = get_training_scope_rows(level=1)


def _resolve_crop(crop_name: str) -> str:
    crop = _find_crop(crop_name)
    return crop["name"] if crop else FARMER_CROPS[0]["name"]


def _ratio_display(activator: str, ratio: float, lang: str = "th") -> str:
    if _is_gas_activator(activator):
        if _normalize_lang(lang) == "en":
            return "Gas (0.0)"
        return "ไม่ใช้สารเคมี (ไอน้ำ)" if activator == "Steam" else "ไม่ใช้สารเคมี (แก๊ส CO2)"
    return f"{ratio:.1f} : 1"


def _float_or_default(val: Any, default: float) -> float:
    if val is None:
        return float(default)
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float(default)
    if math.isnan(out) or math.isinf(out):
        return float(default)
    return out


def _int_or_default(val: Any, default: int) -> int:
    if val is None:
        return int(default)
    try:
        out = float(val)
    except (TypeError, ValueError):
        return int(default)
    if math.isnan(out) or math.isinf(out):
        return int(default)
    return int(out)


def _to_engine_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Map ``web/app.py`` UI inputs into ``ml_engine.predict_uptake`` schema."""
    raw_crop = str(inputs.get("crop_name") or inputs.get("biomass") or FARMER_CROPS[0]["name"])
    crop = _resolve_crop(raw_crop)
    model_group = _CROP_TO_MODEL_GROUP.get(crop, raw_crop)

    raw_act = str(inputs.get("activator", "KOH"))
    engine_act = _ACTIVATOR_TO_ENGINE.get(raw_act, raw_act)
    ratio = 0.0 if _is_gas_activator(engine_act) else _float_or_default(inputs.get("ratio"), 2.5)

    payload: dict[str, Any] = {
        "biomass_group": model_group,
        "biomass": raw_crop,
        "activator": engine_act,
        "ratio": ratio,
        "carb_temp": _float_or_default(inputs.get("carb_temp"), 500),
        "act_temp": _float_or_default(inputs.get("act_temp"), 750),
        "act_time": _float_or_default(inputs.get("act_time"), 1.5),
        "n_doped": bool(inputs.get("n_doped", False)),
        "meas_temp": _float_or_default(inputs.get("meas_temp"), 25),
        "measure_pressure": _float_or_default(inputs.get("measure_pressure"), 1.0),
    }
    for col in ml_engine.LEVEL2_EXTRA_COLS:
        if col in inputs and inputs[col] is not None and inputs[col] != "":
            payload[col] = inputs[col]
    return payload


def _format_engine_result(res: dict[str, Any], lang: str = "th") -> dict[str, Any]:
    """Adapt ``ml_engine.predict_uptake`` response for ``web/app.py``."""
    norm_lang = _normalize_lang(lang)
    uptake = _float_or_default(res.get("uptake_mmol_g"), 0.0)
    shap_items: list[dict[str, Any]] = []
    for item in res.get("shap_contributions", []):
        impact = round(_float_or_default(item.get("impact"), 0.0), 2)
        if impact == 0.0:
            continue
        reason = str(item.get("reason") or item.get("sentence", ""))
        if impact < 0:
            if norm_lang == "en":
                reason = reason.replace("increases prediction", "decreases prediction")
            else:
                reason = reason.replace("เพิ่มค่าทำนาย", "ลดค่าทำนาย")
                if "เพิ่ม" in reason and "ลด" not in reason:
                    reason = reason.replace("เพิ่ม", "ลด")
        shap_items.append(
            {
                "label": str(item.get("feature", "")),
                "impact": impact,
                "reason": reason,
            }
        )
    base_val = round(_float_or_default(res.get("base_value"), 0.0), 2)
    shown_sum = round(sum(_float_or_default(s.get("impact"), 0.0) for s in shap_items), 2)
    residual = round(uptake - (base_val + shown_sum), 2)
    if abs(residual) >= 0.01:
        if norm_lang == "en":
            verb = "increase prediction" if residual > 0 else "decrease prediction"
            shap_items.append(
                {
                    "label": "Other Factors (Net Residual)",
                    "impact": residual,
                    "reason": (
                        f"Other factors {verb} ({residual:+.2f} mmol/g) "
                        "so contributions match the predicted uptake"
                    ),
                }
            )
        else:
            verb = "เพิ่มค่าทำนาย" if residual > 0 else "ลดค่าทำนาย"
            shap_items.append(
                {
                    "label": "ตัวแปรอื่นรวม",
                    "impact": residual,
                    "reason": f"ตัวแปรอื่นรวม {verb} ({residual:+.2f} mmol/g) เพื่อให้ผลรวมตรงกับค่าทำนาย",
                }
            )
    return {
        "uptake_mmol_g": uptake,
        "uptake_mg_g": round(uptake * _CO2_MMOL_TO_MG_PER_G, 1),
        "ci80_low": _float_or_default(res.get("ci80_low"), 0.0),
        "ci80_high": _float_or_default(res.get("ci80_high"), 0.0),
        "status_tier": str(res["confidence_level"]),
        "status_label": str(res["status_label"]),
        "mahalanobis_dist": _float_or_default(res.get("mahalanobis_dist"), 0.0),
        "ood_reasons": list(res.get("ood_reasons", [])),
        "base_value": _float_or_default(res.get("base_value"), 0.0),
        "shap_items": shap_items,
        "model_level": _int_or_default(res.get("model_level"), 1),
        "model_name": str(res["model_name"]),
        "q_hat_80": _float_or_default(res.get("q_hat_80"), 0.0),
    }


def get_researcher_preview(
    inputs: dict[str, Any],
    level: int | None = None,
    lang: str = "th",
) -> dict[str, Any]:
    """Run real trained Level 1 (RF) or Level 2 (RF) prediction for ``web/app.py``."""
    norm_lang = _normalize_lang(lang)
    engine_payload = _to_engine_inputs(inputs)
    res = ml_engine.predict_uptake(engine_payload, level=level, lang=norm_lang)
    return _format_engine_result(res, lang=norm_lang)


def _candidate_grid(
    crop_name: str,
    max_temp: int,
    activators: list[str],
    meas_temp: int,
    level: int = 1,
    extra_inputs: dict[str, Any] | None = None,
    lang: str = "th",
) -> list[dict]:
    norm_lang = _normalize_lang(lang)
    crop = _resolve_crop(crop_name)
    valid_acts = [a for a in activators if a in _ACTIVATOR_TO_ENGINE] or ["CO2", "Steam", "H3PO4"]
    capped_temp = min(880, _int_or_default(max_temp, 0))
    if capped_temp < 480:
        return []

    temp_points = sorted({t for t in (500, 550, 600, 650, 700, 750, 800, 850, capped_temp) if t <= capped_temp})
    candidates: list[dict] = []

    for act in valid_acts:
        is_gas = _is_gas_activator(act)
        ratios = (0.0,) if is_gas else (1.5, 2.0, 2.5, 3.0)
        for temp in temp_points:
            for ratio in ratios:
                for n_doped in (False, True):
                    if is_gas and n_doped and capped_temp <= 620:
                        continue
                    act_time = 1.5 if temp >= 650 else 1.0
                    carb_temp = 450 if temp <= 550 else 500
                    ui_inp: dict[str, Any] = {
                        "crop_name": crop,
                        "activator": act,
                        "ratio": ratio,
                        "carb_temp": carb_temp,
                        "act_temp": temp,
                        "act_time": act_time,
                        "n_doped": n_doped,
                        "meas_temp": meas_temp,
                    }
                    if extra_inputs:
                        ui_inp.update(extra_inputs)
                    eng_inp = _to_engine_inputs(ui_inp)
                    res = ml_engine.predict_uptake(eng_inp, level=level, lang=norm_lang, include_shap=False)
                    conf_level = str(res["confidence_level"])
                    if conf_level == "ood":
                        continue
                    uptake = round(max(0.0, _float_or_default(res.get("uptake_mmol_g"), 0.0)), 2)
                    candidates.append(
                        {
                            "crop": crop,
                            "activator": act,
                            "ratio": ratio,
                            "ratio_str": _ratio_display(act, ratio, lang=norm_lang),
                            "act_temp": temp,
                            "act_time": act_time,
                            "n_doped": n_doped,
                            "pred": {
                                "uptake_mmol_g": uptake,
                                "uptake_mg_g": round(uptake * _CO2_MMOL_TO_MG_PER_G, 1),
                                "ci80_low": _float_or_default(res.get("ci80_low"), 0.0),
                                "ci80_high": _float_or_default(res.get("ci80_high"), 0.0),
                                "status_tier": conf_level,
                                "mahalanobis_dist": _float_or_default(res.get("mahalanobis_dist"), 0.0),
                                "ood_reasons": list(res.get("ood_reasons", [])),
                                "model_level": _int_or_default(res.get("model_level"), 1),
                                "model_name": str(res["model_name"]),
                            },
                        }
                    )

    if not candidates:
        return []

    # Rank by predicted uptake first so rank 1..5 never invert, then confidence tier and lower CI bound
    tier_rank = {"high": 0, "medium": 1, "low": 2, "ood": 3}
    candidates.sort(
        key=lambda c: (
            c["pred"]["uptake_mmol_g"],
            -tier_rank.get(c["pred"]["status_tier"], 2),
            c["pred"]["ci80_low"],
            -c["act_temp"],
            -c["ratio"],
        ),
        reverse=True,
    )
    return candidates


def _build_farmer_steps(
    crop: str,
    act: str,
    ratio_str: str,
    temp_c: int,
    time_h: float,
    n_doped: bool,
    lang: str = "th",
) -> list[str]:
    norm_lang = _normalize_lang(lang)
    carb_temp = 450 if temp_c <= 550 else 500
    if norm_lang == "en":
        disp_crop = crop_name_label(crop, lang="en")
        step1 = (
            f"Dry {disp_crop} thoroughly, crush into small pieces, and carbonize "
            f"into biochar at approximately {carb_temp} °C."
        )
        if _is_gas_activator(act):
            step2 = (
                "Impregnate the biochar with dilute urea solution for nitrogen doping "
                "and dry before loading into the furnace."
                if n_doped
                else "No corrosive chemical impregnation is needed; load the biochar directly for physical activation."
            )
            gas_label = "steam" if act == "Steam" else "CO2 gas"
            step3 = f"Activate at {temp_c} °C for {time_h:.1f} h under {gas_label} flow to develop microporosity."
            step4 = "Cool the activated carbon inside the sealed furnace and store in a dry, airtight container (no chemical washing required)."
        else:
            n_note = " together with a small amount of urea for nitrogen doping" if n_doped else ""
            step2 = f"Mix or impregnate the biochar with {act} at a {ratio_str} mass ratio{n_note} and dry slightly."
            step3 = f"Activate in the furnace at {temp_c} °C continuously for {time_h:.1f} h."
            step4 = "Allow to cool, then wash repeatedly with clean water until neutral (pH ~7) before drying."
        return [step1, step2, step3, step4]

    step1 = f"ตาก{crop}ให้แห้งสนิทและบดย่อยเป็นชิ้นเล็ก จากนั้นเผาเป็นถ่านตั้งต้นที่อุณหภูมิประมาณ {carb_temp} °C"
    if _is_gas_activator(act):
        step2 = (
            "คลุกถ่านตั้งต้นกับสารละลายยูเรียเจือจางเพื่อเติมไนโตรเจน แล้วผึ่งให้แห้งก่อนเข้าเตา"
            if n_doped
            else "ไม่ต้องแช่สารเคมีกัดกร่อน สามารถนำถ่านตั้งต้นเข้าสู่ขั้นเผากระตุ้นได้ทันที"
        )
        gas_label = "ไอน้ำ" if act == "Steam" else "แก๊ส CO2"
        step3 = f"เผากระตุ้นที่อุณหภูมิ {temp_c} °C นาน {time_h:.1f} ชั่วโมง พร้อมป้อน{gas_label}เพื่อเปิดรูพรุน"
        step4 = "พักถ่านให้เย็นตัวในเตาที่ปิดสนิท แล้วเก็บในภาชนะแห้งกันความชื้น (ไม่ต้องล้างสารเคมี)"
    else:
        n_note = " ร่วมกับยูเรียเล็กน้อยเพื่อเพิ่มจุดยึดจับไนโตรเจน" if n_doped else ""
        step2 = f"คลุกหรือแช่ถ่านตั้งต้นกับ {act} ในอัตราส่วน {ratio_str}{n_note} แล้วผึ่งให้หมาด"
        step3 = f"เผากระตุ้นในเตาที่อุณหภูมิ {temp_c} °C ต่อเนื่อง {time_h:.1f} ชั่วโมง"
        step4 = "ปล่อยให้เย็น แล้วล้างด้วยน้ำสะอาดหลายครั้งจนค่าความเป็นกรด-ด่างเป็นกลาง (pH ประมาณ 7) ก่อนตากแห้ง"
    return [step1, step2, step3, step4]


def get_farmer_recommendations(
    crop_name: str,
    max_temp: int,
    activators: list[str],
    lang: str = "th",
) -> list[dict]:
    """Return 3 distinct synthesis recipes scored by the real trained Level 1 model."""
    norm_lang = _normalize_lang(lang)
    crop = _resolve_crop(crop_name)
    disp_crop = crop_name_label(crop, lang=norm_lang)
    pool = _candidate_grid(crop, max_temp, activators, meas_temp=25, level=1, lang=norm_lang)
    if not pool:
        pool = _candidate_grid(crop, max_temp, ["CO2", "Steam", "H3PO4"], meas_temp=25, level=1, lang=norm_lang)

    chosen: list[dict] = []
    seen_acts: set[str] = set()
    for cand in pool:
        if cand["activator"] not in seen_acts:
            seen_acts.add(cand["activator"])
            chosen.append(cand)
            if len(chosen) == 3:
                break

    for cand in pool:
        if len(chosen) == 3:
            break
        sig = (cand["activator"], cand["act_temp"], cand["ratio"], cand["n_doped"])
        if all((c["activator"], c["act_temp"], c["ratio"], c["n_doped"]) != sig for c in chosen):
            if not any(
                c["activator"] == cand["activator"]
                and c["n_doped"] == cand["n_doped"]
                and abs(c["act_temp"] - cand["act_temp"]) < 50
                for c in chosen
            ):
                chosen.append(cand)

    for cand in pool:
        if len(chosen) == 3:
            break
        if cand not in chosen:
            chosen.append(cand)

    chosen.sort(
        key=lambda c: (c["pred"]["uptake_mmol_g"], -c["act_temp"], -c["ratio"]),
        reverse=True,
    )

    results: list[dict] = []
    for idx, cand in enumerate(chosen[:3], start=1):
        pred = cand["pred"]
        uptake = pred["uptake_mmol_g"]
        if norm_lang == "en":
            grade = "Excellent" if uptake >= 4.2 else ("Good" if uptake >= 3.2 else "Fair")
            confidence = "High Reliability" if pred["status_tier"] == "high" else "Moderate Reliability"
            n_tag = " with nitrogen doping" if cand["n_doped"] else ""
            summary_line = (
                f"{disp_crop} activated with {cand['activator']} at {cand['act_temp']} °C "
                f"for {cand['act_time']:.1f} h{n_tag}"
            )
        else:
            grade = "ดีมาก" if uptake >= 4.2 else ("ดี" if uptake >= 3.2 else "พอใช้")
            confidence = "มั่นใจสูง" if pred["status_tier"] == "high" else "มั่นใจปานกลาง"
            n_tag = " พร้อมเติมไนโตรเจน" if cand["n_doped"] else ""
            summary_line = f"ใช้{crop}กระตุ้นด้วย {cand['activator']} ที่ {cand['act_temp']} °C นาน {cand['act_time']:.1f} ชม.{n_tag}"
        results.append(
            {
                "rank": idx,
                "grade": grade,
                "co2_kg_per_ton": round(uptake * _CO2_MMOL_TO_MG_PER_G, 1),
                "uptake_mmol_g": uptake,
                "ci80_low": pred["ci80_low"],
                "ci80_high": pred["ci80_high"],
                "confidence": confidence,
                "activator": cand["activator"],
                "ratio_str": cand["ratio_str"],
                "temp_c": cand["act_temp"],
                "time_h": cand["act_time"],
                "n_doped": cand["n_doped"],
                "summary_line": summary_line,
                "steps": _build_farmer_steps(
                    crop,
                    cand["activator"],
                    cand["ratio_str"],
                    cand["act_temp"],
                    cand["act_time"],
                    cand["n_doped"],
                    lang=norm_lang,
                ),
            }
        )
    return results


def get_researcher_top5(
    crop_name: str,
    max_temp: int,
    activators: list[str],
    meas_temp: int = 25,
    level: int = 1,
    extra_inputs: dict[str, Any] | None = None,
    lang: str = "th",
) -> list[dict]:
    """Return top-5 diverse synthesis conditions scored by the real trained model."""
    norm_lang = _normalize_lang(lang)
    crop = _resolve_crop(crop_name)
    raw_pool = _candidate_grid(
        crop,
        max_temp,
        activators,
        meas_temp=meas_temp,
        level=level,
        extra_inputs=extra_inputs,
        lang=norm_lang,
    )
    # Collapse recipes with identical predictions and synthesis parameters into one row
    merged_groups: dict[tuple, list[dict]] = {}
    for cand in raw_pool:
        pred = cand["pred"]
        key = (
            pred["uptake_mmol_g"],
            pred["ci80_low"],
            pred["ci80_high"],
            cand["ratio"],
            cand["act_temp"],
            cand["act_time"],
            cand["n_doped"],
        )
        merged_groups.setdefault(key, []).append(cand)

    pool: list[dict] = []
    act_sep = " or " if norm_lang == "en" else " หรือ "
    for group in merged_groups.values():
        first = dict(group[0])
        acts: list[str] = []
        for item in group:
            act_name = str(item["activator"])
            if norm_lang == "en":
                act_name = _ACTIVATOR_TO_ENGINE.get(act_name, act_name)
            if act_name not in acts:
                acts.append(act_name)
        if acts and norm_lang == "en":
            first["activator"] = acts[0]
        if len(acts) > 1:
            # "A หรือ B" / "A or B" = use either one (the model predicts the same value), not a mixture
            first["activator"] = act_sep.join(acts)
            first["_merged_activators"] = acts
            if all(_is_gas_activator(a) for a in acts):
                first["ratio_str"] = "Gas (0.0)" if norm_lang == "en" else "ไม่ใช้สารเคมี (แก๊ส)"
        pool.append(first)

    # Collapse N-doping twins: same recipe with/without N whose predictions differ by <= 0.05 mmol/g.
    # Keep the higher-scoring one (pool is sorted best-first) and mark N-doping as optional.
    n_twin_tol = 0.05
    kept_by_recipe: dict[tuple, dict] = {}
    deduped_pool: list[dict] = []
    for cand in pool:
        recipe_key = (cand["activator"], cand["ratio"], cand["act_temp"], cand["act_time"])
        twin = kept_by_recipe.get(recipe_key)
        if (
            twin is not None
            and twin["n_doped"] != cand["n_doped"]
            and not twin.get("_n_either")
            and abs(twin["pred"]["uptake_mmol_g"] - cand["pred"]["uptake_mmol_g"]) <= n_twin_tol
        ):
            twin["_n_either"] = True
            continue
        if twin is None:
            kept_by_recipe[recipe_key] = cand
        deduped_pool.append(cand)
    pool = deduped_pool

    # Pick diverse formulas: cap recipes per activator so the table can still reach 5 rows
    # (1 each when >=5 activator groups, otherwise enough per group to fill 5).
    selected: list[dict] = []
    act_counts: dict[str, int] = {}
    seen_scores: set[tuple] = set()
    n_act_groups = max(1, len({c["activator"] for c in pool}))
    max_per_act = 1 if n_act_groups >= 5 else math.ceil(5 / n_act_groups)

    for cand in pool:
        act = cand["activator"]
        score_sig = (act, cand["pred"]["uptake_mmol_g"])
        if act_counts.get(act, 0) == 0 and score_sig not in seen_scores:
            act_counts[act] = 1
            seen_scores.add(score_sig)
            selected.append(cand)
            if len(selected) >= 5:
                break

    for cand in pool:
        if len(selected) == 5:
            break
        if cand in selected:
            continue
        act = cand["activator"]
        if act_counts.get(act, 0) >= max_per_act:
            continue
        score_sig = (act, cand["pred"]["uptake_mmol_g"])
        if score_sig in seen_scores:
            continue
        if not any(
            s["activator"] == act
            and s["n_doped"] == cand["n_doped"]
            and abs(s["act_temp"] - cand["act_temp"]) < 50
            and abs(s["ratio"] - cand["ratio"]) < 0.5
            for s in selected
        ):
            act_counts[act] = act_counts.get(act, 0) + 1
            seen_scores.add(score_sig)
            selected.append(cand)

    for cand in pool:
        if len(selected) == 5:
            break
        act = cand["activator"]
        if act_counts.get(act, 0) >= max_per_act:
            continue
        if cand not in selected and (act, cand["pred"]["uptake_mmol_g"]) not in seen_scores:
            act_counts[act] = act_counts.get(act, 0) + 1
            seen_scores.add((act, cand["pred"]["uptake_mmol_g"]))
            selected.append(cand)

    tier_rank = {"high": 0, "medium": 1, "low": 2, "ood": 3}
    selected.sort(
        key=lambda c: (
            c["pred"]["uptake_mmol_g"],
            -tier_rank.get(c["pred"]["status_tier"], 2),
            c["pred"]["ci80_low"],
            -c["act_temp"],
            -c["ratio"],
        ),
        reverse=True,
    )

    tier_labels = (
        {
            "high": "High Reliability",
            "medium": "Caution (Limited Samples)",
            "low": "Preliminary Trend",
            "ood": "Out of Training Range",
        }
        if norm_lang == "en"
        else {
            "high": "ความเชื่อมั่นสูง",
            "medium": "ควรระวัง (ตัวอย่างจำกัด)",
            "low": "แนวโน้มเบื้องต้น",
            "ood": "นอกขอบเขตข้อมูล",
        }
    )
    rows: list[dict] = []
    for idx, cand in enumerate(selected[:5], start=1):
        pred = cand["pred"]
        act = cand["activator"]
        merged_acts = cand.get("_merged_activators", [])
        n_either = bool(cand.get("_n_either"))
        ci_half_width = (pred["ci80_high"] - pred["ci80_low"]) / 2.0

        if norm_lang == "en":
            if act in _ACT_REASONS_EN:
                act_reason = _ACT_REASONS_EN[act]
            elif merged_acts and all(_is_gas_activator(a) for a in merged_acts):
                act_reason = (
                    "Physical gas-phase activation that opens micropores cleanly without "
                    "corrosive chemical agents or alkaline effluent"
                )
            else:
                act_reason = "Develops porous carbon structure favorable for CO2 adsorption"

            if n_either:
                n_text = "where nitrogen doping is optional (predicted difference <= 0.05 mmol/g)"
                n_doped_text = "Optional"
            elif cand["n_doped"]:
                n_text = "combined with nitrogen doping to increase basic surface sites for chemical CO2 affinity"
                n_doped_text = "N-doped"
            else:
                n_text = "focusing on pure microporous carbon structure without nitrogen doping"
                n_doped_text = "Un-doped"

            confidence = (
                "Wide Interval — Caution"
                if ci_half_width > 2.98
                else tier_labels.get(pred["status_tier"], "Preliminary Trend")
            )
            reason = f"{act_reason}; activated at {cand['act_temp']} °C (within the {max_temp} °C ceiling), {n_text}"
            if len(merged_acts) > 1:
                reason += (
                    f" — use either {' or '.join(merged_acts)} (do not mix). "
                    "Limited training samples; the model predicts identical values for these agents"
                )
        else:
            act_reason = _ACT_REASONS.get(act, "ช่วยพัฒนาโครงสร้างรูพรุนสำหรับดักจับ CO2")
            if n_either:
                n_text = "จะเติมไนโตรเจนหรือไม่ก็ได้ (ค่าทำนายต่างกันไม่เกิน 0.05 mmol/g)"
                n_doped_text = "เลือกได้"
            elif cand["n_doped"]:
                n_text = "ร่วมกับการเติมไนโตรเจนเพื่อเพิ่มจุดจับ CO2 เชิงเคมี"
                n_doped_text = "เติม"
            else:
                n_text = "เน้นโครงสร้างรูพรุนไมโครพอร์บริสุทธิ์โดยไม่เติมไนโตรเจน"
                n_doped_text = "ไม่เติม"

            confidence = (
                "ช่วงกว้าง ควรระวัง"
                if ci_half_width > 2.98
                else tier_labels.get(pred["status_tier"], "แนวโน้มเบื้องต้น")
            )
            reason = f"{act_reason} ที่อุณหภูมิ {cand['act_temp']} °C (ไม่เกินเพดาน {max_temp} °C) {n_text}"
            if len(merged_acts) > 1:
                reason += (
                    f" — เลือกใช้ {' หรือ '.join(merged_acts)} ตัวใดตัวหนึ่ง (ไม่ต้องผสมกัน) "
                    "โมเดลทำนายได้ค่าเท่ากันเพราะข้อมูลฝึกของสารเหล่านี้มีน้อย"
                )
        rows.append(
            {
                "rank": idx,
                "activator": act,
                "ratio": cand["ratio"],
                "ratio_str": cand["ratio_str"],
                "act_temp": cand["act_temp"],
                "act_time": cand["act_time"],
                "n_doped": cand["n_doped"],
                "n_either": n_either,
                "n_doped_text": n_doped_text,
                "merged_activators": list(merged_acts),
                "uptake_mmol_g": pred["uptake_mmol_g"],
                "uptake_mg_g": pred["uptake_mg_g"],
                "ci80_low": pred["ci80_low"],
                "ci80_high": pred["ci80_high"],
                "confidence": confidence,
                "model_level": pred["model_level"],
                "model_name": pred["model_name"],
                "reason": reason,
            }
        )
    return rows
