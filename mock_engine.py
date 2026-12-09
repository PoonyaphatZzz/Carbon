"""Prediction, uncertainty, OOD, feature attribution, and recommendation engine
for Activated Carbon CO2 Adsorption (backed by real trained Level 1 & Level 2 models).

Preserves the full public API of `mock_engine.py` for `app.py` and `web/`, while
delegating all predictions, conformal intervals, benchmarks, and feature importances
to `ml_engine.py` and `models/trained/`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import ml_engine

if TYPE_CHECKING:
    import pandas as pd

BIOMASS_GROUPS: list[str] = ml_engine.BIOMASS_GROUPS
ACTIVATORS: list[str] = ml_engine.ACTIVATORS

PRESETS: dict[str, dict] = {
    "กะลามะพร้าว + KOH (มาตรฐาน)": {
        "biomass": "กะลามะพร้าว (เปลือกแข็ง/เมล็ด)",
        "activator": "KOH",
        "ratio": 2.5,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
    "แกลบ + KOH เติมไนโตรเจน": {
        "biomass": "แกลบและฟางข้าว (ฟาง-แกลบ-ชานอ้อย)",
        "activator": "KOH",
        "ratio": 2.5,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": True,
        "meas_temp": 25,
    },
    "ซังข้าวโพด + H3PO4 (อุณหภูมิปานกลาง)": {
        "biomass": "ซังข้าวโพด (ฟาง-แกลบ-ชานอ้อย)",
        "activator": "H3PO4",
        "ratio": 2.0,
        "carb_temp": 450,
        "act_temp": 550,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
    "ไม้ไผ่ + K2CO3 (ลดการกัดกร่อน)": {
        "biomass": "ไม้ไผ่และเศษไม้ (ไม้/อื่นๆ)",
        "activator": "K2CO3",
        "ratio": 2.0,
        "carb_temp": 500,
        "act_temp": 750,
        "act_time": 1.5,
        "n_doped": True,
        "meas_temp": 25,
    },
    "เปลือกส้มโอ + ZnCl2 (กระตุ้นอุณหภูมิต่ำ)": {
        "biomass": "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)",
        "activator": "ZnCl2",
        "ratio": 2.0,
        "carb_temp": 450,
        "act_temp": 550,
        "act_time": 1.5,
        "n_doped": False,
        "meas_temp": 25,
    },
}

FARMER_BIOMASS_MAP: dict[str, str] = {
    "กะลามะพร้าว": BIOMASS_GROUPS[0],
    "แกลบและฟางข้าว": BIOMASS_GROUPS[1],
    "ซังข้าวโพด": BIOMASS_GROUPS[2],
    "ไม้ไผ่และเศษไม้": BIOMASS_GROUPS[3],
    "เปลือกส้มโอ/เปลือกผลไม้": BIOMASS_GROUPS[4],
}

EQUIPMENT_LEVELS: dict[str, dict] = {
    "เตาเผาพื้นบ้าน / ไม่มีเครื่องคุมอุณหภูมิ (ประมาณ 550 °C, ไม่ใช้สารเคมีอันตราย)": {
        "max_temp": 600,
        "activators": ["CO2 (กายภาพ)", "H3PO4"],
    },
    "เตาเผาคุมอุณหภูมิปานกลาง (สูงสุด 700 °C, หาซื้อสารพื้นฐานได้)": {
        "max_temp": 700,
        "activators": ["K2CO3", "H3PO4", "ZnCl2"],
    },
    "เตาเผาอุณหภูมิสูง / ห้องปฏิบัติการ (สูงสุด 850 °C, ใช้ได้ทุกสาร)": {
        "max_temp": 850,
        "activators": ["KOH", "K2CO3", "H3PO4", "ZnCl2", "CO2 (กายภาพ)"],
    },
}


def predict_uptake(inputs: dict[str, Any], level: int | None = None) -> dict[str, Any]:
    """Predict CO2 uptake (mmol/g) using the real trained Level 1 or Level 2 model."""
    return ml_engine.predict_uptake(inputs, level=level)


def _recipe_reason(cand: dict, max_temp: int) -> str:
    act = cand["activator"]
    t = cand["act_temp"]
    r = cand["ratio"]
    nd = cand["n_doped"]
    parts: list[str] = []
    if act == "KOH":
        parts.append(f"KOH อัตราส่วน {r:.1f}:1 ที่ {t} °C สร้างอัลตราไมโครพอร์ได้หนาแน่นที่สุด")
    elif act == "K2CO3":
        parts.append(f"K2CO3 ที่ {t} °C ให้รูพรุนไมโครพอร์สูงและลดการกัดกร่อนเตาเผาเมื่อเทียบกับ KOH")
    elif act in ("ZnCl2", "H3PO4"):
        parts.append(f"{act} ใช้ความร้อนปานกลาง ({t} °C) ประหยัดพลังงานเตาเผาและควบคุมง่าย")
    else:
        parts.append(f"การกระตุ้นด้วย CO2 ที่ {t} °C ไม่ต้องใช้ขั้นตอนล้างสารเคมีกรด-ด่างหลังเผา")

    if nd:
        parts.append("เสริมด้วยการเติมไนโตรเจนเพื่อเพิ่มตำแหน่งดูดซับเชิงเคมีอ่อน")
    else:
        parts.append("สังเคราะห์ขั้นตอนเดียวโดยไม่ต้องเติมสารตั้งต้นไนโตรเจน")

    if t <= min(600, max_temp):
        parts.append("เหมาะกับห้องปฏิบัติการที่ต้องการจำกัดภาระความร้อนของเตาเผา")
    return " ".join(parts)


def recommend_conditions(
    biomass: str,
    max_temp: int,
    activators: list[str],
    meas_temp: int = 25,
    level: int = 1,
    extra_inputs: dict[str, Any] | None = None,
) -> list[dict]:
    """Recommend top-5 synthesis conditions using batch inference from the real trained model."""
    if not activators:
        return []

    temps = [t for t in (500, 550, 600, 650, 700, 750, 800, 850) if t <= max_temp]
    if not temps:
        return []

    grid_rows: list[dict[str, Any]] = []
    for act in activators:
        for ratio in (1.0, 1.5, 2.0, 2.5, 3.0):
            for act_temp in temps:
                carb_temp = 450 if act_temp <= 500 else 500
                if carb_temp >= act_temp:
                    continue
                for act_time in (1.0, 1.5, 2.0):
                    for n_doped in (False, True):
                        row = {
                            "biomass": biomass,
                            "activator": act,
                            "ratio": ratio,
                            "carb_temp": carb_temp,
                            "act_temp": act_temp,
                            "act_time": act_time,
                            "n_doped": n_doped,
                            "meas_temp": meas_temp,
                        }
                        if extra_inputs:
                            row.update(extra_inputs)
                        grid_rows.append(row)

    if not grid_rows:
        return []

    preds = ml_engine.predict_batch(grid_rows, level=level)
    q_hat = float(ml_engine._load_artifact(level)["q_hat_80"])

    candidates: list[dict] = []
    for row, uptake in zip(grid_rows, preds):
        candidates.append(
            {
                "activator": row["activator"],
                "ratio": row["ratio"],
                "act_temp": row["act_temp"],
                "act_time": row["act_time"],
                "n_doped": row["n_doped"],
                "uptake_mmol_g": uptake,
                "ci80_low": round(max(0.0, uptake - q_hat), 2),
                "ci80_high": round(uptake + q_hat, 2),
            }
        )

    candidates.sort(
        key=lambda c: (c["uptake_mmol_g"], -c["act_temp"], -c["ratio"], -c["act_time"]),
        reverse=True,
    )

    unique_grid: list[dict] = []
    seen_grid: set[tuple] = set()
    for c in candidates:
        key = (c["activator"], c["ratio"], c["act_temp"], c["n_doped"])
        if key not in seen_grid:
            seen_grid.add(key)
            unique_grid.append(c)

    selected: list[dict] = []

    def _is_near_dup(cand: dict) -> bool:
        return any(
            s["activator"] == cand["activator"]
            and s["n_doped"] == cand["n_doped"]
            and abs(s["act_temp"] - cand["act_temp"]) <= 50
            and abs(s["ratio"] - cand["ratio"]) <= 0.5
            for s in selected
        )

    seen_acts: set[str] = set()
    for c in unique_grid:
        if c["activator"] not in seen_acts:
            seen_acts.add(c["activator"])
            selected.append(c)
            if len(selected) >= min(3, len(activators)):
                break
    if not any(not s["n_doped"] for s in selected):
        best_undoped = next((c for c in unique_grid if not c["n_doped"]), None)
        if best_undoped is not None and len(selected) < 5:
            selected.append(best_undoped)

    for c in unique_grid:
        if len(selected) >= 5:
            break
        if c in selected or _is_near_dup(c):
            continue
        selected.append(c)

    for c in unique_grid:
        if len(selected) >= 5:
            break
        if c not in selected:
            selected.append(c)

    selected.sort(
        key=lambda c: (c["uptake_mmol_g"], -c["act_temp"], -c["ratio"]),
        reverse=True,
    )

    return [
        {
            "rank": idx,
            "activator": c["activator"],
            "ratio": c["ratio"],
            "act_temp": c["act_temp"],
            "act_time": c["act_time"],
            "n_doped": c["n_doped"],
            "uptake_mmol_g": c["uptake_mmol_g"],
            "ci80_low": c["ci80_low"],
            "ci80_high": c["ci80_high"],
            "reason": _recipe_reason(c, max_temp=max_temp),
        }
        for idx, c in enumerate(selected[:5], start=1)
    ]


def get_benchmark_df(level: int = 1) -> pd.DataFrame:
    return ml_engine.get_benchmark_df(level=level)


def get_p3_evaluation() -> list[dict[str, Any]]:
    return ml_engine.get_p3_evaluation()


def get_shap_importance(level: int = 1, top_n: int = 10) -> list[dict[str, Any]]:
    return ml_engine.get_shap_importance(level=level, top_n=top_n)


def get_training_ranges(level: int = 1) -> list[dict[str, str]]:
    return ml_engine.get_training_ranges(level=level)


def get_model_info() -> dict[str, Any]:
    return ml_engine.get_model_info()


def _farmer_steps(cand: dict, biomass_label: str) -> list[str]:
    act = cand["activator"]
    act_temp = cand["act_temp"]
    act_time = cand["act_time"]
    ratio = cand["ratio"]
    n_doped = cand["n_doped"]
    carb_temp = 450 if act_temp <= 500 else 500

    step1 = f"1. ตากแห้ง{biomass_label}และบดเป็นชิ้นเล็ก จากนั้นเผาไล่ความชื้นเป็นถ่านตั้งต้นที่ {carb_temp} °C"
    if act == "CO2 (กายภาพ)":
        step2 = (
            "2. ไม่ต้องแช่สารเคมีกัดกร่อน คลุกยูเรียเล็กน้อยเพื่อเติมไนโตรเจนก่อนเข้าเตา"
            if n_doped
            else "2. ไม่ต้องผสมสารเคมี นำถ่านตั้งต้นเข้าสู่ขั้นตอนเผากระตุ้นได้ทันที"
        )
        step3 = f"3. เผากระตุ้นที่อุณหภูมิ {act_temp} °C นาน {act_time:.1f} ชม. พร้อมปล่อยแก๊ส CO2 ผ่านเตาเพื่อเปิดรูพรุน"
        step4 = "4. พักให้เย็นในเตาและเก็บในภาชนะปิดสนิท (ไม่ต้องล้างสารเคมี)"
    else:
        n_note = " ร่วมกับยูเรียเพื่อเติมไนโตรเจน" if n_doped else ""
        step2 = f"2. แช่หรือคลุกถ่านกับสารกระตุ้น {act} อัตราส่วน {ratio:.1f} : 1{n_note} แล้วผึ่งให้หมาด"
        step3 = f"3. เผากระตุ้นในเตาที่อุณหภูมิ {act_temp} °C นาน {act_time:.1f} ชม."
        step4 = "4. พักให้เย็น แล้วล้างด้วยน้ำสะอาดจนเป็นกลาง (pH ~ 7) ก่อนตากหรืออบให้แห้ง"

    return [step1, step2, step3, step4]


def recommend_for_farmer(
    biomass_group: str,
    max_temp: int,
    activators: list[str],
    meas_temp: int = 25,
) -> list[dict]:
    """Return top-3 plain-Thai activated carbon recipes enriched for end-users."""
    resolved_biomass = FARMER_BIOMASS_MAP.get(biomass_group, biomass_group)
    short_label = next(
        (k for k, v in FARMER_BIOMASS_MAP.items() if v == resolved_biomass),
        biomass_group.split(" ")[0],
    )
    recipes = recommend_conditions(resolved_biomass, max_temp, activators, meas_temp=meas_temp)[:3]

    enriched: list[dict] = []
    for r in recipes:
        uptake = r["uptake_mmol_g"]
        ci_width = r["ci80_high"] - r["ci80_low"]
        is_high_conf = ci_width <= 2.2
        enriched.append(
            {
                **r,
                "grade": "ดีมาก" if uptake >= 4.5 else ("ดี" if uptake >= 3.2 else "พอใช้"),
                "co2_kg_per_ton": round(uptake * 44.01, 1),
                "status_color": "green" if is_high_conf else "amber",
                "status_text": "มั่นใจสูง" if is_high_conf else "มั่นใจปานกลาง",
                "steps_thai": _farmer_steps(r, short_label),
            }
        )
    return enriched
