"""Mock prediction, uncertainty, OOD, SHAP explanation, and recommendation engine
for YSC 2027 Activated Carbon CO2 Adsorption prototype (29YCSC01720T).

# ponytail: analytical physics-informed response surface; replace with trained
# CatBoost/LightGBM + split-conformal + empirical Mahalanobis artifacts once locked.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import math

if TYPE_CHECKING:
    import pandas as pd

BIOMASS_GROUPS: list[str] = [
    "กะลามะพร้าว (เปลือกแข็ง/เมล็ด)",
    "แกลบและฟางข้าว (ฟาง-แกลบ-ชานอ้อย)",
    "ซังข้าวโพด (ฟาง-แกลบ-ชานอ้อย)",
    "ไม้ไผ่และเศษไม้ (ไม้/อื่นๆ)",
    "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)",
]

ACTIVATORS: list[str] = [
    "KOH",
    "K2CO3",
    "ZnCl2",
    "H3PO4",
    "CO2 (กายภาพ)",
]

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

_BASE_VALUE = 3.40

_STATUS_LABELS = {
    "high": "ความเชื่อมั่นสูง (อยู่ในขอบเขตข้อมูลฝึก)",
    "medium": "ความเชื่อมั่นปานกลาง (ข้อมูลใกล้ขอบเขต)",
    "ood": "นอกขอบเขตข้อมูลฝึก (ควรระวังค่าทำนาย)",
}

_BIOMASS_EFFECT = {
    "กะลามะพร้าว (เปลือกแข็ง/เมล็ด)": (0.44, "กะลามะพร้าว", "โครงสร้างลิกนินหนาแน่นช่วยให้เกิดอัลตราไมโครพอร์ได้ดี"),
    "ไม้ไผ่และเศษไม้ (ไม้/อื่นๆ)": (0.18, "ไม้ไผ่และเศษไม้", "ปริมาณคาร์บอนคงตัวสูงและให้โครงสร้างรูพรุนสม่ำเสมอ"),
    "ซังข้าวโพด (ฟาง-แกลบ-ชานอ้อย)": (0.06, "ซังข้าวโพด", "สัดส่วนเซลลูโลสและลิกนินสมดุลต่อการกระตุ้น"),
    "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)": (-0.08, "เปลือกส้มโอ/ผลไม้", "มีเนื้อเยื่อโปร่งและหมู่ฟังก์ชันออกซิเจนตามธรรมชาติแต่ความหนาแน่นคาร์บอนปานกลาง"),
    "แกลบและฟางข้าว (ฟาง-แกลบ-ชานอ้อย)": (-0.28, "แกลบและฟางข้าว", "ปริมาณซิลิกาและเถ้าตามธรรมชาติสูงจึงลดสัดส่วนคาร์บอนกัมมันต์ต่อกรัม"),
}

_ACTIVATOR_SPEC = {
    # activator: (intrinsic_impact, opt_temp, temp_sigma, opt_ratio, ratio_sigma)
    "KOH": (0.68, 760.0, 115.0, 2.55, 1.05),
    "K2CO3": (0.42, 750.0, 115.0, 2.45, 1.05),
    "ZnCl2": (-0.14, 560.0, 105.0, 2.00, 1.00),
    "H3PO4": (-0.26, 545.0, 105.0, 1.95, 1.00),
    "CO2 (กายภาพ)": (-0.18, 825.0, 110.0, 1.80, 1.45),
}


def _gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-(((x - mu) / sigma) ** 2))


def _fmt_signed(val: float) -> str:
    return f"{val:+.2f} mmol/g"


def _assess_domain(
    activator: str,
    ratio: float,
    carb_temp: float,
    act_temp: float,
    act_time: float,
    n_doped: bool,
) -> tuple[str, list[str], float]:
    ood_reasons: list[str] = []
    med_reasons: list[str] = []

    if act_temp < 450 or act_temp > 900:
        ood_reasons.append(f"อุณหภูมิกระตุ้น {act_temp:.0f} °C อยู่นอกช่วงข้อมูลหลัก (450–900 °C)")
    elif act_temp > 850:
        med_reasons.append(f"อุณหภูมิกระตุ้น {act_temp:.0f} °C สูงกว่า 850 °C ซึ่งมีจำนวนข้อมูลอ้างอิงลดลง")
    elif act_temp < 500:
        med_reasons.append(f"อุณหภูมิกระตุ้น {act_temp:.0f} °C อยู่ใกล้ขอบล่างของชุดข้อมูลฝึก")

    if ratio < 0.5 or ratio > 4.0:
        ood_reasons.append(f"อัตราส่วนสารกระตุ้น {ratio:.1f} อยู่นอกช่วงข้อมูลฝึก (0.5–4.0)")
    elif ratio > 3.5:
        med_reasons.append(f"อัตราส่วนสารกระตุ้นสูง ({ratio:.1f}) อยู่ใกล้ขอบเขตข้อมูลและเสี่ยงต่อการกัดกร่อนรูพรุนเกินขนาด")
    elif ratio < 0.8 and activator != "CO2 (กายภาพ)":
        med_reasons.append(f"อัตราส่วนสารกระตุ้นค่อนข้างต่ำ ({ratio:.1f}) มีตัวอย่างเปรียบเทียบในวรรณกรรมจำกัด")

    if activator in ("ZnCl2", "H3PO4"):
        if act_temp > 800:
            ood_reasons.append(
                f"การใช้ {activator} ที่อุณหภูมิสูง ({act_temp:.0f} °C > 800 °C) อยู่นอกขอบเขตข้อมูลฝึกและเสี่ยงต่อการสลายตัวหรือระเหยของสารกระตุ้น"
            )
        elif act_temp > 700:
            med_reasons.append(
                f"การใช้ {activator} ที่ {act_temp:.0f} °C สูงกว่าช่วงที่นิยม (500–650 °C) ข้อมูลอ้างอิงค่อนข้างบางเบา"
            )
    elif activator in ("KOH", "K2CO3") and act_temp < 550:
        ood_reasons.append(
            f"การกระตุ้นด้วย {activator} ที่ {act_temp:.0f} °C (< 550 °C) ต่ำกว่าช่วงที่เกิดปฏิกิริยาเคมีสมบูรณ์ในชุดข้อมูลฝึก"
        )
    elif activator == "CO2 (กายภาพ)":
        if act_temp < 650:
            ood_reasons.append(
                f"การกระตุ้นทางกายภาพด้วย CO2 ที่ {act_temp:.0f} °C (< 650 °C) เกิดปฏิกิริยาแก๊สซิฟิเคชันต่ำและอยู่นอกช่วงข้อมูลฝึก"
            )
        elif act_temp < 720:
            med_reasons.append(
                f"การกระตุ้นด้วย CO2 ที่ {act_temp:.0f} °C อยู่ใกล้ขอบล่างของการพัฒนารูพรุนไมโครพอร์"
            )
        if n_doped:
            med_reasons.append("การเติมไนโตรเจนร่วมกับการกระตุ้นด้วย CO2 กายภาพมีจำนวนงานวิจัยอ้างอิงน้อยกว่ากลุ่มด่าง")

    if carb_temp < 350 or carb_temp > 650:
        ood_reasons.append(f"อุณหภูมิคาร์บอไนซ์ {carb_temp:.0f} °C อยู่นอกช่วงมาตรฐานของชุดข้อมูล (350–650 °C)")
    if carb_temp >= act_temp:
        ood_reasons.append("อุณหภูมิคาร์บอไนซ์สูงกว่าหรือเท่ากับอุณหภูมิกระตุ้น ซึ่งเป็นสภาวะที่ผิดปกติในการสังเคราะห์")

    if act_time < 0.5 or act_time > 3.5:
        ood_reasons.append(f"เวลากระตุ้น {act_time:.1f} ชม. อยู่นอกช่วงข้อมูลหลักของการทดลอง (0.5–3.5 ชม.)")
    elif act_time > 2.5:
        med_reasons.append(f"เวลากระตุ้นนานกว่า 2.5 ชม. ({act_time:.1f} ชม.) มีข้อมูลเปรียบเทียบค่อนข้างน้อย")

    _, opt_t, sig_t, opt_r, sig_r = _ACTIVATOR_SPEC.get(activator, _ACTIVATOR_SPEC["KOH"])
    z_t = (act_temp - opt_t) / (sig_t * 0.95)
    z_r = (ratio - opt_r) / (sig_r * 0.95)
    z_c = (carb_temp - 500.0) / 85.0
    z_h = (act_time - 1.5) / 0.75
    mdist = math.sqrt(0.85 + z_t**2 + z_r**2 + 0.5 * z_c**2 + 0.6 * z_h**2)

    if ood_reasons:
        mdist = max(mdist, 3.85 + 0.35 * (len(ood_reasons) - 1))
        return "ood", ood_reasons, round(mdist, 2)
    if med_reasons or mdist >= 2.45:
        if not med_reasons:
            med_reasons.append("สภาวะการสังเคราะห์รวมอยู่ใกล้ขอบการกระจายตัวของชุดข้อมูลฝึก")
        mdist = min(max(mdist, 2.45), 3.55)
        return "medium", med_reasons, round(mdist, 2)

    mdist = min(mdist, 2.35)
    return "high", [], round(mdist, 2)


def predict_uptake(inputs: dict) -> dict:
    biomass = str(inputs.get("biomass", BIOMASS_GROUPS[0]))
    activator = str(inputs.get("activator", "KOH"))
    ratio = float(inputs.get("ratio", 2.5))
    carb_temp = int(round(float(inputs.get("carb_temp", 500))))
    act_temp = int(round(float(inputs.get("act_temp", 750))))
    act_time = float(inputs.get("act_time", 1.5))
    n_doped = bool(inputs.get("n_doped", False))
    meas_temp = int(round(float(inputs.get("meas_temp", 25))))

    bio_imp, bio_short, bio_desc = _BIOMASS_EFFECT.get(
        biomass, (0.0, biomass.split(" ")[0], "คุณสมบัติวัตถุดิบอยู่ในเกณฑ์เฉลี่ยของชุดข้อมูล")
    )
    act_base, opt_t, sig_t, opt_r, sig_r = _ACTIVATOR_SPEC.get(activator, _ACTIVATOR_SPEC["KOH"])

    # Temperature impact (activator-specific response curve)
    temp_imp = 0.62 * _gauss(act_temp, opt_t, sig_t) - 0.24
    if activator in ("ZnCl2", "H3PO4") and act_temp > 680:
        temp_imp -= 0.55 * (((act_temp - 680.0) / 140.0) ** 1.4)
    elif activator in ("KOH", "K2CO3") and act_temp > 850:
        temp_imp -= 0.28 * ((act_temp - 850.0) / 80.0)

    # Ratio impact + high-ratio/high-temp over-etching penalty
    over_etched = False
    if activator == "CO2 (กายภาพ)":
        ratio_imp = 0.14 * _gauss(ratio, opt_r, sig_r) - 0.06
    else:
        amp = 0.48 if activator in ("KOH", "K2CO3") else 0.36
        ratio_imp = amp * _gauss(ratio, opt_r, sig_r) - (0.18 if amp > 0.4 else 0.14)
        if ratio > 3.3 and act_temp > 800:
            over_etched = ratio > 3.5 and act_temp > 850
            penalty = 0.90 * ((ratio - 3.3) / 1.0) * ((act_temp - 800.0) / 100.0)
            ratio_imp -= penalty

    # N-doping impact (+0.35 to +0.55 mmol/g total gain vs undoped)
    if n_doped:
        thermal_n_loss = 0.10 * max(0.0, (act_temp - 800.0) / 150.0)
        doped_imp = 0.43 - thermal_n_loss
    else:
        doped_imp = -0.05

    # Activation time & pre-carbonization impacts
    time_imp = 0.18 * _gauss(act_time, 1.55, 0.85) - 0.10
    if act_time > 2.5:
        time_imp -= 0.12 * (act_time - 2.5)
    carb_imp = 0.14 * _gauss(carb_temp, 500.0, 120.0) - 0.07

    # Reference measurement temperature adjustment (~1.45x higher at 0 °C vs 25 °C)
    meas_imp_25 = -0.28
    uptake_25 = max(
        0.95,
        _BASE_VALUE + bio_imp + act_base + temp_imp + ratio_imp + doped_imp + time_imp + carb_imp + meas_imp_25,
    )
    if meas_temp == 0:
        meas_imp = meas_imp_25 + 0.45 * uptake_25
    else:
        meas_imp = meas_imp_25 - 0.03 * (meas_temp - 25)

    # Build rounded SHAP contributions so base_value + sum(impacts) == uptake_mmol_g
    act_reason = {
        "KOH": "ช่วยกัดกร่อนโครงสร้างคาร์บอนให้เกิดรูพรุนอัลตราไมโครพอร์ขนาดเล็กกว่า 0.7 nm ได้ดีเยี่ยม",
        "K2CO3": "ช่วยสร้างรูพรุนไมโครพอร์ได้ดีโดยกัดกร่อนอุปกรณ์น้อยกว่าด่างแก่",
        "ZnCl2": "เร่งการดึงน้ำและสร้างรูพรุนขนาดเล็กถึงกลางแต่ให้สัดส่วนอัลตราไมโครพอร์น้อยกว่ากลุ่มโพแทสเซียม",
        "H3PO4": "มักส่งเสริมรูพรุนขนาดเมโซพอร์ร่วมกับไมโครพอร์จึงให้ค่าดูดซับ CO2 ที่ 1 bar ต่ำกว่ากลุ่มด่าง",
        "CO2 (กายภาพ)": "เปิดรูพรุนด้วยปฏิกิริยาแก๊สซิฟิเคชันโดยไม่ใช้สารเคมีตกค้างแต่ได้ปริมาตรไมโครพอร์ปานกลาง",
    }.get(activator, "ส่งผลต่อกลไกการพัฒนาโครงสร้างรูพรุน")

    if temp_imp >= 0.12:
        temp_txt = f"อุณหภูมิกระตุ้น {act_temp} °C อยู่ในช่วงเหมาะสมของ {activator} ช่วยเพิ่มการสร้างรูพรุนไมโครพอร์"
    elif temp_imp >= -0.08:
        temp_txt = f"อุณหภูมิกระตุ้น {act_temp} °C ให้การพัฒนารูพรุนในระดับปานกลางสำหรับ {activator}"
    elif act_temp > opt_t:
        temp_txt = f"อุณหภูมิกระตุ้น {act_temp} °C สูงเกินช่วงเหมาะสมของ {activator} ทำให้ผนังรูพรุนบางส่วนยุบหรือขยายตัว"
    else:
        temp_txt = f"อุณหภูมิกระตุ้น {act_temp} °C ยังต่ำกว่าจุดเหมาะสมของ {activator} การเปิดรูพรุนจึงยังไม่สมบูรณ์"

    if over_etched:
        ratio_txt = f"อัตราส่วน {ratio:.1f} ร่วมกับอุณหภูมิสูงทำให้เกิดการกัดกร่อนเกินขนาด (Over-etching) รูพรุนขยายเป็นเมโซพอร์"
    elif ratio_imp >= 0.08:
        ratio_txt = f"อัตราส่วนสารกระตุ้นต่อชีวมวล {ratio:.1f} : 1 เหมาะสมต่อการสร้างรูพรุนไมโครพอร์อย่างทั่วถึง"
    elif ratio > opt_r:
        ratio_txt = f"อัตราส่วนสารกระตุ้นต่อชีวมวล {ratio:.1f} : 1 ค่อนข้างสูง เริ่มลดผลได้คาร์บอนและขยายขนาดรูพรุน"
    else:
        ratio_txt = f"อัตราส่วนสารกระตุ้นต่อชีวมวล {ratio:.1f} : 1 ค่อนข้างน้อยสำหรับ {activator}"

    doped_txt = (
        "การเติมไนโตรเจนช่วยเพิ่มหมู่ฟังก์ชันเบส (เช่น Pyridinic/Pyrrolic-N) ที่ดึงดูดโมเลกุล CO2 ได้ดีขึ้น"
        if n_doped
        else "ไม่ได้เติมสารไนโตรเจน การดูดซับจึงพึ่งพาแรงแวนเดอร์วาลส์ในรูพรุนไมโครพอร์เป็นหลัก"
    )
    meas_txt = (
        "การวัดที่ 0 °C เอื้อต่อกระบวนการดูดซับแบบคายความร้อน (Physisorption) ทำให้เก็บกัก CO2 ได้สูงขึ้นราว 1.45 เท่า"
        if meas_temp == 0
        else f"การวัดที่ {meas_temp} °C พลังงานจลน์ของโมเลกุลแก๊สสูงกว่าที่ 0 °C ค่าการดูดซับสมดุลจึงต่ำกว่าสภาวะน้ำแข็ง"
    )
    time_txt = (
        f"เวลากระตุ้น {act_time:.1f} ชม. เพียงพอต่อการเปิดรูพรุนโดยไม่สูญเสียเนื้อคาร์บอนเกินไป"
        if time_imp >= 0
        else f"เวลากระตุ้น {act_time:.1f} ชม. เบี่ยงเบนจากช่วงเหมาะสม (1.0–2.0 ชม.)"
    )
    carb_txt = (
        f"อุณหภูมิคาร์บอไนซ์ {carb_temp} °C ช่วยไล่สารระเหยและคงโครงสร้างถ่านตั้งต้นได้ดี"
        if carb_imp >= 0
        else f"อุณหภูมิคาร์บอไนซ์ {carb_temp} °C เบี่ยงเบนจากช่วงเตรียมถ่านมาตรฐาน (450–550 °C)"
    )

    raw_rows = [
        ("ชนิดสารกระตุ้น", activator, round(act_base, 2), f"สารกระตุ้น {activator} {act_reason}"),
        ("อุณหภูมิกระตุ้น", f"{act_temp} °C", round(temp_imp, 2), temp_txt),
        ("อัตราส่วนสารกระตุ้นต่อชีวมวล", f"{ratio:.1f} : 1", round(ratio_imp, 2), ratio_txt),
        ("กลุ่มวัตถุดิบชีวมวล", bio_short, round(bio_imp, 2), f"วัตถุดิบ{bio_short}มี{bio_desc}"),
        (
            "การเติมสารไนโตรเจน (N-doping)",
            "เติมไนโตรเจน" if n_doped else "ไม่เติมไนโตรเจน",
            round(doped_imp, 2),
            doped_txt,
        ),
        ("อุณหภูมิขณะวัดการดูดซับ", f"{meas_temp} °C (1 bar)", round(meas_imp, 2), meas_txt),
        ("เวลากระตุ้น", f"{act_time:.1f} ชม.", round(time_imp, 2), time_txt),
        ("อุณหภูมิคาร์บอไนซ์", f"{carb_temp} °C", round(carb_imp, 2), carb_txt),
    ]

    uptake = round(max(0.80, _BASE_VALUE + sum(r[2] for r in raw_rows)), 2)

    shap_contributions = [
        {
            "feature": feat,
            "value_str": val_s,
            "impact": imp,
            "sentence": f"{txt} ({_fmt_signed(imp)})",
        }
        for feat, val_s, imp, txt in sorted(raw_rows, key=lambda x: abs(x[2]), reverse=True)
    ]

    conf_level, ood_reasons, mdist = _assess_domain(
        activator=activator,
        ratio=ratio,
        carb_temp=carb_temp,
        act_temp=act_temp,
        act_time=act_time,
        n_doped=n_doped,
    )

    scale = 1.30 if meas_temp == 0 else 1.00
    if conf_level == "high":
        half_w = (0.34 + 0.06 * mdist) * scale
    elif conf_level == "medium":
        half_w = (0.60 + 0.08 * mdist) * scale
    else:
        half_w = (1.05 + 0.12 * mdist) * scale

    return {
        "uptake_mmol_g": uptake,
        "ci80_low": round(max(0.20, uptake - half_w), 2),
        "ci80_high": round(uptake + half_w, 2),
        "confidence_level": conf_level,
        "status_label": _STATUS_LABELS[conf_level],
        "ood_reasons": ood_reasons,
        "mahalanobis_dist": mdist,
        "base_value": _BASE_VALUE,
        "shap_contributions": shap_contributions,
    }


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
) -> list[dict]:
    if not activators:
        return []

    temps = [t for t in (500, 550, 600, 650, 700, 750, 800, 850) if t <= max_temp]
    if not temps:
        return []

    candidates: list[dict] = []
    for act in activators:
        for ratio in (1.0, 1.5, 2.0, 2.5, 3.0):
            for act_temp in temps:
                carb_temp = 450 if act_temp <= 500 else 500
                for act_time in (1.0, 1.5, 2.0):
                    for n_doped in (False, True):
                        res = predict_uptake(
                            {
                                "biomass": biomass,
                                "activator": act,
                                "ratio": ratio,
                                "carb_temp": carb_temp,
                                "act_temp": act_temp,
                                "act_time": act_time,
                                "n_doped": n_doped,
                                "meas_temp": meas_temp,
                            }
                        )
                        if res["confidence_level"] == "ood":
                            continue
                        candidates.append(
                            {
                                "activator": act,
                                "ratio": ratio,
                                "act_temp": act_temp,
                                "act_time": act_time,
                                "n_doped": n_doped,
                                "uptake_mmol_g": res["uptake_mmol_g"],
                                "ci80_low": res["ci80_low"],
                                "ci80_high": res["ci80_high"],
                            }
                        )

    if not candidates:
        return []

    # Sort best uptake first; tie-break by lower temperature, lower ratio, shorter time
    candidates.sort(
        key=lambda c: (c["uptake_mmol_g"], -c["act_temp"], -c["ratio"], -c["act_time"]),
        reverse=True,
    )

    # Collapse identical (activator, ratio, act_temp, n_doped) across minor act_time variants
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

    # Pass 1: seed best candidate from up to 3 distinct activators + 1 undoped option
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

    # Pass 2: fill up to 5 with highest-uptake diverse candidates (including undoped/different regimes)
    for c in unique_grid:
        if len(selected) >= 5:
            break
        if c in selected or _is_near_dup(c):
            continue
        selected.append(c)

    # Fallback if strict diversity left fewer than 5 (e.g., narrow max_temp=500 with 1 activator)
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


def get_benchmark_df() -> pd.DataFrame:
    import pandas as pd

    # Prototype illustrative R^2 metrics across validation protocols P0-P3
    rows = [
        ("CatBoost", 0.91, 0.78, 0.72, 0.74),
        ("LightGBM", 0.90, 0.76, 0.70, 0.73),
        ("XGBoost", 0.89, 0.75, 0.69, 0.72),
        ("Random Forest", 0.87, 0.72, 0.66, 0.69),
        ("MLP", 0.85, 0.69, 0.63, 0.66),
        ("SVR (RBF)", 0.79, 0.67, 0.62, 0.65),
        ("Ridge Regression", 0.58, 0.51, 0.47, 0.49),
    ]
    df = pd.DataFrame(
        [
            {
                "Model": model,
                "P0_Random": p0,
                "P1_Group_DOI": p1,
                "P2_Leave_Biomass": p2,
                "P3_Temporal": p3,
                "Leakage_Gap": round(p0 - p1, 2),
            }
            for model, p0, p1, p2, p3 in rows
        ]
    )
    df.attrs["is_prototype_placeholder"] = True
    df.attrs["note"] = "ตัวเลขจำลองต้นแบบ (ค่า R² เปรียบเทียบตามเกณฑ์การแบ่งข้อมูล P0–P3 รอผลล็อกโมเดลจริง)"
    return df


def get_training_ranges() -> list[dict]:
    return [
        {
            "parameter": "กลุ่มวัตถุดิบชีวมวล",
            "min_max": "5 กลุ่มหลัก",
            "unit": "ประเภท",
            "note": "กะลามะพร้าว, แกลบ/ฟางข้าว, ซังข้าวโพด, ไม้ไผ่/เศษไม้, เปลือกส้มโอ/ผลไม้",
        },
        {
            "parameter": "ชนิดสารกระตุ้น",
            "min_max": "KOH, K2CO3, ZnCl2, H3PO4, CO2",
            "unit": "ชนิด",
            "note": "ครอบคลุมสารกระตุ้นเคมีกลุ่มด่าง กรด/เกลือโลหะ และการกระตุ้นทางกายภาพ",
        },
        {
            "parameter": "อัตราส่วนสารกระตุ้นต่อชีวมวล",
            "min_max": "0.5 – 4.0",
            "unit": "อัตราส่วนน้ำหนัก",
            "note": "ช่วงที่เหมาะสม 1.5 – 3.0 (มากกว่า 3.5 เริ่มเสี่ยงต่อการกัดกร่อนผนังรูพรุนเกินขนาด)",
        },
        {
            "parameter": "อุณหภูมิคาร์บอไนซ์",
            "min_max": "350 – 650",
            "unit": "°C",
            "note": "ขั้นเตรียมถ่านก่อนกระตุ้น และต้องต่ำกว่าอุณหภูมิกระตุ้น (นิยม 450 – 550 °C)",
        },
        {
            "parameter": "อุณหภูมิกระตุ้น (KOH / K2CO3)",
            "min_max": "550 – 900",
            "unit": "°C",
            "note": "เกิดอัลตราไมโครพอร์สูงสุดในช่วง 700 – 800 °C",
        },
        {
            "parameter": "อุณหภูมิกระตุ้น (ZnCl2 / H3PO4)",
            "min_max": "450 – 800",
            "unit": "°C",
            "note": "ช่วงที่เหมาะสม 500 – 650 °C (สูงกว่า 800 °C อยู่นอกขอบเขตข้อมูลฝึก)",
        },
        {
            "parameter": "อุณหภูมิกระตุ้น (CO2 กายภาพ)",
            "min_max": "650 – 900",
            "unit": "°C",
            "note": "ต้องการอุณหภูมิสูงเพื่อให้เกิดแก๊สซิฟิเคชันเปิดรูพรุน (เหมาะสม 800 – 850 °C)",
        },
        {
            "parameter": "เวลากระตุ้น",
            "min_max": "0.5 – 3.5",
            "unit": "ชั่วโมง",
            "note": "ช่วงมาตรฐานในวรรณกรรม 1.0 – 2.0 ชั่วโมง",
        },
        {
            "parameter": "การเติมสารไนโตรเจน (N-doping)",
            "min_max": "ไม่เติม / เติม",
            "unit": "สถานะ",
            "note": "เช่น ยูเรีย หรือเมลามีน ช่วยเพิ่มหมู่ฟังก์ชันเบส (+0.35 ถึง +0.55 mmol/g)",
        },
        {
            "parameter": "อุณหภูมิขณะวัดการดูดซับ CO2",
            "min_max": "0 หรือ 25",
            "unit": "°C (ที่ 1 bar)",
            "note": "ที่ 0 °C ให้ค่าการดูดซับสูงกว่า 25 °C ประมาณ 1.45 เท่าตามธรรมชาติการคายความร้อน",
        },
    ]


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
        is_high_conf = ci_width <= 0.9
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
