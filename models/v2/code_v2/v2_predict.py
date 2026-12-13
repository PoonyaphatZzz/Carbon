"""v2_predict.py — ทำนายการดูดซับ CO₂ จากสูตรที่กรอกในเว็บ (โมเดลรุ่น 2 + ช่วงทำนาย 80% วิธี D + คำเตือน)

ใช้งาน (รันจากในโฟลเดอร์ code_v2/ หรือเพิ่ม code_v2 เข้า sys.path):

    from v2_predict import Predictor
    p = Predictor()                       # โหลด ../models/v2_level{1,2}.joblib
    p.options()                           # ตัวเลือกของช่องหมวดหมู่ (ใช้ทำ dropdown)
    p.field_info()                        # หน่วย + ช่วงค่าที่โมเดลเคยเห็น (ใช้ทำฟอร์ม)
    r = p.predict({"biomass_group": "เปลือกแข็ง/เมล็ด", "activation_method": "Chemical",
                   "activating_agent": "KOH", "agent_ratio": 2, "act_temp": 700, "act_time": 1,
                   "S_BET": 1500, "measure_temp": 25, "measure_pressure": 1})
    r["prediction"], r["lower"], r["upper"], r["reliability"], r["warnings"]

    table = p.predict_many(df_or_list_of_dicts)   # คัดกรองหลายสูตร → ตารางจัดอันดับ
                                                  # (สูตรความน่าเชื่อถือ "ต่ำ" อยู่ท้าย แล้วเรียงตามค่าทำนาย)

ช่องที่ไม่รู้ค่า ให้เว้นว่าง (None) โมเดลจะเติมด้วยค่ามัธยฐานของกลุ่มชีวมวล
หน่วย: อุณหภูมิ °C, เวลา ชั่วโมง, ความดัน bar, S_BET m²/g, V cm³/g, ธาตุ wt%, agent_ratio = สาร:ชีวมวล (มวล/มวล), ผล mmol/g
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import ALL_CAT_COLS, GROUP_A_NUM, GROUP_B_NUM, GROUP_C_NUM, GROUP_D_NUM
from v2_data import add_features, clean_columns
from v2_interval import tree_sigma

FIELDS = {  # ชื่อคอลัมน์: (label ภาษาไทย, หน่วย)
    "biomass_group": ("กลุ่มชีวมวล", ""), "activation_method": ("วิธีกระตุ้น", ""),
    "activating_agent": ("สารกระตุ้น", ""), "n_doping": ("การเติมไนโตรเจน", ""),
    "raw_C": ("คาร์บอนในวัตถุดิบ", "wt%"), "raw_N": ("ไนโตรเจนในวัตถุดิบ", "wt%"), "raw_O": ("ออกซิเจนในวัตถุดิบ", "wt%"),
    "agent_ratio": ("สัดส่วนสารกระตุ้นต่อชีวมวล", "g/g"), "carb_temp": ("อุณหภูมิคาร์บอไนซ์", "°C"),
    "act_temp": ("อุณหภูมิกระตุ้น", "°C"), "act_time": ("เวลากระตุ้น", "h"),
    "S_BET": ("พื้นที่ผิว BET", "m²/g"), "V_total": ("ปริมาตรรูพรุนรวม", "cm³/g"),
    "V_micro": ("ปริมาตรรูพรุนขนาดเล็ก", "cm³/g"), "char_N": ("ไนโตรเจนในถ่าน", "wt%"), "char_O": ("ออกซิเจนในถ่าน", "wt%"),
    "measure_temp": ("อุณหภูมิที่วัด", "°C"), "measure_pressure": ("ความดัน CO₂ ที่วัด", "bar"),
}
NUM_FIELDS = GROUP_A_NUM + GROUP_B_NUM + GROUP_C_NUM + GROUP_D_NUM
REQUIRED = ["biomass_group", "activation_method", "measure_temp", "measure_pressure"]
PORE_FIELDS = ["S_BET", "V_micro", "V_total"]
WIDE_HALFWIDTH = {1: 2.98, 2: 1.68}   # ครึ่งความกว้างที่ percentile 90 บนข้อมูลเทรน (results/interval_D_final.csv)
P4_R2 = {1: 0.24, 2: 0.53}           # R² บนเปเปอร์ใหม่ปี 2026 (results/P4_final_evaluation.csv)
LOW_SBET = 150                        # ถ่านพื้นที่ผิวต่ำ: ข้อมูลเทรนมีแค่ 21 แถว คลาดเคลื่อนสูง (P1 MAE 1.22)


def _fmt(v):
    return f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.3g}"


class Predictor:
    def __init__(self, models_dir=None):
        d = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "models"
        self.art = {lv: joblib.load(d / f"v2_level{lv}.joblib") for lv in (1, 2)}
        prep = self.art[2]["pipeline"].named_steps["prep"]
        _, cat_pipe, cat_cols = next(t for t in prep.transformers_ if t[0] == "cat")
        self._options = {c: [str(v) for v in cats] for c, cats in
                         zip(cat_cols, cat_pipe.named_steps["encoder"].categories_)}

    # ---------- ข้อมูลสำหรับสร้างฟอร์ม ----------
    def options(self):
        """ค่าที่โมเดลรู้จักของแต่ละช่องหมวดหมู่ (ค่าอื่นทำนายได้แต่จะมีคำเตือน)"""
        return {c: list(v) for c, v in self._options.items()}

    def field_info(self):
        b = self.art[2]["range_bounds"]
        return {c: {"label": lab, "unit": u, "required": c in REQUIRED,
                    "train_min": b.get(c, {}).get("min"), "train_max": b.get(c, {}).get("max")}
                for c, (lab, u) in FIELDS.items()}

    # ---------- ทำนาย ----------
    def predict(self, recipe, level=None):
        """recipe = dict ของสูตรเดียว → dict ผลลัพธ์"""
        r = self.predict_many([recipe], level=level, rank=False).iloc[0]
        f = lambda v: None if pd.isna(v) else round(float(v), 3)
        return {"prediction": f(r.prediction), "lower": f(r.lower), "upper": f(r.upper),
                "level": None if pd.isna(r.level) else int(r.level),
                "reliability": r.reliability, "warnings": list(r.warning_list), "error": r.error}

    def predict_many(self, recipes, level=None, rank=True):
        """recipes = DataFrame หรือ list ของ dict → DataFrame ผลลัพธ์ (คอลัมน์อื่น เช่น ชื่อสูตร จะถูกเก็บไว้)"""
        raw = pd.DataFrame(recipes).reset_index(drop=True)
        df = clean_columns(raw)
        out = raw.copy()
        for c in ["prediction", "lower", "upper", "halfwidth", "level", "reliability", "error"]:
            out[c] = np.nan if c in ("prediction", "lower", "upper", "halfwidth", "level") else ""
        out["warning_list"] = [[] for _ in range(len(df))]

        ok = np.ones(len(df), bool)
        for i, row in df.iterrows():
            missing = [FIELDS[c][0] for c in REQUIRED if pd.isna(row[c])]
            if missing:
                out.at[i, "error"] = "ต้องกรอก: " + ", ".join(missing); ok[i] = False
            elif pd.notna(row.V_micro) and pd.notna(row.V_total) and row.V_micro > row.V_total + 1e-9:
                out.at[i, "error"] = "V_micro มากกว่า V_total ไม่ได้"; ok[i] = False
            elif any(pd.notna(row[c]) and row[c] < 0 for c in NUM_FIELDS):
                out.at[i, "error"] = "ค่าตัวเลขติดลบไม่ได้"; ok[i] = False

        lv = pd.Series(level if level else 0, index=df.index)
        if not level:
            lv[:] = np.where(df[PORE_FIELDS].notna().any(axis=1), 2, 1)
        feats = add_features(df)
        for L in (1, 2):
            idx = df.index[ok & (lv == L).to_numpy()]
            if len(idx) == 0:
                continue
            a = self.art[L]; X = feats.loc[idx, a["input_columns"]]
            pred = a["pipeline"].predict(X); half = a["interval"]["q"] * tree_sigma(a["pipeline"], X)
            out.loc[idx, "prediction"] = pred; out.loc[idx, "halfwidth"] = half
            out.loc[idx, "lower"] = np.maximum(pred - half, 0); out.loc[idx, "upper"] = pred + half
            out.loc[idx, "level"] = L
            for i in idx:
                w, major = self._warnings(df.loc[i], L, out.at[i, "halfwidth"])
                out.at[i, "warning_list"] = w
                out.at[i, "reliability"] = "ต่ำ" if major else ("ระวัง" if w else "ปกติ")

        out["warnings"] = out.warning_list.map(lambda w: " | ".join(w))
        if rank:   # สูตรที่เชื่อถือได้ (ปกติ/ระวัง) ขึ้นก่อน สูตรที่ความน่าเชื่อถือต่ำไปอยู่ท้าย แล้วเรียงตามค่าทำนาย
            out["_r"] = out.reliability.map({"ปกติ": 0, "ระวัง": 0, "ต่ำ": 1}).fillna(2)
            out = out.sort_values(["_r", "prediction"], ascending=[True, False]).drop(columns="_r").reset_index(drop=True)
            out["rank"] = np.where(out.prediction.notna(), np.arange(1, len(out) + 1), np.nan)
            out["rank_by_lower"] = out.lower.rank(ascending=False, method="min")   # เรียงแบบระวัง (ขอบล่าง)
        return out

    def _warnings(self, row, L, half):
        w, major = [], False
        if L == 1:
            w.append(f"ไม่มีค่ารูพรุน (S_BET / V_micro / V_total) จึงใช้ Level 1 ซึ่งทดสอบกับเปเปอร์ใหม่ได้ R² {P4_R2[1]} "
                     "ผลเป็นแค่แนวโน้ม"); major = True
        if row.measure_temp not in (0, 25):
            w.append(f"โมเดลเทรนด้วยข้อมูลที่วัด 0 และ 25 °C เท่านั้น (กรอก {_fmt(row.measure_temp)} °C)"); major = True
        for c, b in self.art[L]["range_bounds"].items():
            v = row.get(c)
            if c in FIELDS and c != "measure_temp" and pd.notna(v) and not (b["min"] - 1e-9 <= v <= b["max"] + 1e-9):
                w.append(f"{FIELDS[c][0]} = {_fmt(v)} {FIELDS[c][1]} อยู่นอกช่วงที่โมเดลเคยเห็น "
                         f"({_fmt(b['min'])}–{_fmt(b['max'])})".replace("  ", " ")); major = True
        if L == 2 and pd.notna(row.S_BET) and row.S_BET < LOW_SBET:
            w.append(f"ถ่านพื้นที่ผิวต่ำ (< {LOW_SBET} m²/g) มีข้อมูลเทรนน้อย คลาดเคลื่อนสูง"); major = True
        for c, opts in self._options.items():
            if pd.notna(row.get(c)) and str(row[c]) not in opts:
                w.append(f"{FIELDS[c][0]} '{row[c]}' ไม่มีในข้อมูลเทรน โมเดลจะไม่ใช้ช่องนี้"); major = True
        if L == 2 and pd.isna(row.S_BET):
            w.append("ไม่มี S_BET โมเดลเติมด้วยค่ามัธยฐานของกลุ่มชีวมวล")
        if half > WIDE_HALFWIDTH[L]:
            w.append(f"ช่วงทำนายกว้าง (±{half:.2f} mmol/g) โมเดลไม่ค่อยมั่นใจสูตรนี้")
        return w, major


if __name__ == "__main__":
    p = Predictor()
    demo = [
        {"name": "KOH 1:2 700°C (มีค่ารูพรุน)", "biomass_group": "เปลือกแข็ง/เมล็ด", "activation_method": "Chemical",
         "activating_agent": "KOH", "agent_ratio": 2, "carb_temp": 500, "act_temp": 700, "act_time": 1,
         "S_BET": 1500, "V_total": 0.8, "V_micro": 0.6, "measure_temp": 25, "measure_pressure": 1},
        {"name": "ไม่มีค่ารูพรุน", "biomass_group": "ฟาง-แกลบ-ชานอ้อย", "activation_method": "Chemical",
         "activating_agent": "KOH", "agent_ratio": 3, "act_temp": 800, "act_time": 1, "measure_temp": 0, "measure_pressure": 1},
    ]
    t = p.predict_many(demo)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
    print(t[["rank", "name", "prediction", "lower", "upper", "level", "reliability", "warnings"]].round(2).to_string(index=False))
