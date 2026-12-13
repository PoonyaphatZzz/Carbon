# v2_data.py — โหลดชุดข้อมูลรอบ 3 และสร้าง feature ใหม่ของโมเดลรุ่น 2
# feature ใหม่คำนวณจากแถวเดียวกันเท่านั้น (ไม่ใช้สถิติจากแถวอื่น) จึงไม่รั่วข้าม train/test
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (ALL_CAT_COLS, ALL_NUM_COLS, GROUP_A_CAT, GROUP_A_NUM, GROUP_B_CAT,
                    GROUP_B_NUM, GROUP_C_NUM, GROUP_D_NUM, TARGET_COL)
from pipeline_utils import GroupMedianImputerAndFilter

DATA_FILE = "CO2_Biomass_Dataset_20261210-round3.csv"

# ธงบอกว่าค่าไหนเปเปอร์ไม่รายงาน (1 = หาย) — ให้โมเดลแยกได้ว่าค่าที่เติมด้วย median เป็นค่าเดา
FLAG_SOURCES_L1 = {"miss_raw": "raw_C", "miss_carb_temp": "carb_temp"}
FLAG_SOURCES_L2 = {**FLAG_SOURCES_L1, "miss_S_BET": "S_BET", "miss_V_micro": "V_micro",
                   "miss_V_total": "V_total", "miss_char_N": "char_N"}
RATIO_COL = "Vmicro_frac"   # V_micro / V_total = สัดส่วนรูพรุนขนาดเล็ก (ultramicro/micro ดูด CO2 ได้ดีที่ ≤ 1 bar)


def clean_columns(df):
    """แปลงคอลัมน์ตัวเลขเป็น float และตัดช่องว่างในคอลัมน์หมวดหมู่ (คอลัมน์ที่ไม่มีจะสร้างเป็นค่าว่าง)"""
    df = df.copy()
    for c in ALL_NUM_COLS + ["pub_year"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in ["doi"] + ALL_CAT_COLS:
        if c not in df:
            df[c] = np.nan
        df[c] = df[c].astype(str).str.strip()
        df.loc[df[c].isin(["nan", "", "None"]), c] = np.nan
    return df


def add_features(df):
    """feature รุ่น 2: ธงค่าหาย + Vmicro_frac (ใช้ทั้งตอนเทรนและตอนทำนายในเว็บ ให้เหมือนกันทุกครั้ง)"""
    df = df.copy()
    for flag, src in FLAG_SOURCES_L2.items():
        df[flag] = df[src].isna().astype(float)
    df[RATIO_COL] = (df["V_micro"] / df["V_total"]).clip(upper=1.0)
    return df


def load_data(path=DATA_FILE):
    df = clean_columns(pd.read_csv(path, encoding="utf-8-sig"))
    df = df.dropna(subset=[TARGET_COL, "doi", "pub_year"])
    df = df[df["measure_pressure"] <= 1.1].reset_index(drop=True)   # เหมือนรุ่น 1: ตัดแถว 2 bar
    assert (df["V_micro"].isna() | df["V_total"].isna() | (df["V_micro"] <= df["V_total"] + 1e-9)).all()
    return add_features(df)


def feature_spec(level, version):
    """คืน (num_cols ที่เติมด้วย median กลุ่ม, flag_cols, cat_cols)"""
    num = GROUP_A_NUM + GROUP_B_NUM + GROUP_D_NUM if level == 1 else GROUP_A_NUM + GROUP_B_NUM + GROUP_C_NUM + GROUP_D_NUM
    cat = GROUP_A_CAT + GROUP_B_CAT
    if version == "v1":
        return num, [], cat
    flags = list(FLAG_SOURCES_L1 if level == 1 else FLAG_SOURCES_L2)
    if level == 2:
        num = num + [RATIO_COL]
    return num, flags, cat


def feature_columns(level, version):
    num, flags, cat = feature_spec(level, version)
    return list(dict.fromkeys(num + flags + cat))


def build_pipeline_v2(model, level, version):
    num, flags, cat = feature_spec(level, version)
    num_pipe = Pipeline([("imputer", GroupMedianImputerAndFilter(num_cols=num, level=level)),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformers = [("num", num_pipe, num + GROUP_A_CAT), ("cat", cat_pipe, cat)]
    if flags:
        transformers.append(("flag", "passthrough", flags))
    prep = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", model)])
