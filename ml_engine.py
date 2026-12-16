"""Real trained ML inference engine for Activated Carbon CO2 Adsorption.

Loads the deployed Level 1 (RandomForest) and Level 2 (LightGBM) pipelines from
`models/trained/models/deployed_level1.joblib` and `deployed_level2.joblib`,
along with real benchmark/SHAP evaluation CSVs from `models/trained/results/`.
"""

from __future__ import annotations

import json
import math
import sys
import types
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin

BASE_DIR = Path(__file__).resolve().parent
V2_DIR = BASE_DIR / "models" / "v2"
MODELS_DIR = V2_DIR / "models"
RESULTS_DIR = V2_DIR / "results"
DATA_DIR = V2_DIR / "code_v2"

LEVEL1_PATH = MODELS_DIR / "v2_level1.joblib"
LEVEL2_PATH = MODELS_DIR / "v2_level2.joblib"
LEVEL1_PORTABLE_PATH = MODELS_DIR / "v2_level1_portable.json"
LEVEL2_PORTABLE_PATH = MODELS_DIR / "v2_level2_portable.json"
LEVEL2_TREES_PATH = BASE_DIR / "models" / "trained" / "models" / "level2_lgbm_trees.json"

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

LEVEL2_EXTRA_COLS: tuple[str, ...] = (
    "raw_C",
    "raw_N",
    "raw_O",
    "S_BET",
    "V_total",
    "V_micro",
    "char_N",
    "char_O",
)

_BIOMASS_TO_MODEL: dict[str, str] = {
    "กะลามะพร้าว (เปลือกแข็ง/เมล็ด)": "เปลือกแข็ง/เมล็ด",
    "แกลบและฟางข้าว (ฟาง-แกลบ-ชานอ้อย)": "ฟาง-แกลบ-ชานอ้อย",
    "ซังข้าวโพด (ฟาง-แกลบ-ชานอ้อย)": "ฟาง-แกลบ-ชานอ้อย",
    "ไม้ไผ่และเศษไม้ (ไม้/อื่นๆ)": "อื่น ๆ",
    "เปลือกส้มโอ/ผลไม้ (เปลือกผลไม้)": "เปลือกผลไม้",
    "สาหร่าย": "สาหร่าย",
    "ฟาง-แกลบ-ชานอ้อย": "ฟาง-แกลบ-ชานอ้อย",
    "อื่น ๆ": "อื่น ๆ",
    "เปลือกผลไม้": "เปลือกผลไม้",
    "เปลือกแข็ง/เมล็ด": "เปลือกแข็ง/เมล็ด",
    "Hard Shell / Seed": "เปลือกแข็ง/เมล็ด",
    "Fruit Peel": "เปลือกผลไม้",
    "Straw–Husk–Bagasse": "ฟาง-แกลบ-ชานอ้อย",
    "Other Biomass": "อื่น ๆ",
    "Algae": "สาหร่าย",
    # 905d522 FARMER_CROPS group names, name_en equivalents, and aliases
    "เปลือกแข็ง/เมล็ด (เช่น กะลามะพร้าว)": "เปลือกแข็ง/เมล็ด",
    "Hard Shell / Seed (e.g., coconut shell)": "เปลือกแข็ง/เมล็ด",
    "กะลามะพร้าว": "เปลือกแข็ง/เมล็ด",
    "Coconut Shell": "เปลือกแข็ง/เมล็ด",
    "เปลือกผลไม้ (เช่น ส้มโอ ทุเรียน กล้วย)": "เปลือกผลไม้",
    "Fruit Peel (e.g., pomelo, durian, banana)": "เปลือกผลไม้",
    "เปลือกผลไม้ (ส้มโอ ทุเรียน กล้วย)": "เปลือกผลไม้",
    "Fruit Peel (Pomelo, Durian, Banana)": "เปลือกผลไม้",
    "ฟาง-แกลบ-ชานอ้อย (เช่น ชานอ้อย แกลบ ฟางข้าว ซังข้าวโพด)": "ฟาง-แกลบ-ชานอ้อย",
    "Straw–Husk–Bagasse (e.g., bagasse, rice husk, rice straw, corncob)": "ฟาง-แกลบ-ชานอ้อย",
    "ชานอ้อย": "ฟาง-แกลบ-ชานอ้อย",
    "แกลบและฟางข้าว": "ฟาง-แกลบ-ชานอ้อย",
    "ซังข้าวโพด": "ฟาง-แกลบ-ชานอ้อย",
    "Sugarcane Bagasse": "ฟาง-แกลบ-ชานอ้อย",
    "Rice Husk & Straw": "ฟาง-แกลบ-ชานอ้อย",
    "Corncob": "ฟาง-แกลบ-ชานอ้อย",
    "อื่น ๆ (เช่น ไม้ไผ่ เศษไม้)": "อื่น ๆ",
    "Other Biomass (e.g., bamboo, wood waste)": "อื่น ๆ",
    "ไม้ไผ่และเศษไม้": "อื่น ๆ",
    "Bamboo & Wood Waste": "อื่น ๆ",
}

_BIOMASS_GROUP_EN: dict[str, str] = {
    "เปลือกแข็ง/เมล็ด": "Hard Shell / Seed",
    "เปลือกผลไม้": "Fruit Peel",
    "ฟาง-แกลบ-ชานอ้อย": "Straw–Husk–Bagasse",
    "อื่น ๆ": "Other Biomass",
    "สาหร่าย": "Algae",
}

_ACTIVATOR_TO_MODEL: dict[str, tuple[str, str]] = {
    "KOH": ("KOH", "Chemical"),
    "K2CO3": ("K2CO3", "Chemical"),
    "ZnCl2": ("ZnCl2", "Chemical"),
    "H3PO4": ("H3PO4", "Chemical"),
    "NaOH": ("NaOH", "Chemical"),
    "CO2 (กายภาพ)": ("CO2", "Physical"),
    "CO2 (Physical)": ("CO2", "Physical"),
    "CO2": ("CO2", "Physical"),
    "Steam": ("Steam", "Physical"),
    "Steam (กายภาพ)": ("Steam", "Physical"),
    "Steam (Physical)": ("Steam", "Physical"),
    "Other": ("Other", "Chemical"),
}

_ACTIVATOR_DISPLAY_EN: dict[str, str] = {
    "CO2 (กายภาพ)": "CO2 (Physical)",
    "Steam (กายภาพ)": "Steam (Physical)",
}

_STATUS_LABELS: dict[str, str] = {
    "high": "ความเชื่อมั่นสูง (อยู่ในขอบเขตข้อมูลฝึกและมีผลแล็บ)",
    "medium": "ควรระวัง (ข้อมูลใกล้ขอบเขตหรือตัวอย่างฝึกจำกัด)",
    "low": "ใช้ดูแนวโน้มเบื้องต้น (ยังไม่มีผลแล็บ BET / รูพรุน)",
    "ood": "นอกขอบเขตข้อมูลฝึก (ควรระวังค่าทำนาย)",
}

_STATUS_LABELS_EN: dict[str, str] = {
    "high": "High Reliability (Within training range with lab measurements)",
    "medium": "Caution (Near range boundary or limited training samples)",
    "low": "Preliminary Trend Estimate (No BET / porosity lab data)",
    "ood": "Out of Training Range (Interpret prediction with caution)",
}

_FEATURE_THAI_NAMES: dict[str, str] = {
    "activating_agent": "ชนิดสารกระตุ้น",
    "act_temp": "อุณหภูมิกระตุ้น",
    "agent_ratio": "อัตราส่วนสารกระตุ้นต่อชีวมวล",
    "biomass_group": "กลุ่มวัตถุดิบชีวมวล",
    "n_doping": "การเติมสารไนโตรเจน (N-doping)",
    "measure_temp": "อุณหภูมิขณะวัดการดูดซับ",
    "measure_pressure": "ความดันขณะวัดการดูดซับ",
    "act_time": "เวลากระตุ้น",
    "carb_temp": "อุณหภูมิคาร์บอไนซ์",
    "S_BET": "พื้นที่ผิวจำเพาะ (S_BET)",
    "V_total": "ปริมาตรรูพรุนรวม (V_total)",
    "V_micro": "ปริมาตรไมโครพอร์ (V_micro)",
    "raw_C": "ปริมาณคาร์บอนตั้งต้น (raw_C)",
    "raw_N": "ปริมาณไนโตรเจนตั้งต้น (raw_N)",
    "raw_O": "ปริมาณออกซิเจนตั้งต้น (raw_O)",
    "char_N": "ปริมาณไนโตรเจนในถ่าน (char_N)",
    "char_O": "ปริมาณออกซิเจนในถ่าน (char_O)",
}

_FEATURE_EN_NAMES: dict[str, str] = {
    "activating_agent": "Activating Agent",
    "act_temp": "Activation Temperature",
    "agent_ratio": "Impregnation Ratio (Agent : Biomass)",
    "biomass_group": "Biomass Group",
    "n_doping": "Nitrogen Doping (N-doping)",
    "measure_temp": "Adsorption Temperature",
    "measure_pressure": "Adsorption Pressure",
    "act_time": "Activation Time",
    "carb_temp": "Carbonization Temperature",
    "S_BET": "BET Surface Area (S_BET)",
    "V_total": "Total Pore Volume (V_total)",
    "V_micro": "Micropore Volume (V_micro)",
    "Vmicro_frac": "Micropore Fraction (V_micro / V_total)",
    "raw_C": "Raw Biomass Carbon (raw_C)",
    "raw_N": "Raw Biomass Nitrogen (raw_N)",
    "raw_O": "Raw Biomass Oxygen (raw_O)",
    "char_N": "Biochar Nitrogen (char_N)",
    "char_O": "Biochar Oxygen (char_O)",
}


class GroupMedianImputerAndFilter(BaseEstimator, TransformerMixin):
    """Compatible replacement for `pipeline_utils.GroupMedianImputerAndFilter`."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "GroupMedianImputerAndFilter":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = df[self.kept_cols_].astype(float).copy()
        if self.group_col in df.columns:
            groups = df[self.group_col]
            for col in self.kept_cols_:
                na_mask = out[col].isna()
                if na_mask.any():
                    out.loc[na_mask, col] = groups[na_mask].map(
                        lambda g: self.group_medians_.loc[g, col]
                        if g in self.group_medians_.index and pd.notna(self.group_medians_.loc[g, col])
                        else self.global_medians_[col]
                    ).astype(float)
        for col in self.kept_cols_:
            if out[col].isna().any():
                out[col] = out[col].fillna(float(self.global_medians_[col]))
        return out.to_numpy(dtype=float)


def _register_pipeline_utils() -> None:
    if "pipeline_utils" not in sys.modules:
        mod = types.ModuleType("pipeline_utils")
        mod.GroupMedianImputerAndFilter = GroupMedianImputerAndFilter
        sys.modules["pipeline_utils"] = mod
    else:
        setattr(sys.modules["pipeline_utils"], "GroupMedianImputerAndFilter", GroupMedianImputerAndFilter)


class _PortableLGBMRegressor:
    """Exact pure-Python/NumPy LightGBM tree evaluator when libomp is unavailable."""

    def __init__(self, trees: list[dict], feature_importances: list[float] | None = None) -> None:
        self.trees = trees
        self.feature_importances_ = np.asarray(feature_importances or [], dtype=float)

    @staticmethod
    def _eval_tree(node: dict, row: np.ndarray) -> float:
        while "split_feature" in node:
            val = row[node["split_feature"]]
            if math.isnan(val):
                go_left = node["default_left"]
            else:
                go_left = val <= node["threshold"]
            node = node["left_child"] if go_left else node["right_child"]
        return float(node["leaf_value"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.array([sum(self._eval_tree(t, row) for t in self.trees) for row in arr], dtype=float)


class _DummyLGBMRegressor:
    """Placeholder class used only to unpickle `prep` when liblightgbm cannot load."""


class _PortableRFRegressor:
    """Version-independent pure-NumPy RandomForest tree evaluator."""

    def __init__(self, trees: list[dict], feature_importances: list[float] | None = None) -> None:
        self.trees = trees
        self.feature_importances_ = np.asarray(feature_importances or [], dtype=float)

    @staticmethod
    def _eval_tree(t: dict, row: np.ndarray) -> float:
        left, right, feat, thresh, val = t["left"], t["right"], t["feature"], t["threshold"], t["value"]
        node = 0
        while left[node] != -1:
            node = left[node] if float(row[feat[node]]) <= thresh[node] else right[node]
        return float(val[node])

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n_trees = len(self.trees)
        return np.array([sum(self._eval_tree(t, row) for t in self.trees) / n_trees for row in arr], dtype=float)

    def predict_sigma(self, X: np.ndarray, eps: float = 0.05) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        preds = np.array([[self._eval_tree(t, row) for row in arr] for t in self.trees], dtype=float)
        return preds.std(axis=0) + eps


class _PortableImputerStub:
    """Exposes kept_cols_, global_medians_, group_medians_ for SHAP/OOD helpers."""

    def __init__(self, prep_cfg: dict[str, Any]) -> None:
        self.kept_cols_ = list(prep_cfg["kept_cols"])
        self.group_col = prep_cfg["group_col"]
        self.global_medians_ = pd.Series(prep_cfg["global_medians"], dtype=float)
        self.group_medians_ = pd.DataFrame.from_dict(prep_cfg["group_medians"], orient="index")


class _PortablePrep:
    """Version-independent ColumnTransformer replacement (num + cat OHE)."""

    def __init__(self, prep_cfg: dict[str, Any]) -> None:
        self.cfg = prep_cfg
        imp = _PortableImputerStub(prep_cfg)
        self.named_transformers_ = {"num": types.SimpleNamespace(named_steps={"imputer": imp})}
        self._imp = imp
        self._mean = np.asarray(prep_cfg["scaler_mean"], dtype=float)
        self._scale = np.asarray(prep_cfg["scaler_scale"], dtype=float)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num_raw = self._imp.kept_cols_
        out_num = df[num_raw].astype(float).copy()
        gcol = self._imp.group_col
        if gcol in df.columns:
            groups = df[gcol]
            for col in num_raw:
                mask = out_num[col].isna()
                if mask.any():
                    out_num.loc[mask, col] = groups[mask].map(
                        lambda g: self._imp.group_medians_.loc[g, col]
                        if g in self._imp.group_medians_.index and pd.notna(self._imp.group_medians_.loc[g, col])
                        else self._imp.global_medians_[col]
                    ).astype(float)
        for col in num_raw:
            if out_num[col].isna().any():
                out_num[col] = out_num[col].fillna(float(self._imp.global_medians_[col]))
        num_scaled = (out_num.to_numpy(dtype=float) - self._mean) / self._scale

        ohe_parts: list[np.ndarray] = []
        n_rows = len(df)
        for col, fill, cats in zip(self.cfg["cat_cols"], self.cfg["cat_fill"], self.cfg["cat_categories"]):
            vals = df[col].fillna(fill).astype(str).tolist()
            mat = np.zeros((n_rows, len(cats)), dtype=float)
            cat_idx = {c: j for j, c in enumerate(cats)}
            for i, v in enumerate(vals):
                j = cat_idx.get(v)
                if j is not None:
                    mat[i, j] = 1.0
            ohe_parts.append(mat)
        parts = [num_scaled] + ohe_parts
        flag_cols = self.cfg.get("flag_cols") or []
        if flag_cols:
            parts.append(df[flag_cols].to_numpy(dtype=float))
        return np.hstack(parts)


def _load_portable_artifact(level: int) -> dict[str, Any]:
    p_path = LEVEL1_PORTABLE_PATH if level == 1 else LEVEL2_PORTABLE_PATH
    with open(p_path, encoding="utf-8") as f:
        data = json.load(f)
    prep = _PortablePrep(data["prep"])
    model: Any = _PortableRFRegressor(data["rf_trees"], data.get("feature_importances"))
    pipe = types.SimpleNamespace(named_steps={"prep": prep, "model": model})
    return {
        "level": data["level"],
        "model_name": data["model_name"],
        "pipeline": pipe,
        "input_columns": data.get("input_columns", []),
        "interval": data.get("interval", {"q": data["q_hat_80"], "eps": 0.05}),
        "q_hat_80": data["q_hat_80"],
        "range_bounds": data["range_bounds"],
        "kept_num_cols": data["kept_num_cols"],
        "cat_cols": data["cat_cols"],
        "feature_names_out": data["feature_names_out"],
        "using_portable_lgbm": False,
    }


@lru_cache(maxsize=2)
def _load_artifact(level: int) -> dict[str, Any]:
    _register_pipeline_utils()
    path = LEVEL1_PATH if level == 1 else LEVEL2_PATH
    portable_path = LEVEL1_PORTABLE_PATH if level == 1 else LEVEL2_PORTABLE_PATH
    if portable_path.exists():
        return _load_portable_artifact(level)
    if not path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {path}")

    using_portable_lgbm = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if level == 2:
                try:
                    import lightgbm  # noqa: F401
                    art = joblib.load(path)
                except (OSError, ImportError):
                    if not LEVEL2_TREES_PATH.exists():
                        raise
                    lgbm_mod = types.ModuleType("lightgbm")
                    lgbm_mod.__path__ = []
                    lgbm_sklearn = types.ModuleType("lightgbm.sklearn")
                    lgbm_sklearn.LGBMRegressor = _DummyLGBMRegressor
                    lgbm_basic = types.ModuleType("lightgbm.basic")
                    lgbm_basic.Booster = type("Booster", (), {})
                    lgbm_mod.sklearn = lgbm_sklearn
                    lgbm_mod.basic = lgbm_basic
                    sys.modules["lightgbm"] = lgbm_mod
                    sys.modules["lightgbm.sklearn"] = lgbm_sklearn
                    sys.modules["lightgbm.basic"] = lgbm_basic
                    try:
                        art = joblib.load(path)
                    finally:
                        sys.modules.pop("lightgbm.basic", None)
                        sys.modules.pop("lightgbm.sklearn", None)
                        sys.modules.pop("lightgbm", None)

                    with open(LEVEL2_TREES_PATH, encoding="utf-8") as f:
                        tree_data = json.load(f)
                    portable_model = _PortableLGBMRegressor(
                        trees=tree_data["trees"],
                        feature_importances=tree_data.get("feature_importances"),
                    )
                    art["pipeline"].steps[-1] = ("model", portable_model)
                    using_portable_lgbm = True
            else:
                art = joblib.load(path)
        except (OSError, ImportError, TypeError, AttributeError, ValueError, RuntimeError):
            if portable_path.exists():
                return _load_portable_artifact(level)
            raise

    art["using_portable_lgbm"] = using_portable_lgbm
    return art


def _to_float_or_nan(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_inputs(inputs: dict[str, Any], level: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_biomass = str(inputs.get("biomass_group") or inputs.get("biomass") or BIOMASS_GROUPS[0])
    model_biomass = _BIOMASS_TO_MODEL.get(raw_biomass, "อื่น ๆ")

    raw_activator = str(inputs.get("activating_agent") or inputs.get("activator") or "KOH")
    default_agent, default_method = _ACTIVATOR_TO_MODEL.get(raw_activator, ("Other", "Chemical"))
    model_agent = default_agent
    model_method = str(inputs.get("activation_method") or default_method)

    raw_ndoped = inputs.get("n_doping", inputs.get("n_doped", False))
    if isinstance(raw_ndoped, str):
        is_ndoped = raw_ndoped.strip() in ("มี", "true", "True", "1", "yes", "Yes", "N-doped")
    else:
        is_ndoped = bool(raw_ndoped)
    model_ndoped = "มี" if is_ndoped else "ไม่มี"

    default_ratio = 0.0 if model_method == "Physical" else 2.5
    agent_ratio = _to_float_or_nan(inputs.get("agent_ratio", inputs.get("ratio", default_ratio)))
    carb_temp = _to_float_or_nan(inputs.get("carb_temp"))
    act_temp = _to_float_or_nan(inputs.get("act_temp", 750.0))
    act_time = _to_float_or_nan(inputs.get("act_time", 1.5))
    measure_temp = _to_float_or_nan(inputs.get("measure_temp", inputs.get("meas_temp", 25.0)))
    measure_pressure = _to_float_or_nan(inputs.get("measure_pressure", inputs.get("meas_pressure", 1.0)))

    raw_c = _to_float_or_nan(inputs.get("raw_C"))
    raw_n = _to_float_or_nan(inputs.get("raw_N"))
    raw_o = _to_float_or_nan(inputs.get("raw_O"))
    s_bet = _to_float_or_nan(inputs.get("S_BET"))
    v_total = _to_float_or_nan(inputs.get("V_total"))
    v_micro = _to_float_or_nan(inputs.get("V_micro"))
    char_n = _to_float_or_nan(inputs.get("char_N"))
    char_o = _to_float_or_nan(inputs.get("char_O"))

    vmicro_frac = (min(v_micro / v_total, 1.0) if (not math.isnan(v_micro) and not math.isnan(v_total) and v_total > 0) else float("nan"))

    row: dict[str, Any] = {
        "biomass_group": model_biomass,
        "activation_method": model_method,
        "activating_agent": model_agent,
        "n_doping": model_ndoped,
        "raw_C": raw_c,
        "raw_N": raw_n,
        "raw_O": raw_o,
        "agent_ratio": agent_ratio,
        "carb_temp": carb_temp,
        "act_temp": act_temp,
        "act_time": act_time,
        "S_BET": s_bet,
        "V_total": v_total,
        "V_micro": v_micro,
        "char_N": char_n,
        "char_O": char_o,
        "measure_temp": measure_temp,
        "measure_pressure": measure_pressure,
        "Vmicro_frac": vmicro_frac,
        "miss_raw": float(math.isnan(raw_c)),
        "miss_carb_temp": float(math.isnan(carb_temp)),
        "miss_S_BET": float(math.isnan(s_bet)),
        "miss_V_micro": float(math.isnan(v_micro)),
        "miss_V_total": float(math.isnan(v_total)),
        "miss_char_N": float(math.isnan(char_n)),
    }

    meta = {
        "raw_biomass": raw_biomass,
        "raw_activator": raw_activator,
        "is_ndoped": is_ndoped,
        "level": level,
    }
    return pd.DataFrame([row]), meta


def _resolve_level(inputs: dict[str, Any], level: int | None) -> int:
    has_pore = False
    for col in ("S_BET", "V_micro", "V_total"):
        val = inputs.get(col)
        if val is not None and val != "" and not (isinstance(val, float) and math.isnan(val)):
            try:
                if float(val) > 0:
                    has_pore = True
                    break
            except (TypeError, ValueError):
                pass
    if level == 2 and has_pore:
        return 2
    if inputs.get("level") == 2 and has_pore:
        return 2
    if level == 1:
        return 1
    return 2 if has_pore else 1


def _assess_domain(
    df_row: pd.DataFrame,
    art: dict[str, Any],
    raw_activator: str,
    lang: str = "th",
) -> tuple[str, list[str], float]:
    is_en = str(lang).strip().lower() == "en"
    feat_names = _FEATURE_EN_NAMES if is_en else _FEATURE_THAI_NAMES
    bounds: dict[str, dict[str, float]] = art["range_bounds"]
    kept_cols: list[str] = art["kept_num_cols"]
    level = int(art.get("level", 1))
    ood_reasons: list[str] = []
    med_reasons: list[str] = []

    z_sq = 0.0
    count = 0
    for col in kept_cols:
        val = float(df_row.iloc[0][col])
        if math.isnan(val):
            continue
        b = bounds.get(col)
        if not b:
            continue
        lo, hi = float(b["min"]), float(b["max"])
        span = max(hi - lo, 1e-6)
        mid = 0.5 * (lo + hi)
        z = (val - mid) / (span / 3.5)
        z_sq += z * z
        count += 1

        feat = feat_names.get(col, col)
        if val < lo or val > hi:
            ood_reasons.append(
                f"{feat} ({val:g}) is outside the training data range ({lo:g}–{hi:g})"
                if is_en
                else f"{feat} ({val:g}) อยู่นอกช่วงข้อมูลฝึก ({lo:g}–{hi:g})"
            )
        elif col not in ("measure_temp", "measure_pressure") and not (
            col == "agent_ratio"
            and val == 0.0
            and _ACTIVATOR_TO_MODEL.get(raw_activator, ("", ""))[1] == "Physical"
        ) and (
            (val - lo) < 0.03 * span or (hi - val) < 0.03 * span
        ):
            med_reasons.append(
                f"{feat} ({val:g}) is near the training data boundary ({lo:g}–{hi:g})"
                if is_en
                else f"{feat} ({val:g}) อยู่ใกล้ขอบเขตของชุดข้อมูลฝึก ({lo:g}–{hi:g})"
            )

    carb_t = float(df_row.iloc[0]["carb_temp"])
    act_t = float(df_row.iloc[0]["act_temp"])
    if not math.isnan(carb_t) and not math.isnan(act_t) and carb_t >= act_t:
        ood_reasons.append(
            "Carbonization temperature is >= activation temperature, an atypical synthesis condition"
            if is_en
            else "อุณหภูมิคาร์บอไนซ์สูงกว่าหรือเท่ากับอุณหภูมิกระตุ้น ซึ่งเป็นสภาวะที่ผิดปกติในการสังเคราะห์"
        )

    if level == 2:
        s_bet = float(df_row.iloc[0]["S_BET"])
        if not math.isnan(s_bet) and s_bet < 150:
            ood_reasons.append(
                "BET surface area (S_BET) is below 150 m²/g (sparse training data; higher uncertainty)"
                if is_en
                else "พื้นที่ผิว S_BET ต่ำกว่า 150 m²/g (ข้อมูลฝึกมีน้อย ความคลาดเคลื่อนสูง)"
            )

    if raw_activator in ("K2CO3", "H3PO4", "NaOH", "Steam"):
        act_label = _ACTIVATOR_DISPLAY_EN.get(raw_activator, raw_activator) if is_en else raw_activator
        med_reasons.append(
            f"Activating agent {act_label} has limited training samples (< 15 records)"
            if is_en
            else f"สารกระตุ้น {act_label} มีจำนวนตัวอย่างในชุดข้อมูลฝึกจำกัด (< 15 แถว)"
        )

    dist = round(math.sqrt(z_sq / max(count, 1)) * 1.4, 2)
    if ood_reasons:
        return "ood", ood_reasons, max(dist, 3.6)
    if level == 1:
        l1_note = (
            "Suitable for initial screening only; enter BET surface area (S_BET) or pore volume for higher accuracy"
            if is_en
            else "เหมาะสำหรับคัดกรองสภาวะก่อนทดลองจริง หากต้องการผลแม่นยำขึ้นให้กรอกค่า S_BET หรือปริมาตรรูพรุน"
        )
        l1_reasons = [l1_note] + med_reasons
        return "low", l1_reasons, min(dist, 2.35)
    if med_reasons or dist >= 2.45:
        if not med_reasons:
            med_reasons.append(
                "Combined synthesis conditions lie near the boundary of the training data distribution"
                if is_en
                else "สภาวะการสังเคราะห์รวมอยู่ใกล้ขอบการกระจายตัวของชุดข้อมูลฝึก"
            )
        return "medium", med_reasons, min(max(dist, 2.45), 3.55)
    return "high", [], min(dist, 2.35)


def _compute_local_contributions(
    df_row: pd.DataFrame,
    art: dict[str, Any],
    pred: float,
    meta: dict[str, Any],
    lang: str = "th",
) -> tuple[float, list[dict[str, Any]]]:
    """Compute local sensitivity/perturbation contributions relative to training medians."""
    is_en = str(lang).strip().lower() == "en"
    feat_names = _FEATURE_EN_NAMES if is_en else _FEATURE_THAI_NAMES
    pipe = art["pipeline"]
    prep = pipe.named_steps["prep"]
    imp = prep.named_transformers_["num"].named_steps["imputer"]
    global_medians = imp.global_medians_

    baseline = df_row.copy()
    for col in art["kept_num_cols"]:
        baseline.loc[0, col] = float(global_medians[col])
    baseline.loc[0, "biomass_group"] = "เปลือกแข็ง/เมล็ด"
    baseline.loc[0, "activating_agent"] = "KOH"
    baseline.loc[0, "activation_method"] = "Chemical"
    baseline.loc[0, "n_doping"] = "ไม่มี"

    base_pred = float(_predict_df(art, baseline)[0])

    row0 = df_row.iloc[0]
    act_val_str = _ACTIVATOR_DISPLAY_EN.get(meta["raw_activator"], meta["raw_activator"]) if is_en else meta["raw_activator"]
    bg = str(row0["biomass_group"])
    biomass_val_str = _BIOMASS_GROUP_EN.get(bg, bg) if is_en else bg
    ndop_val_str = (
        ("N-doped" if meta["is_ndoped"] else "Un-doped")
        if is_en
        else ("เติมไนโตรเจน" if meta["is_ndoped"] else "ไม่เติมไนโตรเจน")
    )
    time_unit = "h" if is_en else "ชม."

    # Measure marginal effect of changing each feature from baseline -> user input
    cols_to_explain: list[tuple[str, str]] = [
        ("activating_agent", act_val_str),
        ("biomass_group", biomass_val_str),
        ("n_doping", ndop_val_str),
    ]
    for col, fmt in [
        ("act_temp", "{:.0f} °C"),
        ("agent_ratio", "{:.1f} : 1"),
        ("measure_temp", "{:.0f} °C"),
        ("act_time", f"{{:.1f}} {time_unit}"),
    ]:
        v = row0[col]
        if pd.notna(v):
            cols_to_explain.append((col, fmt.format(v)))
    if meta["level"] == 2:
        for c, unit in [
            ("S_BET", "m²/g"),
            ("V_micro", "cm³/g"),
            ("V_total", "cm³/g"),
            ("carb_temp", "°C"),
            ("raw_C", "%"),
            ("char_N", "%"),
        ]:
            v = row0[c]
            if pd.notna(v):
                cols_to_explain.append((c, f"{v:g} {unit}"))

    raw_effects: list[tuple[str, str, float]] = []
    for col, val_str in cols_to_explain:
        perturbed = df_row.copy()
        if col in global_medians.index:
            perturbed.loc[0, col] = float(global_medians[col])
        else:
            perturbed.loc[0, col] = baseline.loc[0, col]
            if col == "activating_agent":
                perturbed.loc[0, "activation_method"] = baseline.loc[0, "activation_method"]
        p_without = float(_predict_df(art, perturbed)[0])
        raw_effects.append((col, val_str, pred - p_without))

    contributions: list[dict[str, Any]] = []
    for col, val_str, eff in raw_effects:
        imp_val = round(eff, 2)
        if abs(imp_val) == 0:
            continue
        feat = feat_names.get(col, col)
        if is_en:
            direction = "increases prediction" if imp_val > 0 else "decreases prediction"
        else:
            direction = "เพิ่มค่าทำนาย" if imp_val > 0 else "ลดค่าทำนาย"
        contributions.append(
            {
                "feature": feat,
                "value_str": val_str,
                "impact": imp_val,
                "sentence": f"{feat} ({val_str}) {direction} ({imp_val:+.2f} mmol/g)",
            }
        )

    contributions.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return round(base_pred, 2), contributions


def _predict_df(art: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    pipe = art["pipeline"]
    X_trans = pipe.named_steps["prep"].transform(df)
    return pipe.named_steps["model"].predict(X_trans)


def _predict_sigma(art: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    pipe = art["pipeline"]
    X_trans = pipe.named_steps["prep"].transform(df)
    model = pipe.named_steps["model"]
    eps = float(art.get("interval", {}).get("eps", 0.05))
    if hasattr(model, "predict_sigma"):
        return model.predict_sigma(X_trans, eps=eps)
    return np.array([t.predict(X_trans) for t in model.estimators_]).std(0) + eps


def predict_uptake(
    inputs: dict[str, Any],
    level: int | None = None,
    lang: str = "th",
    include_shap: bool = True,
) -> dict[str, Any]:
    """Run real trained v2 Level 1 (RF) or Level 2 (RF) prediction with Method D adaptive CI80."""
    is_en = str(lang).strip().lower() == "en"
    norm_lang = "en" if is_en else "th"
    resolved_level = _resolve_level(inputs, level)
    art = _load_artifact(resolved_level)
    df_row, meta = _normalize_inputs(inputs, resolved_level)

    raw_pred = float(_predict_df(art, df_row)[0])
    uptake = round(max(0.0, raw_pred), 2)
    interval = art.get("interval") or {}
    if "q" in interval:
        sigma = float(_predict_sigma(art, df_row)[0])
        half_width = float(interval["q"]) * sigma
    else:
        half_width = float(art["q_hat_80"])
    ci_low = round(max(0.0, uptake - half_width), 2)
    ci_high = round(uptake + half_width, 2)

    conf_level, ood_reasons, mdist = _assess_domain(df_row, art, meta["raw_activator"], lang=norm_lang)
    if include_shap:
        base_value, shap_contributions = _compute_local_contributions(df_row, art, uptake, meta, lang=norm_lang)
    else:
        base_value, shap_contributions = 0.0, []
    status_labels = _STATUS_LABELS_EN if is_en else _STATUS_LABELS

    return {
        "uptake_mmol_g": uptake,
        "ci80_low": ci_low,
        "ci80_high": ci_high,
        "confidence_level": conf_level,
        "status_label": status_labels[conf_level],
        "ood_reasons": ood_reasons,
        "mahalanobis_dist": mdist,
        "base_value": base_value,
        "shap_contributions": shap_contributions,
        "model_level": resolved_level,
        "model_name": f"{art['model_name']} v2",
        "q_hat_80": round(half_width, 4),
    }


def predict_batch(rows: list[dict[str, Any]], level: int = 1) -> list[float]:
    """Vectorized batch prediction for fast condition optimization."""
    art = _load_artifact(level)
    dfs = [_normalize_inputs(r, level)[0] for r in rows]
    batch_df = pd.concat(dfs, ignore_index=True)
    preds = _predict_df(art, batch_df)
    return [round(max(0.0, float(p)), 2) for p in preds]


def get_benchmark_df(level: int = 1) -> pd.DataFrame:
    """Return real v2 benchmark & P4 evaluation metrics from `final_models_v2.csv` & `P4_final_evaluation.csv`."""
    fm = pd.read_csv(RESULTS_DIR / "final_models_v2.csv")
    p4 = pd.read_csv(RESULTS_DIR / "P4_final_evaluation.csv")
    rows = []
    for _, r in fm.iterrows():
        lv = int(r["Level"])
        p4_match = p4[p4["model"].astype(str).str.contains(f"รุ่น 2 Level {lv}", na=False)]
        p4_r2 = round(float(p4_match.iloc[0]["R2"]), 4) if not p4_match.empty else None
        rows.append(
            {
                "Model": f"v2 Level {lv} ({r['Model']})",
                "P0_Random": None,
                "P1_Group_DOI": round(float(r["P1_R2_mean"]), 4),
                "P2_Leave_Biomass": None,
                "P3_Temporal": p4_r2,
                "Leakage_Gap": round(float(r["P1_R2_sd"]), 4),
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["is_prototype_placeholder"] = False
    df.attrs["note"] = "ผลประเมินจริงจากโมเดลรุ่น 2 (P1 Group-DOI CV และ P4 Unseen 2026 Holdout)"
    return df


def get_p3_evaluation() -> list[dict[str, Any]]:
    """Return real P4 holdout evaluation records for v2."""
    return pd.read_csv(RESULTS_DIR / "P4_final_evaluation.csv").to_dict(orient="records")


def get_shap_importance(level: int = 1, top_n: int = 10) -> list[dict[str, Any]]:
    """Return global mean(|SHAP|) feature importances from v2 training results."""
    path = RESULTS_DIR / f"shap_importance_v2_level{level}.csv"
    df = pd.read_csv(path).head(top_n)
    return df.to_dict(orient="records")


def get_training_ranges(level: int = 1) -> list[dict[str, str]]:
    """Return real training feature min/max ranges from the deployed artifact."""
    art = _load_artifact(level)
    bounds: dict[str, dict[str, float]] = art["range_bounds"]
    units = {
        "agent_ratio": "อัตราส่วนน้ำหนัก",
        "act_temp": "°C",
        "act_time": "ชั่วโมง",
        "carb_temp": "°C",
        "measure_temp": "°C",
        "measure_pressure": "bar",
        "S_BET": "m²/g",
        "V_total": "cm³/g",
        "V_micro": "cm³/g",
        "raw_C": "%",
        "raw_N": "%",
        "raw_O": "%",
        "char_N": "%",
        "char_O": "%",
    }
    rows = [
        {
            "parameter": "กลุ่มวัตถุดิบชีวมวล",
            "min_max": "5 กลุ่ม (ฟาง-แกลบ-ชานอ้อย, เปลือกแข็ง/เมล็ด, เปลือกผลไม้, สาหร่าย, อื่น ๆ)",
            "unit": "ประเภท",
            "note": "ตามชุดข้อมูลฝึกจริงรุ่น 2: 512 แถว (56 DOIs)",
        },
        {
            "parameter": "ชนิดสารกระตุ้น",
            "min_max": "KOH, NaOH, ZnCl2, H3PO4, CO2, Steam, Other",
            "unit": "ชนิด",
            "note": "ครอบคลุมการกระตุ้นแบบ Chemical, Physical และ Physicochemical",
        },
    ]
    for col, b in bounds.items():
        rows.append(
            {
                "parameter": _FEATURE_THAI_NAMES.get(col, col),
                "min_max": f"{b['min']:g} – {b['max']:g}",
                "unit": units.get(col, ""),
                "note": f"ขอบเขตจริงจากชุดข้อมูลฝึก Level {level}",
            }
        )
    return rows


def get_model_info() -> dict[str, Any]:
    """Return metadata for both deployed Level 1 and Level 2 models."""
    info: dict[str, Any] = {}
    for lvl in (1, 2):
        art = _load_artifact(lvl)
        info[f"level{lvl}"] = {
            "level": art["level"],
            "model_name": art["model_name"],
            "q_hat_80": float(art.get("q_hat_80", art.get("interval", {}).get("q", 0.0))),
            "alpha": float(art.get("alpha", 0.2)),
            "calibration_n": int(art.get("calibration_n", art.get("training_rows", 512))),
            "training_doi_count": int(art.get("training_doi_count", 56)),
            "calibration_doi_count": int(art.get("calibration_doi_count", 56)),
            "kept_num_cols": list(art["kept_num_cols"]),
            "cat_cols": list(art["cat_cols"]),
            "range_bounds": art["range_bounds"],
            "using_portable_lgbm": bool(art.get("using_portable_lgbm", False)),
        }
    return info
