# pipeline_utils.py
import numpy as np
import optuna
try:
    from catboost import CatBoostRegressor
except ImportError:  # catboost has no wheel for this Python; not used by RF/LightGBM
    CatBoostRegressor = None
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from config import (
    GROUP_A_CAT,
    GROUP_A_NUM,
    GROUP_B_CAT,
    GROUP_B_NUM,
    GROUP_C_NUM,
    GROUP_D_NUM,
)


# Transformer นี้เรียนรู้กติกาจากชุดฝึกของ fold ปัจจุบัน แล้วใช้กติกาเดิมกับ validation/test
# การวางไว้ใน Pipeline ช่วยไม่ให้ข้อมูลทดสอบถูกนำไปคำนวณค่าทดแทนหรือเลือกคอลัมน์
class GroupMedianImputerAndFilter(BaseEstimator, TransformerMixin):
    """
    ทำตามหัวข้อ 6.4 ภายในชุดฝึก (Training fold) ของแต่ละรอบเท่านั้น:
    1) ตัดตัวแปรที่ขาด > 30% ออกจากแบบจำลองระดับที่ 1
    2) เติมค่าว่างด้วยค่ามัธยฐานของกลุ่มชีวมวลเดียวกัน (biomass_group)
    """

    def __init__(self, num_cols, group_col="biomass_group", level=1):
        # เก็บรายชื่อตัวแปร คอลัมน์กลุ่มที่ใช้หา median และระดับ feature; ยังไม่คำนวณสถิติ
        self.num_cols = num_cols
        self.group_col = group_col
        self.level = level

    def fit(self, X, y=None):
        # fit เรียนรู้คอลัมน์ที่จะเก็บและค่า median จาก X ซึ่งเป็นชุดฝึกของรอบนี้
        X_df = X.copy()
        if self.level == 1:
            # ตัดตัวแปรที่ข้อมูลหายเกิน 30% ออกจากระดับที่ 1
            self.kept_cols_ = [
                c for c in self.num_cols if X_df[c].isna().mean() <= 0.30
            ]
        else:
            self.kept_cols_ = list(self.num_cols)

        # Median รวมเป็นค่าทดแทนสำรอง เมื่อกลุ่มนั้นไม่มีค่าพอคำนวณ median ได้
        self.global_medians_ = X_df[self.kept_cols_].median().fillna(0.0)
        self.group_medians_ = X_df.groupby(self.group_col)[self.kept_cols_].median()
        return self

    def transform(self, X):
        # เติม missing ด้วย median ของ biomass_group; ถ้าเป็นกลุ่มใหม่ให้ใช้ median รวม
        X_df = X.copy()
        out = X_df[self.kept_cols_].copy()
        for grp, idx in X_df.groupby(self.group_col).groups.items():
            if grp in self.group_medians_.index:
                fill_vals = self.group_medians_.loc[grp].fillna(self.global_medians_)
            else:
                fill_vals = self.global_medians_
            out.loc[idx] = out.loc[idx].fillna(fill_vals)
        return out.fillna(self.global_medians_).values

    def get_feature_names_out(self, input_features=None):
        return np.array(self.kept_cols_)


# รวมการเตรียมข้อมูลและโมเดลเป็นลำดับเดียว เพื่อให้แต่ละ fold เรียนรู้ preprocessing จากชุดฝึกเท่านั้น
def build_pipeline(model, level=1):
    """รวมขั้นตอนเตรียมข้อมูลและโมเดลไว้ใน Pipeline เดียวกัน (หัวข้อ 6.6)"""
    num_cols = (
        (GROUP_A_NUM + GROUP_B_NUM + GROUP_D_NUM)
        if level == 1
        else (GROUP_A_NUM + GROUP_B_NUM + GROUP_C_NUM + GROUP_D_NUM)
    )
    cat_cols = GROUP_A_CAT + GROUP_B_CAT

    # ตัวเลข: เติม missing ตามกลุ่มก่อน แล้วปรับสเกลให้โมเดลที่ไวต่อหน่วยทำงานได้เหมาะสม
    num_pipe = Pipeline([
        ("imputer", GroupMedianImputerAndFilter(num_cols=num_cols, level=level)),
        ("scaler", StandardScaler()),
    ])
    # หมวดหมู่: เติมด้วยค่าที่พบบ่อย แล้วแปลงเป็นคอลัมน์ 0/1; หมวดหมู่ใหม่ไม่ทำให้ predict ล้ม
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols + GROUP_A_CAT),
            ("cat", cat_pipe, cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


# สร้างโมเดลตามชื่อ; ถ้ามี trial จะใช้ Optuna เสนอพารามิเตอร์ มิฉะนั้นใช้ค่าตั้งต้น
def create_model(model_name, trial=None, seed=42, n_train=100):
    """สร้างโมเดลทั้ง 7 ชนิด และกำหนดช่วงค้นหา Optuna ตามตารางที่ 5"""
    # Ridge: regression เชิงเส้นที่ alpha คุมความแรงของการลดความซับซ้อน
    if model_name == "Ridge":
        alpha = trial.suggest_float("alpha", 1e-3, 1e3, log=True) if trial else 1.0
        return Ridge(alpha=alpha, random_state=seed)

    # SVR: ใช้ RBF; C, gamma และ epsilon คุมความซับซ้อน ความโค้ง และค่าคลาดที่ยอมได้
    elif model_name == "SVR":
        C = trial.suggest_float("C", 0.1, 100.0, log=True) if trial else 1.0
        gamma = trial.suggest_float("gamma", 1e-4, 1.0, log=True) if trial else "scale"
        epsilon = trial.suggest_float("epsilon", 0.01, 0.5) if trial else 0.1
        return SVR(kernel="rbf", C=C, gamma=gamma, epsilon=epsilon)

    # Random Forest: รวมต้นไม้หลายต้น; depth และ min_samples_leaf ช่วยจำกัดการจำข้อมูลฝึก
    elif model_name == "RF":
        n_est = trial.suggest_int("n_estimators", 100, 500) if trial else 200
        depth = trial.suggest_int("max_depth", 3, 15) if trial else 10
        leaf = trial.suggest_int("min_samples_leaf", 2, 10) if trial else 2
        return RandomForestRegressor(
            n_estimators=n_est,
            max_depth=depth,
            min_samples_leaf=leaf,
            random_state=seed,
            n_jobs=-1,
        )

    # XGBoost: boosting ที่เพิ่มต้นไม้ทีละรอบเพื่อช่วยแก้ข้อผิดพลาดจากรอบก่อน
    elif model_name == "XGBoost":
        lr = trial.suggest_float("learning_rate", 0.01, 0.2, log=True) if trial else 0.05
        depth = trial.suggest_int("max_depth", 3, 8) if trial else 5
        n_est = trial.suggest_int("n_estimators", 100, 500) if trial else 200
        reg = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True) if trial else 1.0
        return XGBRegressor(
            learning_rate=lr,
            max_depth=depth,
            n_estimators=n_est,
            reg_lambda=reg,
            random_state=seed,
            n_jobs=-1,
        )

    # LightGBM: gradient boosting สำหรับข้อมูลตาราง โดยค้นหาค่าพารามิเตอร์ในช่วงที่กำหนด
    elif model_name == "LightGBM":
        lr = trial.suggest_float("learning_rate", 0.01, 0.2, log=True) if trial else 0.05
        depth = trial.suggest_int("max_depth", 3, 8) if trial else 5
        n_est = trial.suggest_int("n_estimators", 100, 500) if trial else 200
        reg = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True) if trial else 1.0
        return LGBMRegressor(
            learning_rate=lr,
            max_depth=depth,
            n_estimators=n_est,
            reg_lambda=reg,
            random_state=seed,
            verbose=-1,
        )

    # CatBoost: gradient boosting ที่มี regularization; ใช้ชื่อพารามิเตอร์ตาม API ของไลบรารีนี้
    elif model_name == "CatBoost":
        lr = trial.suggest_float("learning_rate", 0.01, 0.2, log=True) if trial else 0.05
        depth = trial.suggest_int("max_depth", 3, 8) if trial else 5
        n_est = trial.suggest_int("n_estimators", 100, 500) if trial else 200
        reg = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True) if trial else 3.0
        return CatBoostRegressor(
            learning_rate=lr,
            depth=depth,
            iterations=n_est,
            l2_leaf_reg=reg,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )

    # MLP: neural network; hidden_layer_sizes กำหนดชั้น/หน่วย และ early stopping ช่วยหยุดเมื่อไม่ดีขึ้น
    elif model_name == "MLP":
        layer_key = (
            trial.suggest_categorical("hidden_layer_sizes", ["32", "64", "64_32"])
            if trial
            else "64_32"
        )
        layers = {"32": (32,), "64": (64,), "64_32": (64, 32)}[layer_key]
        alpha = trial.suggest_float("alpha", 1e-4, 1e-1, log=True) if trial else 1e-3
        lr = trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True) if trial else 1e-3
        return MLPRegressor(
            hidden_layer_sizes=layers,
            alpha=alpha,
            learning_rate_init=lr,
            early_stopping=(n_train >= 30),
            max_iter=500,
            random_state=seed,
        )


# สร้างดัชนีแบ่ง train/validation โดย DOI ทั้งบทความอยู่ fold เดียวกัน ป้องกันบทความเดียวกันรั่วข้ามชุด
def grouped_kfold_indices(X, y, groups, n_splits=5, seed=42):
    """Shuffled, deterministic GroupKFold balanced by sample count; never splits a DOI."""
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(f"ต้องมี DOI อย่างน้อย {n_splits} กลุ่ม แต่พบเพียง {len(unique_groups)} กลุ่ม")
    # สุ่มลำดับ DOI แล้วจัดกลุ่มใหญ่ลง fold ที่มีจำนวนแถวน้อยที่สุด เพื่อให้ขนาด fold ใกล้กัน
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    sizes = {g: int(np.sum(groups == g)) for g in unique_groups}
    order = sorted(shuffled, key=lambda g: sizes[g], reverse=True)
    fold_groups = [[] for _ in range(n_splits)]
    fold_sizes = np.zeros(n_splits, dtype=int)
    for group in order:
        candidates = np.flatnonzero(fold_sizes == fold_sizes.min())
        fold = int(rng.choice(candidates))
        fold_groups[fold].append(group)
        fold_sizes[fold] += sizes[group]
    all_idx = np.arange(len(groups))
    for held_groups in fold_groups:
        test_mask = np.isin(groups, held_groups)
        yield all_idx[~test_mask], all_idx[test_mask]


# ค้นหาพารามิเตอร์ด้วย inner Group CV ภายใน training partition เท่านั้น โดยพยายามลด MAE
def tune_with_optuna(X_train, y_train, groups_train, model_name, level, seed, n_trials):
    """Nested inner grouped CV; tuning is restricted to the supplied training partition."""
    groups_train = np.asarray(groups_train)
    n_groups = len(np.unique(groups_train))
    n_splits = min(3, n_groups)
    if n_splits < 2:
        raise ValueError(
            "Nested CV ต้องมี DOI ในชุดฝึกอย่างน้อย 2 บทความ; "
            f"พบ {n_groups} บทความ จึงไม่สามารถปรับ Optuna แบบ Group CV ได้"
        )
    inner_splits = list(grouped_kfold_indices(
        X_train, y_train, groups_train, n_splits=n_splits, seed=seed
    ))

    # หนึ่ง trial ใช้พารามิเตอร์ชุดเดียวกันกับทุก inner fold แล้วเฉลี่ย MAE เป็นคะแนน trial
    def objective(trial):
        maes = []
        for in_tr, in_va in inner_splits:
            model = create_model(model_name, trial=trial, seed=seed, n_train=len(in_tr))
            pipe = build_pipeline(model, level=level)
            pipe.fit(X_train.iloc[in_tr], np.asarray(y_train)[in_tr])
            pred = pipe.predict(X_train.iloc[in_va])
            maes.append(mean_absolute_error(np.asarray(y_train)[in_va], pred))
        return float(np.mean(maes))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
