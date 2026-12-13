# v2_final.py — เทรนโมเดลรุ่น 2 ตัวสุดท้ายด้วยข้อมูลทั้งหมด (ทุกเปเปอร์ที่ยืนยันแล้ว ยกเว้น P4)
# เลือกโมเดล + ชุด feature ต่อ Level จากผล P1 (R² เฉลี่ยสูงสุด) เท่านั้น
# ช่วงทำนาย 80%: residual แบบ out-of-fold 5 fold แบ่งตามเปเปอร์ (เหมือนรุ่น 1)
import warnings
import joblib
import numpy as np
import optuna
import pandas as pd
import shap

from config import ALPHA, FINAL_MODEL_SEED, N_TRIALS, TARGET_COL
from pipeline_utils import create_model, grouped_kfold_indices
from v2_data import build_pipeline_v2, feature_columns, feature_spec, load_data
from v2_p1_compare import make_model, tune

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def conformal_q(y, pred, alpha):
    s = np.sort(np.abs(y - pred)); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return (float(s[k - 1]) if k <= n else float("inf")), n, k


df = load_data()
summ = pd.read_csv("../results/p1_summary.csv")
y = df[TARGET_COL].to_numpy(float); groups = df["doi"].astype(str).to_numpy()
rows = []
for level in (1, 2):
    best = summ[summ.Level == level].sort_values("R2_mean", ascending=False).iloc[0]
    name, version = best.Model, best.Features
    cols = list(dict.fromkeys(feature_columns(level, version) + ["biomass_group"]))
    X = df[cols]
    print(f"Level {level}: {name} + features {version} (P1 R² {best.R2_mean:.3f})", flush=True)
    params = tune(X, y, groups, name, level, version, FINAL_MODEL_SEED)
    oof = np.full(len(y), np.nan)
    for tr, va in grouped_kfold_indices(X, y, groups, n_splits=5, seed=FINAL_MODEL_SEED):
        p = build_pipeline_v2(make_model(name, optuna.trial.FixedTrial(params), FINAL_MODEL_SEED, len(tr)), level, version)
        oof[va] = p.fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    q, n_cal, k = conformal_q(y, oof, ALPHA)
    pipe = build_pipeline_v2(make_model(name, optuna.trial.FixedTrial(params), FINAL_MODEL_SEED, len(y)), level, version)
    pipe.set_params(model__n_jobs=-1)
    pipe.fit(X, y)

    Xt = pipe.named_steps["prep"].transform(X); fn = pipe.named_steps["prep"].get_feature_names_out()
    sv = np.asarray(shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt))
    imp = pd.DataFrame(sv, columns=fn).abs().mean().sort_values(ascending=False)
    imp.rename("mean_abs_shap").rename_axis("feature").reset_index().to_csv(f"../results/shap_importance_v2_level{level}.csv", index=False)
    pd.DataFrame(sv, columns=fn).to_csv(f"../results/shap_values_v2_level{level}.csv", index=False)
    pd.DataFrame(Xt, columns=fn).to_csv(f"../results/shap_feature_values_v2_level{level}.csv", index=False)

    num, flags, cat = feature_spec(level, version)
    kept = pipe.named_steps["prep"].named_transformers_["num"].named_steps["imputer"].kept_cols_
    bounds = {c: {"min": float(X[c].min()), "max": float(X[c].max())} for c in kept if X[c].notna().any()}
    joblib.dump({"level": level, "model_name": name, "feature_version": version, "pipeline": pipe,
                 "input_columns": cols, "q_hat_80": q, "alpha": ALPHA,
                 "conformal_method": "grouped 5-fold OOF absolute residual", "calibration_n": n_cal,
                 "training_doi_count": int(len(np.unique(groups))), "training_rows": int(len(y)),
                 "range_bounds": bounds, "params": params,
                 "note": "ต้องสร้าง feature ด้วย v2_data.load_data (ธงค่าหาย + Vmicro_frac) ก่อน predict"},
                f"../models/v2_level{level}.joblib")
    pd.DataFrame({"sample_id": df.sample_id, "doi": df.doi, "y": y, "oof_pred": oof,
                  "lower": oof - q, "upper": oof + q}).to_csv(f"../results/final_oof_v2_level{level}.csv", index=False)
    rows.append({"Level": level, "Model": name, "Features": version, "P1_R2_mean": best.R2_mean,
                 "P1_R2_sd": best.R2_sd, "q_hat_80": round(q, 4), "interval_width": round(2 * q, 4),
                 "OOF_PICP_80": round(float(np.mean(np.abs(y - oof) <= q)), 4),
                 "n_doi": int(len(np.unique(groups))), "n_rows": int(len(y)), "params": str(params),
                 "top5_shap": ", ".join(imp.index[:5])})
out = pd.DataFrame(rows); out.to_csv("../results/final_models_v2.csv", index=False)
print(out.to_string(index=False))
