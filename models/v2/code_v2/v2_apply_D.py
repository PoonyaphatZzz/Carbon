# v2_apply_D.py — ใส่ช่วงทำนายวิธี D ลงโมเดลรุ่น 2 (คำทำนายไม่เปลี่ยน ใช้ pipeline และ params เดิม)
import warnings
import joblib
import numpy as np
import optuna
import pandas as pd

from config import ALPHA, FINAL_MODEL_SEED, TARGET_COL
from pipeline_utils import grouped_kfold_indices
from v2_data import build_pipeline_v2, load_data
from v2_interval import EPS, tree_sigma, weighted_conformal_q
from v2_p1_compare import make_model

warnings.filterwarnings("ignore")
df = load_data(); y = df[TARGET_COL].to_numpy(float); g = df.doi.astype(str).to_numpy()
rows = []
for lv in (1, 2):
    path = f"../models/v2_level{lv}.joblib"; a = joblib.load(path)
    X = df[a["input_columns"]]; oof, sig = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, va in grouped_kfold_indices(X, y, g, n_splits=5, seed=FINAL_MODEL_SEED):
        p = build_pipeline_v2(make_model(a["model_name"], optuna.trial.FixedTrial(a["params"]), FINAL_MODEL_SEED, len(tr)),
                              lv, a["feature_version"]).fit(X.iloc[tr], y[tr])
        oof[va], sig[va] = p.predict(X.iloc[va]), tree_sigma(p, X.iloc[va])
    q = weighted_conformal_q(np.abs(y - oof) / sig, g, ALPHA)
    half = q * sig; cov = np.abs(y - oof) <= half
    a["interval"] = {"method": "D: paper-weighted, RF-tree-sigma normalized, grouped 5-fold OOF", "q": q, "eps": EPS,
                     "alpha": ALPHA, "selected_by": "v2_interval_check.py (by-year split, rule set before run; P4 not used)"}
    a["q_hat_80_old_A"] = a.pop("q_hat_80", None)
    a["note"] = "ใช้ v2_interval.predict_with_interval(artifact, X) เพื่อได้ค่าทำนาย + ช่วง 80% · X สร้างด้วย v2_data.load_data"
    joblib.dump(a, path)
    pd.DataFrame({"sample_id": df.sample_id, "doi": df.doi, "y": y, "oof_pred": oof, "lower": oof - half,
                  "upper": oof + half}).to_csv(f"../results/final_oof_v2_level{lv}_D.csv", index=False)
    rows.append({"Level": lv, "q_D": round(q, 4), "OOF_PICP_rows": round(cov.mean(), 3),
                 "OOF_PICP_paper_avg": round(pd.Series(cov).groupby(g).mean().mean(), 3),
                 "halfwidth_mean": round(half.mean(), 3), "halfwidth_p10": round(np.percentile(half, 10), 3),
                 "halfwidth_p90": round(np.percentile(half, 90), 3), "old_A_halfwidth": round(a["q_hat_80_old_A"], 3)})
out = pd.DataFrame(rows); out.to_csv("../results/interval_D_final.csv", index=False); print(out.to_string(index=False))
