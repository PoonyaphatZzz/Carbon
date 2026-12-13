# v2_test_p4.py — ทดสอบชุด P4 ครั้งเดียว (โมเดลล็อกแล้ว ห้ามปรับหลังเห็นผลนี้)
# เทียบ: โมเดลรุ่น 2 (เทรน 56 เปเปอร์) · โมเดลรุ่น 1 (เทรน 39 เปเปอร์) · baseline ทายค่าเฉลี่ยชุดเทรน
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from config import FEATURES_LEVEL_2, TARGET_COL
from v2_data import load_data

train = load_data()
p4 = load_data("../P4_test_locked.csv")
assert not set(train.doi) & set(p4.doi), "P4 ซ้ำกับชุดเทรน"
y = p4[TARGET_COL].to_numpy(float)


def spearman_within(pred):
    rh, w = [], []
    for _, g in p4.assign(pred=pred).groupby("doi"):
        if len(g) >= 3:
            r, _ = spearmanr(g[TARGET_COL], g["pred"])
            if np.isfinite(r): rh.append(r); w.append(len(g))
    return float(np.average(rh, weights=w)) if rh else np.nan


def metrics(name, pred, q=None):
    m = {"model": name, "R2": r2_score(y, pred), "MAE": mean_absolute_error(y, pred),
         "RMSE": root_mean_squared_error(y, pred), "Spearman_within_paper": spearman_within(pred)}
    if q is not None:
        m["PICP_80"] = float(np.mean(np.abs(y - pred) <= q)); m["interval_halfwidth"] = q
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


rows, preds = [], p4[["sample_id", "doi", "measure_temp", "S_BET", TARGET_COL]].copy()
for lv in (1, 2):
    a = joblib.load(f"../models/v2_level{lv}.joblib")
    p = a["pipeline"].predict(p4[a["input_columns"]]); preds[f"v2_L{lv}"] = p
    rows.append(metrics(f"รุ่น 2 Level {lv} ({a['model_name']})", p, a.get("q_hat_80", a.get("q_hat_80_old_A"))))
for lv in (1, 2):
    a = joblib.load(f"../models_v1/deployed_level{lv}.joblib")
    p = a["pipeline"].predict(p4[FEATURES_LEVEL_2]); preds[f"v1_L{lv}"] = p
    rows.append(metrics(f"รุ่น 1 Level {lv} ({a['model_name']})", p, a.get("q_hat_80", a.get("q_hat_80_old_A"))))
rows.append(metrics("baseline: ค่าเฉลี่ยชุดเทรน", np.full(len(y), train[TARGET_COL].mean())))
res = pd.DataFrame(rows)
preds.to_csv("../results/P4_predictions.csv", index=False)
res.to_csv("../results/P4_final_evaluation.csv", index=False)
per = preds.assign(err=(preds.v2_L2 - preds[TARGET_COL]).abs(), err_v1=(preds.v1_L2 - preds[TARGET_COL]).abs()) \
    .groupby("doi").agg(n=("err", "size"), y_mean=(TARGET_COL, "mean"), MAE_v2_L2=("err", "mean"), MAE_v1_L2=("err_v1", "mean")).round(3)
per.to_csv("../results/P4_per_paper.csv")
print(f"P4: {p4.doi.nunique()} เปเปอร์, {len(p4)} แถว"); print(res.to_string(index=False)); print(per.to_string())
