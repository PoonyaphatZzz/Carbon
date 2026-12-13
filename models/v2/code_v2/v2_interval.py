# v2_interval.py — ช่วงทำนาย 80% วิธี D (เลือกจากการทดสอบแยกตามปีใน v2_interval_check.py)
# ครึ่งความกว้าง = q_D × (ส่วนเบี่ยงเบนมาตรฐานของคำทำนายจากต้นไม้ทุกต้นใน RF + EPS)
# q_D = quantile ถ่วงน้ำหนักของ |residual| / σ แบบ out-of-fold แบ่งตามเปเปอร์ โดยทุกเปเปอร์มีน้ำหนักรวมเท่ากัน
import numpy as np
import pandas as pd

EPS = 0.05


def tree_sigma(pipe, X):
    Xt = np.asarray(pipe.named_steps["prep"].transform(X))
    return np.array([t.predict(Xt) for t in pipe.named_steps["model"].estimators_]).std(0) + EPS


def weighted_conformal_q(scores, groups, alpha):
    w = 1 / pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    n = len(scores); lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    o = np.argsort(scores); c = np.cumsum(w[o]) / w.sum()
    return float(scores[o][np.searchsorted(c, lvl)])


def predict_with_interval(artifact, X):
    """artifact = dict จาก v2_level{1,2}.joblib · X ต้องสร้างด้วย v2_data.load_data ก่อน"""
    X = X[artifact["input_columns"]]; pipe = artifact["pipeline"]
    pred = pipe.predict(X); half = artifact["interval"]["q"] * tree_sigma(pipe, X)
    return pred, pred - half, pred + half
