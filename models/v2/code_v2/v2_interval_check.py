# v2_interval_check.py — ทดสอบวิธีคำนวณช่วงทำนาย 80% แบบแยกตามปี (ไม่ใช้ P4)
# เทรน + คำนวณช่วงจากเปเปอร์ ≤2024 (44 เปเปอร์) → วัดว่าช่วงครอบค่าจริงของเปเปอร์ 2025–26 (12 เปเปอร์) ได้กี่ %
# กติกาเลือก (ตั้งไว้ก่อนรัน): วิธีที่ครอบได้ ≥75% และใกล้ 80% ที่สุด (เฉลี่ย 5 seed)
#   ถ้าไม่มีวิธีไหนถึง 75% เลือกวิธีที่ครอบได้มากที่สุด · ต่างกันไม่เกิน 2 จุด → เลือกช่วงที่แคบกว่า
import warnings
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed

from config import ALPHA, SEEDS, TARGET_COL
from pipeline_utils import grouped_kfold_indices
from v2_data import build_pipeline_v2, feature_columns, load_data
from v2_p1_compare import make_model, tune

warnings.filterwarnings("ignore")
EPS = 0.05  # กัน σ ของต้นไม้ = 0


def wquantile(s, w, q):
    o = np.argsort(s); s, w = s[o], w[o]; c = np.cumsum(w) / w.sum()
    return float(s[np.searchsorted(c, q)])


def fit_predict(params, level, Xa, ya, Xb, seed):
    pipe = build_pipeline_v2(make_model("RF", optuna.trial.FixedTrial(params), seed, len(ya)), level, "v2").fit(Xa, ya)
    Xt = pipe.named_steps["prep"].transform(Xb)
    trees = np.array([t.predict(np.asarray(Xt)) for t in pipe.named_steps["model"].estimators_])
    return pipe.predict(Xb), trees.std(0) + EPS


def run(level, seed):
    warnings.filterwarnings("ignore")
    df = load_data(); y = df[TARGET_COL].to_numpy(float); g = df.doi.astype(str).to_numpy()
    cols = list(dict.fromkeys(feature_columns(level, "v2") + ["biomass_group"])); X = df[cols]
    old = (df.pub_year <= 2024).to_numpy(); new = ~old
    Xo, yo, go = X[old], y[old], g[old]
    params = tune(Xo, yo, go, "RF", level, "v2", seed)
    oof, sig = np.full(len(yo), np.nan), np.full(len(yo), np.nan)
    for tr, va in grouped_kfold_indices(Xo, yo, go, n_splits=5, seed=seed):
        oof[va], sig[va] = fit_predict(params, level, Xo.iloc[tr], yo[tr], Xo.iloc[va], seed)
    pred, sig_t = fit_predict(params, level, Xo, yo, X[new], seed)
    r = np.abs(yo - oof); w = 1 / pd.Series(go).map(pd.Series(go).value_counts()).to_numpy()
    n = len(r); lvl = min(1, np.ceil((n + 1) * (1 - ALPHA)) / n)
    halfw = {"A: เดิม (ทุกแถวน้ำหนักเท่ากัน)": wquantile(r, np.ones(n), lvl) * np.ones(new.sum()),
             "B: ทุกเปเปอร์น้ำหนักเท่ากัน": wquantile(r, w, lvl) * np.ones(new.sum()),
             "C: ปรับตามความไม่แน่ใจของต้นไม้": wquantile(r / sig, np.ones(n), lvl) * sig_t,
             "D: B + C": wquantile(r / sig, w, lvl) * sig_t}
    yt, gt = y[new], g[new]; out = []
    for m, h in halfw.items():
        cov = np.abs(yt - pred) <= h
        out.append({"Level": level, "seed": seed, "method": m, "coverage_new": cov.mean(),
                    "paper_coverage_min": pd.Series(cov).groupby(gt).mean().min(),
                    "papers_below_50pct": int((pd.Series(cov).groupby(gt).mean() < 0.5).sum()),
                    "mean_halfwidth": h.mean(), "MAE_new": np.abs(yt - pred).mean()})
    return out


if __name__ == "__main__":
    res = pd.DataFrame([r for o in Parallel(n_jobs=8, verbose=5)(delayed(run)(lv, s) for lv in (1, 2) for s in SEEDS) for r in o])
    res.to_csv("../results/interval_timesplit_per_seed.csv", index=False)
    summ = res.groupby(["Level", "method"]).agg(coverage=("coverage_new", "mean"), coverage_sd=("coverage_new", "std"),
                                                 halfwidth=("mean_halfwidth", "mean"), worst_paper=("paper_coverage_min", "mean"),
                                                 papers_below_50=("papers_below_50pct", "mean"), MAE=("MAE_new", "mean")).round(3).reset_index()
    summ.to_csv("../results/interval_timesplit_summary.csv", index=False)
    print(summ.to_string(index=False))
