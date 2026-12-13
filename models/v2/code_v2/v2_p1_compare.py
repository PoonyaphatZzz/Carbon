# v2_p1_compare.py — เทียบ feature รุ่น 1 กับรุ่น 2 บนข้อมูลชุดเดียวกัน ด้วย P1 (แบ่งตามเปเปอร์)
# ใช้ seed และ fold ชุดเดียวกันทั้งสองรุ่น (paired) จึงต่างกันแค่ feature
# ข้อมูล: ทุกเปเปอร์ปี 2010–2026 ที่ยืนยันแล้ว (รวม P3 เดิม) — ชุด P4 ยังไม่อยู่ในไฟล์นี้
import sys, time, warnings
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from config import N_TRIALS, SEEDS, TARGET_COL
from pipeline_utils import create_model, grouped_kfold_indices
from v2_data import build_pipeline_v2, feature_columns, load_data

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else N_TRIALS
MODELS = ["RF", "LightGBM"]


def make_model(name, trial, seed, n_train):
    m = create_model(name, trial=trial, seed=seed, n_train=n_train)
    m.set_params(n_jobs=1)       # รันขนานหลาย job อยู่แล้ว
    return m


def tune(X, y, groups, name, level, version, seed):
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # worker process ไม่ได้รับค่าจาก main
    inner = list(grouped_kfold_indices(X, y, groups, n_splits=3, seed=seed))
    def objective(trial):
        maes = []
        for a, b in inner:
            pipe = build_pipeline_v2(make_model(name, trial, seed, len(a)), level, version)
            pipe.fit(X.iloc[a], y[a])
            maes.append(mean_absolute_error(y[b], pipe.predict(X.iloc[b])))
        return float(np.mean(maes))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=N_TRIALS)
    return st.best_params


def run_one(df, name, level, version, seed):
    X = df[feature_columns(level, version) + ["biomass_group"]].loc[:, lambda d: ~d.columns.duplicated()]
    y = df[TARGET_COL].values
    groups = df["doi"].values
    oof = np.full(len(df), np.nan); fold_r2, fold_rmse, fold_mae = [], [], []
    for k, (tr, te) in enumerate(grouped_kfold_indices(X, y, groups, n_splits=5, seed=seed)):
        params = tune(X.iloc[tr], y[tr], groups[tr], name, level, version, seed)
        pipe = build_pipeline_v2(make_model(name, optuna.trial.FixedTrial(params), seed, len(tr)), level, version)
        pipe.fit(X.iloc[tr], y[tr])
        p = pipe.predict(X.iloc[te]); oof[te] = p
        fold_r2.append(r2_score(y[te], p)); fold_rmse.append(root_mean_squared_error(y[te], p))
        fold_mae.append(mean_absolute_error(y[te], p))
    rec = dict(Level=level, Model=name, Features=version, seed=seed, R2=np.mean(fold_r2),
               RMSE=np.mean(fold_rmse), MAE=np.mean(fold_mae), R2_pooled=r2_score(y, oof))
    return rec, pd.DataFrame({"row": np.arange(len(df)), "Level": level, "Model": name,
                              "Features": version, "seed": seed, "pred": oof})


if __name__ == "__main__":
    t0 = time.time()
    df = load_data()
    print(f"ข้อมูล: {df['doi'].nunique()} เปเปอร์, {len(df)} แถว · N_TRIALS={N_TRIALS}", flush=True)
    jobs = [(m, lv, v, s) for lv in (1, 2) for m in MODELS for v in ("v1", "v2") for s in SEEDS]
    out = Parallel(n_jobs=8, verbose=5)(delayed(run_one)(df, *j) for j in jobs)
    per_seed = pd.DataFrame([r for r, _ in out])
    oof = pd.concat([o for _, o in out])
    tag = "" if N_TRIALS >= 25 else f"_smoke{N_TRIALS}"
    per_seed.to_csv(f"../results/p1_per_seed{tag}.csv", index=False)
    oof.to_csv(f"../results/p1_oof_predictions{tag}.csv", index=False)
    df.to_csv(f"../results/data_used{tag}.csv", index=False)
    summ = per_seed.groupby(["Level", "Model", "Features"]).agg(
        R2_mean=("R2", "mean"), R2_sd=("R2", "std"), RMSE_mean=("RMSE", "mean"),
        MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std")).round(4).reset_index()
    wide = per_seed.pivot_table(index=["Level", "Model", "seed"], columns="Features", values="R2").reset_index()
    wide["dR2"] = wide["v2"] - wide["v1"]
    paired = wide.groupby(["Level", "Model"]).agg(dR2_mean=("dR2", "mean"), dR2_sd=("dR2", "std"),
                                                 seeds_v2_better=("dR2", lambda s: int((s > 0).sum()))).round(4).reset_index()
    summ.to_csv(f"../results/p1_summary{tag}.csv", index=False)
    paired.to_csv(f"../results/p1_paired_v2_minus_v1{tag}.csv", index=False)
    print(summ.to_string(index=False)); print(paired.to_string(index=False))
    print(f"เวลา {(time.time()-t0)/60:.1f} นาที")
