# v2_subgroups.py — ความคลาดเคลื่อน (MAE) ของ P1 แยกตามกลุ่มที่รุ่น 1 ทำนายพลาด
# ใช้ค่าทำนาย out-of-fold ของ P1 (แต่ละแถวถูกทำนายตอนเปเปอร์ของมันไม่อยู่ในชุดเทรน) เฉลี่ย 5 seed
import pandas as pd

d = pd.read_csv("../results/data_used.csv").reset_index().rename(columns={"index": "row"})
o = pd.read_csv("../results/p1_oof_predictions.csv")
m = o.merge(d[["row", "co2_uptake", "S_BET", "V_micro", "activating_agent", "pub_year", "doi"]], on="row")
m["abs_err"] = (m["pred"] - m["co2_uptake"]).abs()
ROUND3 = {"10.1021/acsomega.3c07120", "10.1038/s41598-022-10197-w", "10.1007/s11356-024-32028-3",
          "10.1021/acs.energyfuels.4c04880", "10.1021/acsomega.3c04693", "10.3389/fchem.2020.581133"}
groups = {
    "ทั้งหมด": m.index == m.index,
    "S_BET < 150": m.S_BET < 150,
    "S_BET 150–500": (m.S_BET >= 150) & (m.S_BET < 500),
    "ไม่มี S_BET": m.S_BET.isna(),
    "ไม่มี V_micro": m.V_micro.isna(),
    "กระตุ้นด้วยแก๊ส (CO2/Steam)": m.activating_agent.isin(["CO2", "Steam"]),
    "P3 เดิม (ปี 2025–26)": m.pub_year >= 2025,
}
rows = []
for g, mask in groups.items():
    sub = m[mask]
    t = sub.groupby(["Level", "Model", "Features", "seed"]).abs_err.mean().groupby(["Level", "Model", "Features"]).mean()
    for (lv, mo, fe), v in t.items():
        rows.append({"กลุ่ม": g, "Level": lv, "Model": mo, "Features": fe, "MAE": round(v, 3)})
r = pd.DataFrame(rows)
r["n_rows"] = r["กลุ่ม"].map({g: int(m[mask].row.nunique()) for g, mask in groups.items()})
w = r.pivot_table(index=["Level", "Model", "กลุ่ม", "n_rows"], columns="Features", values="MAE").reset_index()
w["v2 − v1"] = (w["v2"] - w["v1"]).round(3)
w.to_csv("../results/p1_subgroup_mae.csv", index=False)
print(w.to_string(index=False))
