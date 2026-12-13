# config.py
# ศูนย์รวมการตั้งค่าทั้งหมดของโครงงาน (แก้ไขชื่อไฟล์หรือจำนวนรอบรันได้ที่ไฟล์นี้ที่เดียว)

# ค่าตั้งต้นที่ไฟล์อื่น import ไปใช้ เพื่อให้เปลี่ยนค่าหลักของโครงการจากจุดเดียว
# 1. ชื่อไฟล์ Excel และชีตข้อมูล
EXCEL_FILE = r"CO2_Biomass_Dataset_20261208-YSC-v2.csv"  # วางไฟล์ไว้โฟลเดอร์เดียวกับโค้ด
SHEET_NAME = "Dataset"

# 2. การตั้งค่าการทดลอง (หัวข้อ 6.6 และ 6.7)
# SEEDS ใช้ทำซ้ำการประเมินด้วยการสุ่มแบ่งข้อมูลหลายแบบ เพื่อดูว่าผลคงที่เพียงใด
SEEDS = [42, 43, 44, 45, 46]   # ทำซ้ำ 5 random seeds
# seed สำหรับการฝึกโมเดลสุดท้ายและ calibration ให้ทำซ้ำผลเดิมได้
FINAL_MODEL_SEED = 42
# สัดส่วนกลุ่ม DOI ใน Dev ที่กันไว้คำนวณช่วงทำนาย; กลุ่มนี้ไม่ใช้เลือกหรือฝึกโมเดล
CALIBRATION_SIZE = 0.20       # แยกตาม DOI ก่อน Optuna; ไม่ใช้ปรับโมเดล
# จำนวนชุดพารามิเตอร์ที่ Optuna ทดลองต่อรอบ; เพิ่มค่านี้จะเพิ่มเวลาคำนวณ
N_TRIALS = 25                  # จำนวนรอบค้นหา Optuna (ตอนเทสต์โค้ดเปลี่ยนเป็น 3 จะได้รันไวขึ้น)
# alpha คือสัดส่วนความผิดพลาดเป้าหมาย; 1 - alpha = 0.80 จึงเรียกช่วงทำนาย 80%
ALPHA = 0.20                  # ระดับนัยสำคัญ 0.20 = ช่วงทำนาย 80% (Split Conformal Prediction)

# 3. รายชื่อคอลัมน์แบ่งตามกลุ่มตัวแปร: A วัตถุดิบ, B การกระตุ้น, C คุณสมบัติถ่าน, D เงื่อนไขวัดผล
GROUP_A_CAT = ["biomass_group"]
GROUP_A_NUM = ["raw_C", "raw_N", "raw_O"]

GROUP_B_CAT = ["activation_method", "activating_agent", "n_doping"]
GROUP_B_NUM = ["agent_ratio", "carb_temp", "act_temp", "act_time"]

GROUP_C_NUM = ["S_BET", "V_total", "V_micro", "char_N", "char_O"]
GROUP_D_NUM = ["measure_temp", "measure_pressure"]

TARGET_COL = "co2_uptake"

# รวมคอลัมน์ตัวเลขเข้าด้วยกันและหมวดหมู่เข้าด้วยกันทั้งหมด
ALL_NUM_COLS = GROUP_A_NUM + GROUP_B_NUM + GROUP_C_NUM + GROUP_D_NUM + [TARGET_COL]
ALL_CAT_COLS = GROUP_A_CAT + GROUP_B_CAT

# ชุดตัวแปรแต่ละระดับ: Level 1 ใช้กลุ่ม A/B/D; Level 2 เพิ่มคุณสมบัติถ่านกลุ่ม C
FEATURES_LEVEL_1 = GROUP_A_CAT + GROUP_B_CAT + GROUP_A_NUM + GROUP_B_NUM + GROUP_D_NUM
FEATURES_LEVEL_2 = GROUP_A_CAT + GROUP_B_CAT + GROUP_A_NUM + GROUP_B_NUM + GROUP_C_NUM + GROUP_D_NUM

# ชื่อแบบจำลอง 7 ตัว
MODEL_NAMES = ["Ridge", "SVR", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP"]
