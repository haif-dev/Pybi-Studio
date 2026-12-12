import os
import numpy as np
import pandas as pd

os.makedirs("sample_data", exist_ok=True)
rng = np.random.default_rng(42)

# --- 1. Business Dataset (Sales & Revenue) ---
n = 300
dates = pd.date_range("2025-01-01", periods=n, freq="D")
regions = rng.choice(["North", "South", "East", "West"], size=n)
categories = rng.choice(["Electronics", "Furniture", "Office Supplies", "Software"], size=n)
units = rng.integers(1, 25, size=n).astype(float)
unit_price = rng.uniform(15, 500, size=n).round(2)
discount = rng.choice([0.0, 0.05, 0.10, 0.20], size=n)
revenue = (units * unit_price * (1 - discount)).round(2)

biz_df = pd.DataFrame({
    "Order_Date": dates.strftime("%Y-%m-%d"),
    "Region": regions,
    "Category": categories,
    "Units_Sold": units,
    "Unit_Price": unit_price,
    "Discount": discount,
    "Revenue": revenue,
})
# Inject missing values & duplicates for testing
biz_df.loc[rng.choice(n, 15, replace=False), "Region"] = np.nan
biz_df.loc[rng.choice(n, 12, replace=False), "Units_Sold"] = np.nan
biz_df = pd.concat([biz_df, biz_df.iloc[:5]], ignore_index=True)
biz_df.to_csv("sample_data/business_sales.csv", index=False)

# --- 2. Education Dataset (Student Performance) ---
n = 250
study_hours = rng.normal(12, 4, size=n).clip(1, 25).round(1)
attendance = rng.normal(82, 12, size=n).clip(40, 100).round(1)
department = rng.choice(["CS", "Math", "Physics", "Economics"], size=n)
score = (0.45 * attendance + 1.8 * study_hours + rng.normal(0, 6, size=n)).clip(0, 100).round(1)
passed = np.where(score >= 50, "Pass", "Fail")

edu_df = pd.DataFrame({
    "Student_ID": [f"STU-{1000+i}" for i in range(n)],
    "Department": department,
    "Study_Hours_Week": study_hours,
    "Attendance_Pct": attendance,
    "Final_Score": score,
    "Status": passed,
})
edu_df.loc[rng.choice(n, 10, replace=False), "Study_Hours_Week"] = np.nan
edu_df.loc[rng.choice(n, 8, replace=False), "Department"] = np.nan
edu_df = pd.concat([edu_df, edu_df.iloc[:3]], ignore_index=True)
edu_df.to_csv("sample_data/education_students.csv", index=False)

# --- 3. Engineering Dataset (Sensor Telemetry) ---
n = 400
temp = rng.normal(70, 10, size=n).round(2)
pressure = rng.normal(30, 5, size=n).round(2)
vibration = rng.exponential(2.5, size=n).round(2)
machine = rng.choice(["M-01", "M-02", "M-03"], size=n)
failure_prob = 1 / (1 + np.exp(-(0.12 * (temp - 78) + 0.5 * (vibration - 3.5))))
failure = (rng.random(n) < failure_prob).astype(int)

eng_df = pd.DataFrame({
    "Machine_ID": machine,
    "Temperature_C": temp,
    "Pressure_Bar": pressure,
    "Vibration_mm_s": vibration,
    "Maintenance_Needed": failure,
})
eng_df.loc[rng.choice(n, 18, replace=False), "Pressure_Bar"] = np.nan
eng_df.to_csv("sample_data/engineering_sensors.csv", index=False)

print("Generated 3 datasets in sample_data/")