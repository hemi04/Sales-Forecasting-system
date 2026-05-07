"""
generate_dataset.py
--------------------
Generates a realistic synthetic sales dataset with:
  - Trend (gradual growth over time)
  - Weekly seasonality (weekends peak)
  - Monthly seasonality (mid-month dip)
  - Holiday spikes
  - Promotion boosts
  - Gaussian noise
"""

import numpy as np
import pandas as pd

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Date range: ~3 000 days ───────────────────────────────────────────────────
start_date = "2016-01-01"
end_date   = "2024-03-31"
dates      = pd.date_range(start=start_date, end=end_date, freq="D")
n          = len(dates)          # will be ≥ 3 000

print(f"Generating {n} rows of sales data …")

# ── Trend component ───────────────────────────────────────────────────────────
# Slow upward slope: starts at ~200 units/day, ends at ~350
trend = np.linspace(200, 350, n)

# ── Weekly seasonality (day-of-week effect) ───────────────────────────────────
# Mon=0 … Sun=6; weekends sell 20 % more
weekly = np.array([
    dates[i].weekday() for i in range(n)
])
weekly_effect = np.where(weekly >= 5, 1.20, 1.00)   # Sat & Sun boost

# ── Monthly seasonality (day-of-month effect) ─────────────────────────────────
# Sales peak at month-start and month-end (paydays)
dom         = np.array([d.day for d in dates])
monthly_eff = 1 + 0.10 * np.sin(2 * np.pi * dom / 31)

# ── Holiday flag + spike ──────────────────────────────────────────────────────
# Mark major US/global holidays with a 40 % sales spike
holidays_list = pd.to_datetime([
    f"{yr}-01-01" for yr in range(2016, 2025)   # New Year
] + [
    f"{yr}-12-25" for yr in range(2016, 2025)   # Christmas
] + [
    f"{yr}-11-11" for yr in range(2016, 2025)   # Veterans / Singles Day
] + [
    "2016-11-25","2017-11-24","2018-11-23",      # Black Fridays
    "2019-11-29","2020-11-27","2021-11-26",
    "2022-11-25","2023-11-24","2024-11-29",
] + [
    "2016-07-04","2017-07-04","2018-07-04",      # Independence Day
    "2019-07-04","2020-07-04","2021-07-04",
    "2022-07-04","2023-07-04","2024-07-04",
])

holiday_set  = set(holidays_list.strftime("%Y-%m-%d"))
holiday_flag = np.array([
    1 if d.strftime("%Y-%m-%d") in holiday_set else 0
    for d in dates
])
holiday_eff = 1 + 0.40 * holiday_flag

# ── Promotion flag (random ~15 % of days) + boost ────────────────────────────
promotion_flag = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
promo_eff      = 1 + 0.25 * promotion_flag

# ── Gaussian noise ────────────────────────────────────────────────────────────
noise = np.random.normal(loc=0, scale=15, size=n)

# ── Combine all components ────────────────────────────────────────────────────
units_sold = (
    trend
    * weekly_effect
    * monthly_eff
    * holiday_eff
    * promo_eff
    + noise
).clip(min=1).round().astype(int)

# ── Revenue = price per unit × units_sold (price drifts slightly) ─────────────
base_price = np.linspace(29.99, 39.99, n)          # slow price increase
revenue    = (base_price * units_sold).round(2)

# ── Build DataFrame ───────────────────────────────────────────────────────────
df = pd.DataFrame({
    "Date":       dates,
    "Units_Sold": units_sold,
    "Revenue":    revenue,
    "Promotion":  promotion_flag,
    "Holiday":    holiday_flag,
})

# ── Introduce ~0.5 % missing values for realism ──────────────────────────────
for col in ["Units_Sold", "Revenue"]:
    idx = np.random.choice(df.index, size=int(n * 0.005), replace=False)
    df.loc[idx, col] = np.nan

# ── Save ─────────────────────────────────────────────────────────────────────
out = "sales_data.csv"
df.to_csv(out, index=False)
print(f"✅  Dataset saved → {out}  ({len(df)} rows, {df.shape[1]} columns)")
print(df.head())
