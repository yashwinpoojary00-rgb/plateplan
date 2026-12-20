"""Generate weekday lunch plans with simulated total requested portions."""
from pathlib import Path
import numpy as np
import pandas as pd
from schema import ID, TARGET, FEATURES
rng = np.random.default_rng(42)
n = 560
dates = pd.bdate_range("2024-01-01", periods=n)
weekday = dates.day_name()
event = rng.random(n) < .18
rain = rng.random(n) < .28
menu = rng.choice(["Rice Meal", "Biryani", "Chapati Meal"], n)
attendance = np.rint(
220 + 42 * event - 25 * (weekday == "Friday") + rng.normal(0, 33, n)
).clip(70, 400).astype(int)
preorders = rng.binomial(attendance, np.where(menu == "Biryani", .24, .12))
demand = (
preorders + .40 * (attendance - preorders)
+ 20 * (menu == "Biryani") - 10 * (menu == "Chapati Meal")
+ 9 * event - 12 * rain + 18 * (event & (menu == "Biryani"))
+ rng.normal(0, 12, n)
)
f = pd.DataFrame({
"date": dates,
ID: dates.strftime("LUNCH-%Y%m%d"),
"expected_attendance": attendance,
"preorders": preorders,
"weekday": weekday,
"menu": menu,
"event": np.where(event, "Yes", "No"),
"weather": np.where(rain, "Rain", "Clear"),
TARGET: np.maximum(preorders, np.rint(demand)).astype(int),
})
Path("data").mkdir(exist_ok=True)
f.iloc[:-10].to_csv("data/history.csv", index=False)
f.iloc[-10:][[ID, *FEATURES]].to_csv("data/sample_batch.csv", index=False)