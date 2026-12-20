from pathlib import Path
import matplotlib.pyplot as plt
from dataset import partitions
from schema import FEATURES, TARGET
train, valid, test = partitions()
print("Rows:", [len(part) for part in (train, valid, test)])
print(train[[*FEATURES, TARGET]].isna().sum())
print(train.groupby("menu")[TARGET].agg(["size", "mean", "median"]))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(train["date"], train[TARGET], linewidth=.8)
axes[0].set_title("Requested portions by date")
axes[0].tick_params(axis="x", rotation=35)
train.boxplot(column=TARGET, by="menu", ax=axes[1], grid=False)
fig.suptitle("PlatePlan | Training period")
fig.tight_layout()
Path("reports").mkdir(exist_ok=True)
fig.savefig("reports/exploration.png", dpi=140)