"""Plot learning curves from outputs/sarsa/training_log.csv and validation_log.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def smooth(x, w=100):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


p = argparse.ArgumentParser()
p.add_argument("--dir", default="outputs/sarsa")
p.add_argument("--window", type=int, default=100)
a = p.parse_args()
d = Path(a.dir)
tr, va = read(d / "training_log.csv"), read(d / "validation_log.csv")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
w = a.window
ax[0].plot(smooth(tr["return"], w)); ax[0].set_title(f"Episode return ({w}-episode mean)")
ax[0].set_xlabel("episode")
ax[1].plot(smooth(tr["steps"], w)); ax[1].set_title("Steps per episode"); ax[1].set_xlabel("episode")
ax[2].plot(va["episode"], va["val_accuracy"], marker="o", label="SARSA (greedy)")
ax[2].plot(va["episode"], va["val_baseline_accuracy"], marker="s", label="full image")
ax[2].set_title("Validation accuracy"); ax[2].set_xlabel("episode"); ax[2].legend()
for x in ax:
    x.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(d / "learning_curves.png", dpi=160)
print("saved", d / "learning_curves.png")
