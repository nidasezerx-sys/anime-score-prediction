"""Figures for the presentation slides (large fonts, slide colours).
Usage: python make_slide_figs.py anime.csv   (after final_analysis.py and extra_analysis.py)
"""
import sys, os, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from demo import prepare, split_genres

BG, INK, SOFT, A, B, GREY = "#FCF8FA", "#2B1D3F", "#5C4E6B", "#2E8063", "#C93D78", "#B3ABB9"
plt.rcParams.update({"font.family": "DM Sans", "font.size": 20, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "text.color": INK, "axes.titlesize": 22, "axes.titleweight": "semibold"})
DPI = 120
df = prepare(sys.argv[1])
os.makedirs("slides_fig", exist_ok=True)
R = json.load(open("out/results.json")); E = json.load(open("out/extra_results.json"))
saved = joblib.load("out/final_models.joblib"); models, cols = saved["models"], saved["feature_cols"]
X, y = df[cols], df["Score"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# EDA: histogram + score vs members
fig, ax = plt.subplots(1, 2, figsize=(13.4, 5.6))
ax[0].hist(df["Score"], bins=40, color=A); ax[0].set_xlabel("MyAnimeList score"); ax[0].set_ylabel("Number of titles")
ax[0].set_title("Scores are roughly bell-shaped", loc="left")
ax[1].scatter(np.log10(df["Members"].clip(lower=1)), df["Score"], s=3, alpha=0.2, color=A)
ax[1].set_xlabel("log10(members)"); ax[1].set_ylabel("Score"); ax[1].set_title("More members, higher score", loc="left")
fig.tight_layout(); fig.savefig("slides_fig/eda.png", dpi=DPI); plt.close(fig)

# Model comparison
allres = {(m, s): r["RMSE"] for m, s, r in R["results"]}
allres.update({(f["model"], f["set"]): f["RMSE"] for f in R["final"]})
rows = [("Mean score", "-", GREY), ("Per-type mean", "-", GREY),
        ("Ridge", "A", A), ("Random forest (tuned)", "A", A), ("Gradient boosting", "A", A),
        ("Ridge", "B", B), ("Random forest (tuned)", "B", B), ("Gradient boosting", "B", B)]
lab = [m if s == "-" else f"{m}  [{s}]" for m, s, _ in rows]
val = [allres[(m, s)] for m, s, _ in rows]
fig, ax = plt.subplots(figsize=(13.4, 6.2))
yy = np.arange(len(rows))[::-1]
ax.barh(yy, val, color=[c for *_, c in rows], height=0.7)
for yi, v in zip(yy, val):
    ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=19, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(lab); ax.set_xlim(0, 1.0)
ax.set_xlabel("Test RMSE (lower is better)")
fig.tight_layout(); fig.savefig("slides_fig/models.png", dpi=DPI); plt.close(fig)

# Predicted vs actual
pA = models[("RF", "A")].predict(Xte); pB = models[("GB", "B")].predict(Xte)
fig, ax = plt.subplots(1, 2, figsize=(13.4, 6.2))
for a, p, c, t in [(ax[0], pA, A, "Set A: tuned random forest"), (ax[1], pB, B, "Set B: gradient boosting")]:
    a.scatter(yte, p, s=6, alpha=0.3, color=c); a.plot([2, 9.3], [2, 9.3], color=INK, lw=1.5)
    a.set_xlim(2, 9.3); a.set_ylim(2, 9.3); a.set_xlabel("Actual score"); a.set_ylabel("Predicted score")
    a.set_title(t, loc="left"); a.set_aspect("equal")
fig.tight_layout(); fig.savefig("slides_fig/pred.png", dpi=DPI); plt.close(fig)

# Permutation importance
fig, ax = plt.subplots(1, 2, figsize=(13.4, 5.8))
for a, s, c, t in [(ax[0], "A", A, "Set A (title only)"), (ax[1], "B", B, "Set B (+ community)")]:
    p = pd.Series(E[f"perm_{s}"]).sort_values(ascending=False).head(6)[::-1]
    names = [n.replace("log_", "").replace("genres_txt", "genres").replace("_", " ") for n in p.index]
    a.barh(names, p.values, color=c); a.set_title(t, loc="left"); a.set_xlabel("RMSE increase when shuffled")
fig.tight_layout(); fig.savefig("slides_fig/perm.png", dpi=DPI); plt.close(fig)

# Error by score range
br = pd.DataFrame(E["by_range"], columns=["range", "n", "MAE_A", "MAE_B", "bias_B", "bias_A"])
fig, ax = plt.subplots(figsize=(9.6, 6.0))
xs = np.arange(len(br)); w = 0.38
ax.bar(xs - w / 2, br["MAE_A"], w, color=A, label="Set A")
ax.bar(xs + w / 2, br["MAE_B"], w, color=B, label="Set B")
ax.set_xticks(xs); ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(br["range"], br["n"])])
ax.set_xlabel("Actual score range"); ax.set_ylabel("Mean absolute error"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("slides_fig/err.png", dpi=DPI); plt.close(fig)
print("ok")
