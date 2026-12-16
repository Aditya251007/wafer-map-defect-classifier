# %% [markdown]
# # Wafer Map Defect Classifier — Day 6: Error analysis
#
# Compares the random forest (Day 3) and the CNN (Days 4–5) on the *same* 7,104
# test wafers, then digs into the CNN's remaining mistakes, especially the
# Loc / Edge-Loc / Scratch / none mix-ups.
#
# Needs (all made by the earlier scripts):
#   wafers_32.npz              <- wafer_baseline.py
#   models/rf_test_pred.npz    <- wafer_baseline.py
#   models/cnn_test_pred.npz   <- wafer_cnn.py
# Run:  .\.venv\Scripts\python.exe wafer_analysis.py   (a few seconds, no training)

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

INTERACTIVE = hasattr(sys, "ps1") or "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from sklearn.metrics import precision_recall_fscore_support, f1_score

FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
SEED = 42
WAFER_CMAP = matplotlib.colors.ListedColormap(["white", "#9ecae1", "#d62728"])  # off / good / fail
RF_COLOR, CNN_COLOR = "#9e9e9e", "#3b6ea5"


def finish_fig(filename: str) -> None:
    """Save the current figure to figures/; only show it in an interactive session."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    if INTERACTIVE:
        plt.show()
    plt.close()


# %% [markdown]
# ## Load both models' test predictions
# Both scripts split the data with the same seed and settings, so their test sets
# should contain exactly the same wafers in the same order. We check that rather
# than assume it: comparing two models on different wafers would be meaningless.

# %%
d = np.load("wafers_32.npz", allow_pickle=True)
X_img, y_str = d["X"], d["y"].astype(str)
cnn = np.load("models/cnn_test_pred.npz")
rf = np.load("models/rf_test_pred.npz", allow_pickle=True)
classes = list(cnn["classes"])

assert np.array_equal(cnn["idx_te"], rf["idx_te"]), "RF and CNN test sets differ!"
idx_te = cnn["idx_te"]
y_true = cnn["y_true"]
y_cnn = cnn["y_pred"]
y_rf = np.array([classes.index(c) for c in rf["y_pred"].astype(str)])
assert np.array_equal(y_true, [classes.index(c) for c in rf["y_true"].astype(str)])
imgs = X_img[idx_te]
print(f"{len(idx_te):,} test wafers, identical for both models")
print(f"Macro F1  RF {f1_score(y_true, y_rf, average='macro'):.3f}"
      f"   CNN {f1_score(y_true, y_cnn, average='macro'):.3f}")

# %% [markdown]
# ## 1. Per-class metrics, side by side
# **Precision**: of the wafers the model *called* class X, how many really were X.
# **Recall**: of the wafers that really *are* X, how many the model found.
# **F1** combines the two (their harmonic mean), so it is only high when both are.

# %%
def per_class(pred):
    p, r, f, n = precision_recall_fscore_support(y_true, pred, labels=range(len(classes)),
                                                 average=None, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "n_test": n}, index=classes)


m_rf, m_cnn = per_class(y_rf), per_class(y_cnn)
table = pd.concat({"RF": m_rf.drop(columns="n_test"), "CNN": m_cnn.drop(columns="n_test")}, axis=1)
table[("", "n_test")] = m_cnn["n_test"]
table[("", "F1 gain")] = m_cnn["f1"] - m_rf["f1"]
table = table.sort_values(("", "F1 gain"), ascending=False)
print("\nPer-class metrics on the test set (sorted by how much the CNN helped):")
print(table.round(3).to_string())

order = table.index[::-1]                       # biggest gain at the top of the plot
ypos = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(ypos + 0.2, m_rf.loc[order, "f1"], height=0.4, color=RF_COLOR, label="Random forest")
ax.barh(ypos - 0.2, m_cnn.loc[order, "f1"], height=0.4, color=CNN_COLOR, label="CNN")
for y_, c in zip(ypos, order):
    ax.text(m_cnn.loc[c, "f1"] + 0.01, y_ - 0.2, f"{m_cnn.loc[c, 'f1']:.2f}",
            va="center", fontsize=8, color=CNN_COLOR)
    ax.text(m_rf.loc[c, "f1"] + 0.01, y_ + 0.2, f"{m_rf.loc[c, 'f1']:.2f}",
            va="center", fontsize=8, color="#616161")
ax.set_yticks(ypos, [f"{c}  (n={m_cnn.loc[c, 'n_test']})" for c in order])
ax.set_xlim(0, 1.08)
ax.set_xlabel("F1 score on the test set")
ax.set_title("Per-class F1: random forest vs CNN")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
finish_fig("per_class_f1_rf_vs_cnn.png")

# %% [markdown]
# ## 2. Which wafers did the CNN fix, and which did it break?
# Comparing the two models wafer by wafer is more informative than comparing two
# averages. If both models make the *same* wrong guess on a wafer, that wafer may
# simply be ambiguous (or mislabelled) rather than a model failure.

# %%
rf_ok, cnn_ok = y_rf == y_true, y_cnn == y_true
outcome = pd.Series(np.select(
    [rf_ok & cnn_ok, ~rf_ok & cnn_ok, rf_ok & ~cnn_ok],
    ["both right", "CNN fixed", "CNN broke"], "both wrong"))
print("\nWafer-by-wafer outcome:")
print(outcome.value_counts().to_string())
both_wrong = ~rf_ok & ~cnn_ok
same_guess = both_wrong & (y_rf == y_cnn)
print(f"Of the {both_wrong.sum()} wafers both models get wrong, {same_guess.sum()} "
      f"({same_guess.sum() / both_wrong.sum():.0%}) get the SAME wrong label from both.")

by_class = pd.crosstab(pd.Series([classes[i] for i in y_true], name="true class"), outcome)
print("\nOutcome per true class:")
print(by_class.to_string())

# %% [markdown]
# ## 3. Measuring the defect: where is it, and how big?
# For each wafer we find the **largest connected cluster of failing dies**
# (dies touching each other, diagonals included) and measure two things:
# - **size**: how many dies are in it (on the 32x32 map);
# - **distance to the wafer edge**: how many dies separate the cluster's closest
#   die from the edge of the wafer. 1 means the cluster touches the outermost ring.
#
# By the label definitions, an Edge-Loc cluster should touch the edge and a Loc
# cluster should sit inside the wafer. If the confused wafers sit *between* the two
# groups, the mistakes come from genuinely borderline wafers.

# %%
EIGHT_NEIGHBOURS = np.ones((3, 3), dtype=bool)


def largest_cluster(img: np.ndarray) -> tuple[int, float]:
    fail = img == 2
    labels, n = ndimage.label(fail, structure=EIGHT_NEIGHBOURS)
    if n == 0:
        return 0, np.nan
    sizes = ndimage.sum(fail, labels, index=range(1, n + 1))
    biggest = labels == (np.argmax(sizes) + 1)
    # Distance from every on-wafer die to the nearest off-wafer pixel. We pad with a
    # border of zeros first so the image boundary also counts as "off-wafer".
    on_wafer = np.pad(img > 0, 1)
    dist = ndimage.distance_transform_edt(on_wafer)[1:-1, 1:-1]
    return int(sizes.max()), float(dist[biggest].min())


feats = np.array([largest_cluster(im) for im in imgs])
cluster_size, edge_dist = feats[:, 0], feats[:, 1]
t, p = np.array(classes)[y_true], np.array(classes)[y_cnn]


def group(true_c, pred_c):
    return (t == true_c) & (p == pred_c)


loc_groups = {
    "Loc\n(correct)": group("Loc", "Loc"),
    "Loc→\nEdge-Loc": group("Loc", "Edge-Loc"),
    "Edge-Loc→\nLoc": group("Edge-Loc", "Loc"),
    "Edge-Loc\n(correct)": group("Edge-Loc", "Edge-Loc"),
}
none_groups = {
    "none\n(correct)": group("none", "none"),
    "none→\nEdge-Loc": group("none", "Edge-Loc"),
    "none→\nLoc": group("none", "Loc"),
    "Edge-Loc→\nnone": group("Edge-Loc", "none"),
    "Loc→\nnone": group("Loc", "none"),
    "Loc\n(correct)": group("Loc", "Loc"),
}

print("\nLargest failing cluster, median per group:")
for name, mask in {**loc_groups, **none_groups}.items():
    print(f"  {name.replace(chr(10), ' ').replace('→', '->'):22s} n={mask.sum():5d}  "
          f"size {np.median(cluster_size[mask]):5.1f} dies   "
          f"edge distance {np.nanmedian(edge_dist[mask]):4.1f}")


def boxplot(ax, values, groups, colors):
    data = [values[m][~np.isnan(values[m])] for m in groups.values()]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    rng = np.random.default_rng(SEED)
    for i, vals in enumerate(data, start=1):     # show the actual wafers as dots
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=4, alpha=0.25,
                   color="black", linewidths=0)
    ax.set_xticks(range(1, len(groups) + 1),
                  [f"{k}\n(n={m.sum()})" for k, m in groups.items()], fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


OK, ERR = "#c6dbef", "#fcbba1"   # correct groups light blue, error groups light red
fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [4, 6]})
boxplot(axes[0], edge_dist, loc_groups, [OK, ERR, ERR, OK])
axes[0].set_ylabel("dies between largest cluster and wafer edge")
axes[0].set_title("Loc vs Edge-Loc: how far is the defect from the edge?")
boxplot(axes[1], cluster_size, none_groups, [OK, ERR, ERR, ERR, ERR, OK])
axes[1].set_yscale("log")
axes[1].set_ylabel("dies in largest failing cluster (log scale)")
axes[1].set_title("none vs a defect: how big is the biggest cluster?")
finish_fig("error_diagnostics.png")

# %% [markdown]
# ## 4. Look at the mistakes
# Numbers only go so far. Here are random examples of the CNN's most common
# mistakes, so you can judge for yourself whether the label or the model looks wrong.

# %%
PAIRS = [("none", "Edge-Loc"), ("Loc", "Edge-Loc"), ("none", "Loc"),
         ("Edge-Loc", "none"), ("Loc", "Scratch"), ("Scratch", "Loc")]
N_EX = 7
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(len(PAIRS), N_EX, figsize=(N_EX * 1.5, len(PAIRS) * 1.75))
for row, (tc, pc) in enumerate(PAIRS):
    where = np.flatnonzero(group(tc, pc))
    pick = rng.choice(where, size=min(N_EX, len(where)), replace=False)
    for col in range(N_EX):
        ax = axes[row, col]
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if col < len(pick):
            ax.imshow(imgs[pick[col]], cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    axes[row, 0].set_ylabel(f"true {tc}\n→ CNN: {pc}\n({len(where)} wafers)", fontsize=8,
                            rotation=0, ha="right", va="center")
fig.suptitle("CNN mistakes on the test set (random examples; red = failing die)", fontsize=11)
finish_fig("cnn_error_gallery.png")

print("\nSaved figures: per_class_f1_rf_vs_cnn.png, error_diagnostics.png, cnn_error_gallery.png")
