# %% [markdown]
#
# Dataset: WM-811K (LSWMD.pkl), from Kaggle: search "WM-811K wafer map".
# Put LSWMD.pkl next to this script (or edit DATA_PATH below).
#
# Wafer map pixel values:  0 = no die (outside wafer), 1 = good die, 2 = failing die
#
# Runs as a plain script (`python wafer_baseline.py`) or cell by cell in
# VS Code / Jupyter (the `# %%` markers are cells).
#
# Requirements: numpy, pandas, matplotlib, scikit-learn

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.compat import pickle_compat
import matplotlib

# Interactive = running in Jupyter / VS Code cells (or a Python prompt).
INTERACTIVE = hasattr(sys, "ps1") or "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")   # draw straight to files, no pop-up windows
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score

DATA_PATH = Path("LSWMD.pkl")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

IMG_SIZE = 32          # every wafer map is resized to IMG_SIZE x IMG_SIZE
NONE_SAMPLE = 10_000   # "none" (no pattern) dominates the data; keep only this many
SEED = 42

# %% [markdown]
# ## Day 1 — Load and explore

# %%
class _OldPandasUnpickler(pickle_compat.Unpickler):
    """A pickle file stores the *names* of the classes it contains (e.g.
    'pandas.indexes.base.Index') and Python looks each name up while loading.
    LSWMD.pkl was written by a ~2017 pandas, where index classes lived in
    'pandas.indexes'. Modern pandas moved them to 'pandas.core.indexes' and
    deleted the numeric index classes (Int64Index etc., now plain Index).
    So we translate old names to new ones before the lookup."""

    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            if module.endswith(".range"):
                module = "pandas.core.indexes.range"
            else:
                module = "pandas.core.indexes.base"
                if name in ("Int64Index", "UInt64Index", "Float64Index", "NumericIndex"):
                    name = "Index"
        return super().find_class(module, name)


def load_wm811k(path: Path) -> pd.DataFrame:
    """Load LSWMD.pkl (takes ~1 min and a few GB of RAM).

    Two problems with the original file:
    1. It was pickled under Python 2, where raw bytes (e.g. the inside of numpy
       arrays) were saved as 'str'. Python 3 tries to decode them as ASCII text
       and crashes. encoding="latin1" maps each byte 1:1, which is what numpy needs.
    2. Old pandas module names; see _OldPandasUnpickler.
    pd.read_pickle() can't take an encoding argument, so we unpickle directly."""
    with open(path, "rb") as f:
        return _OldPandasUnpickler(f, encoding="latin1").load()


def finish_fig(filename: str) -> None:
    """Save the current figure to figures/. Show it only in an interactive
    session (Jupyter / VS Code cells); as a plain script, plt.show() would pause
    the run at every figure until you close the window."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    if INTERACTIVE:
        plt.show()
    plt.close()


def clean_label(x) -> str | None:
    """failureType is stored as a nested array like [['Center']] or as an empty []."""
    arr = np.asarray(x, dtype=object).ravel()
    return str(arr[0]) if arr.size else None


df = load_wm811k(DATA_PATH)
print(f"Total wafers: {len(df):,}")
print(df.columns.tolist())

df["label"] = df["failureType"].apply(clean_label)
df = df[df["label"].notna()].reset_index(drop=True)
print(f"Labeled wafers: {len(df):,}")
print(df["label"].value_counts())

# %%
# Class balance (log scale, because 'none' is enormous)
counts = df["label"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
counts.plot.bar(ax=ax, color="#3b6ea5")
ax.set_yscale("log")
ax.set_ylabel("wafers (log scale)")
ax.set_title("WM-811K labeled classes: heavily imbalanced")
finish_fig("class_balance.png")

# %%
# Example wafer maps: 4 per class
classes = sorted(df["label"].unique())
cmap = matplotlib.colors.ListedColormap(["white", "#9ecae1", "#d62728"])  # none/good/fail
fig, axes = plt.subplots(len(classes), 4, figsize=(7, 1.8 * len(classes)))
for r, cls in enumerate(classes):
    sample = df[df["label"] == cls].sample(4, random_state=SEED, replace=True)
    for c, wm in enumerate(sample["waferMap"]):
        ax = axes[r, c]
        ax.imshow(wm, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=9)
plt.suptitle("Example wafer maps (red = failing die)")
finish_fig("examples_per_class.png")

# %% [markdown]
# ## Day 2 — Clean and resize
# Wafer maps come in many sizes (die size differs per product), so resize them all
# to one grid. Nearest-neighbour keeps the values as 0/1/2 (no blurring).

# %%
def resize_nearest(wm: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    wm = np.asarray(wm)
    h, w = wm.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return wm[np.ix_(rows, cols)].astype(np.uint8)


# Keep a manageable number of 'none' wafers so the model doesn't just learn "always none"
none_df = df[df["label"] == "none"].sample(min(NONE_SAMPLE, (df["label"] == "none").sum()),
                                           random_state=SEED)
data = pd.concat([df[df["label"] != "none"], none_df]).reset_index(drop=True)
data = data[data["waferMap"].apply(lambda m: min(np.shape(m)) >= 5)]  # drop tiny/broken maps

X_img = np.stack(data["waferMap"].apply(resize_nearest).to_list())   # (N, 32, 32)
y = data["label"].to_numpy()
print("Image array:", X_img.shape)
print(pd.Series(y).value_counts())

np.savez_compressed("wafers_32.npz", X=X_img, y=y)   # reuse this for the CNN on Day 4

# %% [markdown]
# ## Day 3 — Baseline: hand-made features + random forest
# Each defect pattern has a spatial signature:
# - Center / Donut / Edge-Ring → defects at a particular *radius*
# - Edge-Loc / Loc / Scratch   → defects concentrated in some *direction*
# - Random / Near-full         → defects spread *everywhere*
# So the features describe where the failing dies are.

# %%
N_RINGS, N_SECTORS, GRID = 8, 8, 4
yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
cy = cx = (IMG_SIZE - 1) / 2
radius = np.hypot(yy - cy, xx - cx) / (IMG_SIZE / 2)          # 0 at centre, ~1 at edge
angle = np.arctan2(yy - cy, xx - cx)                          # -pi..pi
ring_id = np.clip((radius * N_RINGS).astype(int), 0, N_RINGS - 1)
sector_id = ((angle + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS


def wafer_features(img: np.ndarray) -> np.ndarray:
    on_wafer = img > 0
    fail = img == 2
    n_on = max(on_wafer.sum(), 1)
    feats = [fail.sum() / n_on]                                # overall fail fraction

    # Radial profile: fail fraction in each ring
    for k in range(N_RINGS):
        m = on_wafer & (ring_id == k)
        feats.append(fail[m].mean() if m.any() else 0.0)

    # Angular profile, sorted so rotation doesn't matter (a scratch at 3 o'clock
    # and at 9 o'clock should look the same to the model)
    sect = []
    for k in range(N_SECTORS):
        m = on_wafer & (sector_id == k)
        sect.append(fail[m].mean() if m.any() else 0.0)
    sect = np.sort(sect)[::-1]
    feats.extend(sect)
    feats.append(sect[0] - sect[-1])                           # how lopsided

    # Coarse grid density (GRID x GRID blocks)
    b = IMG_SIZE // GRID
    for i in range(GRID):
        for j in range(GRID):
            blk_on = on_wafer[i*b:(i+1)*b, j*b:(j+1)*b]
            blk_f = fail[i*b:(i+1)*b, j*b:(j+1)*b]
            feats.append(blk_f.sum() / max(blk_on.sum(), 1))

    # Clumpiness: share of failing dies whose right/down neighbour also fails
    pairs = (fail[:, :-1] & fail[:, 1:]).sum() + (fail[:-1, :] & fail[1:, :]).sum()
    feats.append(pairs / max(fail.sum(), 1))
    return np.asarray(feats, dtype=np.float32)


X = np.stack([wafer_features(im) for im in X_img])
print("Feature matrix:", X.shape)

# %%
# Splitting the row numbers alongside X and y doesn't change the shuffle; it just
# tells us *which* wafers ended up in the test set (needed for Day 6).
X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                            n_jobs=-1, random_state=SEED)
rf.fit(X_tr, y_tr)
pred = rf.predict(X_te)

print(classification_report(y_te, pred, digits=3, zero_division=0))
print(f"Macro F1: {f1_score(y_te, pred, average='macro'):.3f}   <- your number to beat on Day 4")

# Keep the test predictions so Day 6 can compare RF and CNN wafer by wafer
Path("models").mkdir(exist_ok=True)
np.savez_compressed("models/rf_test_pred.npz", idx_te=idx_te, y_true=y_te, y_pred=pred)

# %%
fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(y_te, pred, normalize="true", ax=ax,
                                        cmap="Blues", values_format=".2f",
                                        xticks_rotation=45, colorbar=False)
ax.set_title("Random forest baseline: confusion matrix (row-normalised)")
finish_fig("confusion_rf.png")

# %%
# Which features mattered? Good material for the README.
names = (["fail_frac"] + [f"ring_{k}" for k in range(N_RINGS)]
         + [f"sector_rank_{k}" for k in range(N_SECTORS)] + ["sector_spread"]
         + [f"grid_{i}{j}" for i in range(GRID) for j in range(GRID)] + ["clumpiness"])
imp = pd.Series(rf.feature_importances_, index=names).sort_values()[-15:]
fig, ax = plt.subplots(figsize=(6, 5))
imp.plot.barh(ax=ax, color="#3b6ea5")
ax.set_title("Top 15 feature importances")
finish_fig("feature_importance.png")

# Save the raw confusion counts too, for the Day 6 error analysis
labels_sorted = sorted(np.unique(y))
cm = pd.crosstab(pd.Series(y_te, name="true"), pd.Series(pred, name="pred")).reindex(
    index=labels_sorted, columns=labels_sorted, fill_value=0)
print("\nConfusion matrix (counts, rows = true class):")
print(cm.to_string())
off = cm.where(~np.eye(len(cm), dtype=bool)).stack().sort_values(ascending=False)
print("\nMost common mistakes (true -> predicted):")
print(off.head(8).astype(int))
