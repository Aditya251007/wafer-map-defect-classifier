# %% [markdown]
# # Wafer Map Defect Classifier — Days 4–5: Small CNN
#
# Input: wafers_32.npz from wafer_baseline.py (35,519 wafer maps, 32x32, values 0/1/2).
# Goal: beat the random-forest baseline (macro F1 = 0.773) on the *same* test set.
#
# Runs on CPU (~1–1.5 min per epoch on a laptop). Quick check that everything works:
#   .\.venv\Scripts\python.exe wafer_cnn.py --quick
# Full training:
#   .\.venv\Scripts\python.exe wafer_cnn.py
#
# Requirements: numpy, pandas, matplotlib, scikit-learn, torch (CPU build)

# %%
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

INTERACTIVE = hasattr(sys, "ps1") or "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")   # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score

FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
RF_MACRO_F1 = 0.773          # baseline from wafer_baseline.py (Day 3)
QUICK = "--quick" in sys.argv  # smoke test: tiny run to check the code works

EPOCHS = 2 if QUICK else 1000
PATIENCE = 200               # stop if validation macro F1 hasn't improved for this many epochs
BATCH = 128
LR = 1e-3

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count())   # use every CPU core (default is only half)


def finish_fig(filename: str) -> None:
    """Save the current figure to figures/; only show it in an interactive session."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    if INTERACTIVE:
        plt.show()
    plt.close()


# %% [markdown]
# ## Data: same split as the baseline
# `train_test_split` shuffles using only the number of rows, the labels (for
# stratification) and the seed. Splitting row *indices* with the same settings as
# the baseline therefore gives exactly the same test wafers, so the two macro F1
# scores are a fair comparison. A further 10% of the training set is held out as a
# *validation* set: we pick the best epoch with it, and never look at the test set
# until the very end.

# %%
d = np.load("wafers_32.npz", allow_pickle=True)
X_img, y_str = d["X"], d["y"].astype(str)
classes = sorted(np.unique(y_str))                     # same order as sklearn uses
y = np.array([classes.index(c) for c in y_str])        # class name -> number 0..8

idx = np.arange(len(y))
idx_trval, idx_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
idx_tr, idx_va = train_test_split(idx_trval, test_size=0.1, stratify=y[idx_trval],
                                  random_state=SEED)
if QUICK:
    idx_tr, idx_va = idx_tr[:2000], idx_va[:500]
print(f"train {len(idx_tr):,} | val {len(idx_va):,} | test {len(idx_te):,}")


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """0/1/2 map -> 2 channels: channel 0 = 'is this die on the wafer?',
    channel 1 = 'did this die fail?'. Separate yes/no channels are easier for a
    CNN than one channel where 'fail' (2) is numerically 'twice as good' as 1."""
    imgs = torch.from_numpy(imgs)
    return torch.stack([(imgs > 0), (imgs == 2)], dim=1).float()   # (N, 2, 32, 32)


X_all = to_tensor(X_img)
y_all = torch.from_numpy(y)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random 90-degree rotation + random flip of each wafer in the batch.
    A Center or Scratch defect is the same defect however the wafer was
    oriented, so this gives the network 8 'free' versions of every training
    wafer and teaches it that orientation doesn't matter."""
    x = x.clone()
    k = torch.randint(0, 4, (len(x),))
    for r in range(1, 4):
        m = k == r
        if m.any():
            x[m] = torch.rot90(x[m], r, dims=(2, 3))
    flip = torch.rand(len(x)) < 0.5
    x[flip] = torch.flip(x[flip], dims=(3,))
    return x


# %% [markdown]
# ## Model
# Three conv blocks. Each conv layer slides small 3x3 filters over the map; early
# layers learn things like "short line of failing dies", later layers combine
# them into "ring", "blob near the edge", etc. MaxPool halves the size each time
# (32 -> 16 -> 8 -> 4).
#
# At the end we *flatten* the 4x4 grid instead of averaging it away
# (global average pooling), because the position of the defect is what
# separates Edge-Loc from Loc, and Center from Donut.

# %%
def conv_block(c_in: int, c_out: int, n_convs: int) -> nn.Sequential:
    layers = []
    for i in range(n_convs):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1),
                   nn.BatchNorm2d(c_out),     # keeps activations well-scaled -> faster, stabler training
                   nn.ReLU()]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class WaferCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(2, 16, 2),     # 32x32 -> 16x16 (few filters here: full-size images are the slowest part)
            conv_block(16, 64, 2),    # 16x16 -> 8x8
            conv_block(64, 128, 1),   # 8x8   -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                     # 128 * 4 * 4 = 2048 numbers
            nn.Dropout(0.4),                  # randomly drop 40% while training -> less overfitting
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes),        # one score ("logit") per class
        )

    def forward(self, x):
        # 'channels_last' stores the numbers in the order the CPU's convolution
        # code reads them fastest. Same values, ~15-25% quicker on CPU.
        x = x.contiguous(memory_format=torch.channels_last)
        return self.classifier(self.features(x))


model = WaferCNN(len(classes)).to(memory_format=torch.channels_last)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# %% [markdown]
# ## Training
# - **Class weights**: same idea as `class_weight="balanced"` in the random forest.
#   A mistake on a rare class (Near-full: 149 wafers) costs more than one on a
#   common class, so the model can't win by ignoring rare classes.
# - **Model selection**: after each epoch we compute macro F1 on the validation
#   set and keep a copy of the best model; training stops early if it stops improving.

# %%
counts = np.bincount(y[idx_tr], minlength=len(classes))
class_w = torch.tensor(len(idx_tr) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=class_w)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)  # lr slowly decays to ~0


@torch.no_grad()
def predict(idxs: np.ndarray) -> np.ndarray:
    model.eval()                      # turns off dropout, uses BatchNorm's running averages
    out = [model(X_all[idxs[i:i + 1024]]).argmax(1) for i in range(0, len(idxs), 1024)]
    return torch.cat(out).numpy()


history = []
best_f1, best_state, bad_epochs = -1.0, None, 0
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    perm = np.random.permutation(idx_tr)
    total_loss = 0.0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        xb, yb = augment(X_all[b]), y_all[b]
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()                # compute how each weight should change
        opt.step()                     # change them a little
        total_loss += loss.item() * len(b)
    sched.step()

    val_f1 = f1_score(y[idx_va], predict(idx_va), average="macro")
    history.append({"epoch": epoch, "train_loss": total_loss / len(perm), "val_macro_f1": val_f1})
    flag = ""
    if val_f1 > best_f1:
        best_f1, best_state, bad_epochs, flag = val_f1, copy.deepcopy(model.state_dict()), 0, "  *best*"
    else:
        bad_epochs += 1
    print(f"epoch {epoch:2d}  loss {total_loss / len(perm):.4f}  val macro F1 {val_f1:.3f}"
          f"  ({time.time() - t0:.0f}s){flag}", flush=True)
    if bad_epochs >= PATIENCE:
        print(f"No improvement for {PATIENCE} epochs, stopping early.")
        break

model.load_state_dict(best_state)
torch.save(best_state, MODEL_DIR / "cnn_best.pt")

# %%
hist = pd.DataFrame(history)
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(hist["epoch"], hist["train_loss"], color="#3b6ea5", label="train loss")
ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="#3b6ea5")
ax2 = ax1.twinx()
ax2.plot(hist["epoch"], hist["val_macro_f1"], color="#d62728", label="val macro F1")
ax2.axhline(RF_MACRO_F1, color="gray", ls="--", lw=1)
ax2.text(hist["epoch"].iloc[0], RF_MACRO_F1 + 0.005, "RF baseline (test)", color="gray", fontsize=8)
ax2.set_ylabel("validation macro F1", color="#d62728")
ax1.set_title("CNN training")
finish_fig("cnn_training.png")

# %% [markdown]
# ## Test set: the final score (looked at once, at the end)

# %%
pred = predict(idx_te)
y_te = y[idx_te]
print(classification_report(y_te, pred, target_names=classes, digits=3, zero_division=0))
cnn_f1 = f1_score(y_te, pred, average="macro")
print(f"CNN macro F1: {cnn_f1:.3f}   (RF baseline: {RF_MACRO_F1:.3f}, "
      f"difference {cnn_f1 - RF_MACRO_F1:+.3f})")

# Keep the test predictions for the Day 6 error analysis
np.savez_compressed(MODEL_DIR / "cnn_test_pred.npz", idx_te=idx_te, y_true=y_te, y_pred=pred,
                    classes=np.array(classes))

fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_predictions(
    [classes[i] for i in y_te], [classes[i] for i in pred], labels=classes,
    normalize="true", ax=ax, cmap="Blues", values_format=".2f",
    xticks_rotation=45, colorbar=False)
ax.set_title("CNN: confusion matrix (row-normalised)")
finish_fig("confusion_cnn.png")
