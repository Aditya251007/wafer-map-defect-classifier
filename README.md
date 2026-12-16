# Wafer Map Defect Classifier (WM-811K)

Classifies semiconductor wafer maps into nine defect patterns (Center, Donut, Edge-Loc,
Edge-Ring, Loc, Near-full, Random, Scratch and none) using the public WM-811K dataset.
A random forest on hand-made spatial features is the baseline. A small CNN, trained on
a laptop CPU, beats it.

| Model | Test macro F1 | Test accuracy | Scratch F1 (hardest class) |
|---|---|---|---|
| Random forest on 35 hand-made features | 0.773 | 0.826 | 0.246 |
| **Small CNN (387k parameters)** | **0.886** | **0.912** | **0.777** |

Both models are scored on the **same 7,104 held-out test wafers**. Macro F1 is the
main metric because the classes are very imbalanced (see [Data](#data)).

![Per-class F1: random forest vs CNN](figures/per_class_f1_rf_vs_cnn.png)

---

## Why this matters in a fab

After processing, every die on a wafer is electrically tested (wafer sort). The pass/fail
results form a **wafer map**, and the *spatial pattern* of failing dies often points to
the step that caused it:

- **Center, Donut, Edge-Ring:** radial patterns. These often point to process non-uniformity
  across the wafer, for example in deposition, etch, CMP or thermal steps.
- **Edge-Loc, Loc:** a local cluster, at the edge or inside the wafer. These often come
  from localized contamination, particles or edge handling.
- **Scratch:** a thin line of failures, typically mechanical (handling, CMP).
- **Random, Near-full:** failures spread over the whole wafer, or almost the whole wafer
  failing. Near-full usually means a gross process failure.

A fab produces far too many wafers for engineers to inspect every map by eye. Automatic
classification lets them spot a rising pattern early and route it to the right process
team, before more wafers are affected.

![Example wafer maps for each class](figures/examples_per_class.png)

## Data

[WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (`LSWMD.pkl`, ~2 GB,
not included in this repo): 811,457 real wafer maps from a fab. Each die is 0 = off-wafer,
1 = good or 2 = failing.

- Only **172,950** maps are labelled, and **147,431** of those are "none" (no pattern).
  The rarest class, Near-full, has just 149 wafers.
- I kept all 25,519 defect wafers plus a random 10,000 "none" wafers, giving **35,519
  wafers** in total. Without this, a model could score ~85% accuracy by always answering "none".
- Wafers come in many sizes, so every map is resized to **32×32** with nearest-neighbour
  resizing. That keeps each die strictly 0, 1 or 2, with no in-between values.
- Split: 80/20 train/test, stratified so each class keeps its share, seed 42. The CNN
  also holds out 10% of the training set for validation.

![Class balance](figures/class_balance.png)

**Loading the pickle.** The file was saved with Python 2 and a very old pandas, so a plain
`pd.read_pickle` fails on modern versions. `load_wm811k()` in `wafer_baseline.py` uses a
custom unpickler. It decodes the Python 2 strings with `latin1` and redirects old pandas
module paths (`pandas.indexes.*`) to their current names.

## Approach

### 1. Baseline: hand-made features + random forest (`wafer_baseline.py`)
Each defect type has a spatial signature, so the 35 features describe *where* the failing
dies are:
- overall fail fraction
- fail fraction in 8 concentric **rings**, which separates Center, Donut and Edge-Ring
- fail fraction in 8 angular **sectors**, sorted so a defect at 3 o'clock and one at 9 o'clock look the same
- a coarse 4×4 **grid** of fail density
- a **clumpiness** score: how often a failing die's neighbour also fails

A 300-tree random forest with `class_weight="balanced"` is trained on these features.

![Random forest feature importance](figures/feature_importance.png)

### 2. Small CNN (`wafer_cnn.py`, PyTorch, CPU only)
- **Input:** 2 yes/no channels, "is this die on the wafer?" and "did it fail?". Separate channels
  are easier for the network than a single 0/1/2 map, where "fail" would look like
  "twice as good" as "good".
- **Network:** 3 convolution blocks (16 → 64 → 128 filters), then a fully connected layer with
  dropout. It deliberately uses *flatten* instead of global average pooling, so the model
  knows **where** a defect is. Position is exactly what separates Loc from Edge-Loc and Center from Donut.
- **Augmentation:** random 90° rotations and flips. A wafer's defect class doesn't
  depend on its orientation, so this gives 8× more variety for free.
- **Imbalance:** class-weighted cross-entropy, so a mistake on a rare class costs more.
- **Training:** AdamW with a cosine learning-rate schedule. After each epoch the model is
  scored by validation macro F1, the best epoch is kept, and training stops early once
  there has been no improvement for 200 epochs.

![CNN training curve](figures/cnn_training.png)

Training ran for 909 epochs, about 13 hours at ~53 s per epoch on a laptop CPU. The best
validation score was 0.901 at epoch 709. As the curve shows, most of the gain comes early:

| Training budget | Test macro F1 | Wall time |
|---|---|---|
| 30 epochs | 0.842 | ~25 min |
| 100 epochs (early-stopped at 88) | 0.863 | ~80 min |
| 1000 epochs (early-stopped at 909) | 0.886 | ~13 h |

Validation flattened out at about 0.88–0.90 from roughly epoch 350, while training loss
kept falling. That's the point where extra training mostly helps the model memorise the training set.

## Results

| Class | Test wafers | RF F1 | CNN F1 | Change |
|---|---|---|---|---|
| Scratch | 238 | 0.246 | 0.777 | **+0.530** |
| Loc | 719 | 0.649 | 0.798 | +0.150 |
| Edge-Loc | 1,038 | 0.719 | 0.867 | +0.147 |
| Donut | 111 | 0.777 | 0.897 | +0.120 |
| none | 2,000 | 0.838 | 0.921 | +0.082 |
| Edge-Ring | 1,936 | 0.949 | 0.981 | +0.032 |
| Center | 859 | 0.912 | 0.931 | +0.019 |
| Random | 173 | 0.885 | 0.889 | +0.004 |
| Near-full | 30 | 0.984 | 0.915 | −0.068 |
| **Macro average** | 7,104 | **0.773** | **0.886** | **+0.113** |

- **Scratch** is the big win. A scratch is a thin line covering only a few dies, so it
  barely changes ring or sector fail fractions, and the RF found just 19% of them. The CNN's
  filters can respond to the line's *shape*, and it finds 82%.
- **Near-full** is the only class where the RF is better. The RF has a direct "fraction of dies
  failing" feature, which makes this class almost trivial for it. The difference is 3 wafers
  out of 30, so it's within noise.

| Random forest | CNN |
|---|---|
| ![RF confusion matrix](figures/confusion_rf.png) | ![CNN confusion matrix](figures/confusion_cnn.png) |

## Error analysis (`wafer_analysis.py`)

**Wafer by wafer:** both models are right on 5,631 test wafers. The CNN fixes 847 of the
RF's mistakes and introduces 234 new ones, and both are wrong on 392. For **67%** of those
392, both models give the **same wrong label**. Two models built in completely different
ways agreeing on a "wrong" answer suggests the wafer is ambiguous, or that its label is wrong.

The CNN's most common remaining mistakes are none → Edge-Loc (67), Loc → Edge-Loc (49),
none → Loc (48) and Edge-Loc → none (42). To understand them, I found the largest connected
cluster of failing dies on each wafer and measured its size and its distance from the wafer edge:

![Error diagnostics](figures/error_diagnostics.png)

- **Loc vs Edge-Loc:** in nearly every confused wafer, in *both* directions, the cluster
  touches the wafer edge. Correctly classified Loc clusters sit anywhere up to ~12 dies in
  from the edge. So the mix-ups are "local" defects that reach the rim, which sit right on the
  boundary between the two definitions.
- **none vs a defect:** the largest cluster on a correctly classified "none" wafer is ~6 dies
  (median). On real Loc wafers it's ~28. The confused wafers fall in between, at 8–14 dies.
  There's no sharp size at which random noise becomes a local defect.

Random examples of each mistake make the same point. Many wafers labelled Loc or Edge-Loc
look like scattered noise, and a few look mislabelled:

![Gallery of CNN mistakes](figures/cnn_error_gallery.png)

**Takeaway:** at this point, a large part of the remaining error looks like *label
ambiguity* in the dataset, not model capacity. A bigger network won't fix that. Clearer class
definitions, or relabelling the borderline wafers, would.

## Limitations

- **The test set isn't a real fab's mix.** I kept only 10,000 of the 147k "none" wafers. In
  production, "none" would dominate even more, so the share of defect alarms that are false
  (low precision) would be higher than shown here.
- **One split, one seed.** I haven't measured how much the scores vary between runs.
  Differences of about ±0.01 F1, especially on small classes like Near-full (30 test wafers)
  and Donut (111), shouldn't be over-read.
- **32×32 resizing loses detail.** Large wafers have thousands of dies. Shrinking them can thin out
  or break up a scratch, which partly explains the Scratch ↔ Loc confusions.
- **The labels are noisy**, as shown above, which puts a ceiling on achievable accuracy.
- **No hyperparameter search.** The architecture and settings were chosen once, by reasoning,
  and the CPU-only budget allowed only a few training runs.
- **About 638k unlabelled wafers are unused.**

## Next steps

- **Flag uncertain wafers for review instead of forcing a label.** Use the model's confidence
  to send borderline wafers (like the ones above) to an engineer. That's closer to how this
  would be used in a fab.
- **Run several seeds or cross-validation**, and report error bars on macro F1.
- **Try higher resolution** (64×64) to keep thin scratches intact.
- **Use the unlabelled wafers** with semi-supervised learning or pseudo-labelling.
- **Check what the CNN looks at**, for example with Grad-CAM heat maps.
- **Evaluate on the real class mix**, with all "none" wafers included.

## How to run

Tested with Python 3.12 on Windows 10, CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Download `LSWMD.pkl` from Kaggle into the project folder, then run:

| Step | Command | Time (laptop CPU) | Produces |
|---|---|---|---|
| Explore, preprocess, RF baseline | `python wafer_baseline.py` | ~2–3 min | `wafers_32.npz`, `models/rf_test_pred.npz`, RF figures |
| Train the CNN | `python wafer_cnn.py` | up to ~13 h (see below) | `models/cnn_best.pt`, `models/cnn_test_pred.npz`, CNN figures |
| Error analysis | `python wafer_analysis.py` | seconds | comparison and error figures |

`wafer_cnn.py` is set to the run reported above (`EPOCHS = 1000`, `PATIENCE = 200`). For a
much faster run, set `EPOCHS = 100` and `PATIENCE = 20` at the top of the file. That gives
about 0.863 macro F1 in ~80 minutes. `python wafer_cnn.py --quick` is a 2-epoch smoke test that
checks everything works. All scripts use `seed = 42`.

## Repository layout

```
wafer_baseline.py   Days 1–3: load + explore data, resize to 32×32, features, random forest
wafer_cnn.py        Days 4–5: CNN training and test evaluation
wafer_analysis.py   Day 6: RF vs CNN comparison and error analysis
figures/            every figure in this README
models/             training logs (weights and predictions are rebuilt by the scripts)
requirements.txt
```

## Acknowledgements

Dataset: M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor
Manufacturing*, vol. 28, no. 1, 2015.
