# Wafer Map Defect Classifier (WM-811K)

> 🚧 Work in progress: one-week portfolio project. Full write-up coming on Day 7.

Classifies semiconductor wafer maps into defect patterns (Center, Donut, Edge-Loc,
Edge-Ring, Loc, Near-full, Random, Scratch, none). It starts with a random-forest
baseline on hand-made spatial features, then a small CNN.

## Data
WM-811K (`LSWMD.pkl`) from Kaggle. It's not in this repo because of its size (~2 GB).
Download it and put it in the project folder.

## Quick start
```bash
pip install -r requirements.txt
python wafer_baseline.py
```

## Results
_TBD_

## Figures
_TBD_ (see `figures/`)
