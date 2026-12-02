# Project 4 — eigenfaces, face recognition, face identification

**Report:** `report.md` (summary at the top). **Everything runs from one notebook:** `project4.ipynb` (outputs already included).
Code: `code/p4lib.py` (PCA, classifiers, cross-validation), `code/prepare_data.py` (unzip + download non-face images).

## Run it

```bash
cd p4_solution
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
#   if `venv` complains about ensurepip:  python3 -m venv --without-pip .venv && pip --python .venv/bin/python install -r requirements.txt
.venv/bin/python code/prepare_data.py        # once: unzips data/att_faces.zip, downloads Fashion-MNIST + MedNIST (checksummed)
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace project4.ipynb    # ~2 min
```

Or open `project4.ipynb` in Jupyter and "Run all". Put `att_faces.zip` in `data/` first.
Settings are at the top of the notebook: `SEED = 0` (main experiment), `N_SEEDS = 20`, `RUN_MULTI` (set `False` to skip the 20-split check).

Outputs: `figures/*.png`, `results/results.json` (all numbers), `results/split_seed0.json` (exact split), `results/multiseed.json`.
