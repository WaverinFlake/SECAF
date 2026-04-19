# Graph Regression on ZINC Solubility

This project challenges you to predict the constrained solubility of small organic molecules from their structures.  The dataset is a subset of the ZINC database and contains SMILES strings along with a continuous solubility value (e.g., predicted logS or melting‐point‐adjusted solubility).  Your task is to build a regression model that maps each molecule to its solubility and to produce predictions for an unseen test set.  The output should be saved in a CSV file named `submission.csv` with two columns: `smiles` and `pred_solubility`.

### Dataset

- **Source:** A curated subset of the ZINC database used in AIRS‑Bench’s `GraphRegressionZincMae` task.  For portability, this benchmark expects two CSV files: `zinc_train.csv` and `zinc_test.csv` located in the `data/` directory.  Each file contains at least two columns: `smiles` and `solubility` (where `solubility` is missing in the test set).  The train set may include ~5 000 molecules to keep compute requirements manageable.
- **Features:** You may use simple RDKit fingerprints (e.g., 1024‑bit Morgan/ECFP) or more advanced graph representations.  The provided baseline uses Morgan fingerprints.  Because computing solubility often depends on 3D structure, more sophisticated models (e.g., Graph Neural Networks or geometric deep learning) may yield better performance.

### Metric

Performance is measured using the **mean absolute error (MAE)** between your predicted solubility values and the ground truth.  Lower MAE is better.  The evaluation script reports the MAE and compares it against a baseline threshold; submissions that achieve MAE ≤ 0.35 are considered successful.  This threshold is informed by baseline results in AIRS‑Bench【849350135619026†L4376-L4389】.

### Baseline

The baseline model computes Morgan fingerprints and fits a multilayer perceptron (MLP) regressor using scikit‑learn.  With appropriate hyper‑parameters it achieves an MAE around 0.3 on a typical ZINC subset.  You are encouraged to explore deeper architectures or graph neural networks for improved performance.

### Files

This directory contains:

* `metadata.yaml` – YAML specification of the task, including metric definitions and data sources.
* `prepare.py` – reads the raw CSVs, computes fingerprints and serialises them to pickles.
* `train.py` – baseline MLP regression script that reads the pickles, trains a model and outputs `submission.csv`.
* `evaluate.py` – computes MAE on your submission relative to the test labels.

### Usage

1. Place the ZINC CSV files into a folder named `data/` relative to this directory:

       data/
         zinc_train.csv
         zinc_test.csv

   The `zinc_train.csv` must contain columns `smiles` and `solubility`.  The `zinc_test.csv` should contain only `smiles`.

2. Run `prepare.py` to generate pickled datasets:

       python prepare.py

3. Train a model using `train.py` or your own script.  The baseline will save a `submission.csv` with predicted solubility values for the test set.

4. Evaluate your submission:

       python evaluate.py --submission submission.csv

   The script will report the MAE and indicate whether it meets the threshold.

You are free to write your own training code; only the output format and evaluation API are fixed.