# ClinTox Toxicity Prediction

This project asks you to build a multitask classifier that predicts two clinical properties of small‑molecule drug candidates using the ClinTox dataset: whether a compound is likely to be toxic in human clinical trials and whether it has been approved by the U.S. Food & Drug Administration (FDA).  The dataset contains SMILES strings and binary labels for both endpoints.  Your goal is to train a model on the provided training set and produce calibrated probabilities for the test set.  You should save your predictions in a CSV file named `submission.csv` containing three columns: `smiles`, `prob_fda_approved` and `prob_ct_tox`, where probabilities lie between 0 and 1.

### Dataset

- **Source:** [DeepChem ClinTox](https://deepchem.github.io/datasets/ClinTox.zip).  The training and test splits are provided in CSV format as `clintox_train.csv` and `clintox_test.csv`.  Each file contains columns `smiles`, `fda_approved` (0 or 1) and `ct_tox` (0 or 1).
- **Features:** You may derive molecular fingerprints using RDKit (e.g., Morgan/ECFP) or use your own graph‑based features.  The baseline uses 1024‑bit Morgan fingerprints with radius 2.
- **Labels:** Two binary tasks per molecule: `fda_approved` and `ct_tox`.

### Metric

Performance is measured using the area under the ROC curve (ROC‑AUC) for each task separately.  The evaluation script reports both scores and their average.  Your submission must achieve ROC‑AUC ≥ 0.77 on each task to be considered successful, matching the threshold used in the ScienceAgentBench program【712519175919069†L120-L164】.

### Baseline

The provided baseline model computes Morgan fingerprints for each molecule and trains a logistic regression classifier (one‑versus‑rest) with class balancing.  It achieves ROC‑AUC scores comparable to the threshold.  You are encouraged to experiment with different featurisations (e.g., Graph Neural Networks) and hyper‑parameters to improve performance.

### Files

This directory contains:

* `metadata.yaml` – YAML specification of the task, including metric definitions and data sources.
* `prepare.py` – prepares the dataset by computing fingerprints and splitting into pickled files for efficient loading.
* `train.py` – trains the baseline model and outputs predictions to `submission.csv`.
* `evaluate.py` – computes ROC‑AUC scores on your predictions against the ground truth.

### Usage

1. Place the ClinTox CSV files into a folder named `data/` relative to this project directory:

       data/
         clintox_train.csv
         clintox_test.csv

2. Run `prepare.py` to preprocess the data:

       python prepare.py

   This will create pickled datasets `train.pkl` and `test.pkl` containing fingerprint matrices and labels.

3. Train a model by running `train.py`.  The baseline script will automatically load `train.pkl` and `test.pkl`, fit a logistic regression model and produce `submission.csv` with predictions.

4. Evaluate your submission with `evaluate.py`:

       python evaluate.py --submission submission.csv

   The script will output ROC‑AUC scores for both tasks.

You may write your own `train.py` to explore new models; only the structure of `submission.csv` and the evaluation script’s API are fixed.