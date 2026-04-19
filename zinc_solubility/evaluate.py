#!/usr/bin/env python
"""
evaluate.py

Evaluation script for the ZINC solubility prediction task.  Reads ground truth
solubility values and a submission file, computes the mean absolute error (MAE)
and compares it to the baseline threshold defined in `metadata.yaml`.  The
script prints the MAE and indicates whether the submission passes.

Usage:
    python evaluate.py --submission submission.csv
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import yaml


def load_ground_truth() -> tuple:
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "test.pkl"), "rb") as f:
        test = pickle.load(f)
    # In this task, test.pkl does not include labels.  The ground truth should be
    # provided separately, for example in a hidden file or as part of the judge.
    # For demonstration purposes we assume a file `zinc_test_labels.pkl` exists.
    labels_path = os.path.join(here, "zinc_test_labels.pkl")
    if not os.path.exists(labels_path):
        sys.stderr.write(
            "Ground truth labels not found. Expected zinc_test_labels.pkl in this directory.\n"
        )
        sys.exit(1)
    with open(labels_path, "rb") as f:
        gt = pickle.load(f)
    smiles = test["smiles"]
    y_true = gt["y"]
    return smiles, y_true


def load_metadata() -> dict:
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "metadata.yaml"), "r") as f:
        return yaml.safe_load(f)


def evaluate_submission(submission_path: str) -> None:
    smiles_gt, y_true = load_ground_truth()
    df_sub = pd.read_csv(submission_path)
    required_cols = {"smiles", "pred_solubility"}
    if not required_cols.issubset(df_sub.columns):
        raise ValueError(
            f"Submission must contain columns {required_cols}. Found {df_sub.columns}"
        )
    # Check order and SMILES match
    if not np.array_equal(df_sub["smiles"].astype(str).values, np.array(smiles_gt).astype(str)):
        raise ValueError("SMILES in submission do not match ground truth or are out of order.")
    y_pred = df_sub["pred_solubility"].astype(float).values
    mae = mean_absolute_error(y_true, y_pred)
    meta = load_metadata()
    threshold = meta["metric"]["threshold"]
    print(f"Mean Absolute Error: {mae:.4f} (threshold {threshold})")
    if mae <= threshold:
        print("Result: PASS")
        sys.exit(0)
    else:
        print("Result: FAIL")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ZINC solubility submission")
    parser.add_argument(
        "--submission",
        type=str,
        required=True,
        help="Path to submission CSV file with predictions.",
    )
    args = parser.parse_args()
    evaluate_submission(args.submission)


if __name__ == "__main__":
    main()