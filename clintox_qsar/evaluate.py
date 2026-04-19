#!/usr/bin/env python
"""
evaluate.py

Evaluation script for the ClinTox multitask classification task.  Given a
submission file and the test labels, it computes the ROC‑AUC for FDA approval
and clinical trial toxicity.  The script outputs the scores and exits with
status code 0 if both scores exceed the threshold defined in metadata, or
status code 1 otherwise.

Usage:
    python evaluate.py --submission submission.csv
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import yaml


def load_ground_truth() -> tuple:
    """Load test labels from test.pkl."""
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "test.pkl"), "rb") as f:
        test = pickle.load(f)
    y_fda = np.array(test["y_fda"])
    y_ct = np.array(test["y_ct"])
    smiles = np.array(test["smiles"])
    return smiles, y_fda, y_ct


def load_metadata() -> dict:
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "metadata.yaml"), "r") as f:
        return yaml.safe_load(f)


def evaluate_submission(submission_path: str) -> None:
    # Load ground truth
    smiles_gt, y_fda, y_ct = load_ground_truth()
    # Load submission
    df_sub = pd.read_csv(submission_path)
    # Check required columns
    required_cols = {"smiles", "prob_fda_approved", "prob_ct_tox"}
    if not required_cols.issubset(df_sub.columns):
        raise ValueError(
            f"Submission must contain columns {required_cols}. Found {df_sub.columns}"    
        )
    # Align order: ensure submission contains same SMILES as ground truth in same order
    if not np.array_equal(df_sub["smiles"].astype(str).values, smiles_gt.astype(str)):
        raise ValueError(
            "SMILES in submission do not match ground truth or are out of order."
        )
    # Convert probabilities to float
    prob_fda = df_sub["prob_fda_approved"].astype(float).values
    prob_ct = df_sub["prob_ct_tox"].astype(float).values
    # Compute ROC‑AUC for each task
    auc_fda = roc_auc_score(y_fda, prob_fda)
    auc_ct = roc_auc_score(y_ct, prob_ct)
    # Load thresholds from metadata
    meta = load_metadata()
    th_fda = meta["metric"]["thresholds"]["fda_approved"]
    th_ct = meta["metric"]["thresholds"]["ct_tox"]
    print(f"ROC‑AUC FDA_APPROVED: {auc_fda:.4f} (threshold {th_fda})")
    print(f"ROC‑AUC CT_TOX: {auc_ct:.4f} (threshold {th_ct})")
    # Determine pass/fail
    if auc_fda >= th_fda and auc_ct >= th_ct:
        print("Result: PASS")
        sys.exit(0)
    else:
        print("Result: FAIL")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ClinTox submission")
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