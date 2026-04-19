#!/usr/bin/env python
"""
train.py

Baseline training script for ClinTox multitask classification.  It loads precomputed
fingerprints and labels from `train.pkl` and `test.pkl`, trains a logistic
regression classifier on each task and outputs calibrated probabilities for the
test set to `submission.csv`.  You can modify this script or write your own
training pipeline; only the output format of `submission.csv` must be preserved.
"""

import os
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV


def load_data() -> tuple:
    """Load pickled training and test data.

    Returns
    -------
    X_train : pd.DataFrame
    y_fda : pd.Series
    y_ct : pd.Series
    X_test : pd.DataFrame
    smiles_test : list
    """
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "train.pkl"), "rb") as f:
        train = pickle.load(f)
    with open(os.path.join(here, "test.pkl"), "rb") as f:
        test = pickle.load(f)
    X_train = train["X"]
    y_fda = train["y_fda"]
    y_ct = train["y_ct"]
    X_test = test["X"]
    smiles_test = test["smiles"]
    return X_train, y_fda, y_ct, X_test, smiles_test


def train_and_predict(X_train: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame) -> list:
    """Train a logistic regression classifier and predict probabilities on the test set.

    This function splits the training data into a train/validation set for
    internal calibration and returns probabilities for the positive class.
    """
    # Split into training and validation to calibrate probabilities
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y, test_size=0.2, random_state=42, stratify=y
    )
    # Standardise features
    scaler = StandardScaler(with_mean=False)  # features are sparse binary
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    # Base classifier
    base_clf = LogisticRegression(
        class_weight="balanced", max_iter=500, solver="liblinear"
    )
    # Calibrate probabilities using isotonic regression
    clf = CalibratedClassifierCV(base_estimator=base_clf, method="isotonic", cv="prefit")
    base_clf.fit(X_tr_scaled, y_tr)
    clf.fit(X_val_scaled, y_val)
    # Evaluate on validation for logging
    val_pred = clf.predict_proba(X_val_scaled)[:, 1]
    val_auc = roc_auc_score(y_val, val_pred)
    print(f"Validation ROC‑AUC: {val_auc:.4f}")
    # Predict on test set
    prob_test = clf.predict_proba(X_test_scaled)[:, 1]
    return prob_test.tolist()


def main() -> None:
    X_train, y_fda, y_ct, X_test, smiles_test = load_data()
    print(f"Loaded {len(X_train)} training samples and {len(X_test)} test samples.")
    # Train separate models for each task
    print("Training model for FDA approval...")
    prob_fda = train_and_predict(X_train, y_fda, X_test)
    print("Training model for clinical toxicity...")
    prob_ct = train_and_predict(X_train, y_ct, X_test)
    # Write submission
    submission = pd.DataFrame({
        "smiles": smiles_test,
        "prob_fda_approved": prob_fda,
        "prob_ct_tox": prob_ct,
    })
    submission.to_csv("submission.csv", index=False)
    print("Saved predictions to submission.csv")


if __name__ == "__main__":
    main()