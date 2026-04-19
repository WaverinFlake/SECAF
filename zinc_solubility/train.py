#!/usr/bin/env python
"""
train.py

Baseline regression training for the ZINC solubility prediction task.  This script
loads processed data from `train.pkl` and `test.pkl`, fits a multilayer
perceptron regressor on Morgan fingerprints and outputs predictions for the
test set to `submission.csv`.  Feel free to modify this script or replace it
entirely with your own training code; only the output format is fixed.
"""

import os
import pickle
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def load_data() -> tuple:
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "train.pkl"), "rb") as f:
        train = pickle.load(f)
    with open(os.path.join(here, "test.pkl"), "rb") as f:
        test = pickle.load(f)
    X_train = train["X"]
    y_train = train["y"]
    smiles_train = train["smiles"]
    X_test = test["X"]
    smiles_test = test["smiles"]
    return X_train, y_train, X_test, smiles_train, smiles_test


def train_and_predict(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> list:
    # Split into training and validation for early stopping
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    scaler = StandardScaler(with_mean=False)
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    # Define an MLP regressor; adjust hidden layers and learning rate for better performance
    mlp = MLPRegressor(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42,
    )
    mlp.fit(X_tr_scaled, y_tr)
    # Evaluate on validation set for logging
    val_pred = mlp.predict(X_val_scaled)
    val_mae = mean_absolute_error(y_val, val_pred)
    print(f"Validation MAE: {val_mae:.4f}")
    # Predict on test set
    pred_test = mlp.predict(X_test_scaled)
    return pred_test.tolist()


def main() -> None:
    X_train, y_train, X_test, smiles_train, smiles_test = load_data()
    print(f"Loaded {len(X_train)} training samples and {len(X_test)} test samples.")
    pred_test = train_and_predict(X_train, y_train, X_test)
    submission = pd.DataFrame({
        "smiles": smiles_test,
        "pred_solubility": pred_test,
    })
    submission.to_csv("submission.csv", index=False)
    print("Saved predictions to submission.csv")


if __name__ == "__main__":
    main()