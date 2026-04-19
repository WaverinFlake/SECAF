#!/usr/bin/env python
"""
prepare.py

Prepare the ZINC solubility dataset for graph regression.  The script expects
two CSV files in a `data/` subdirectory: `zinc_train.csv` and `zinc_test.csv`.
The training CSV must contain columns `smiles` and `solubility`; the test CSV
must contain `smiles` only.  The script computes Morgan fingerprints for each
molecule and serialises the feature matrices and labels into pickled files
`train.pkl` and `test.pkl`.
"""

import os
import sys
import pickle
from typing import Tuple

import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    sys.stderr.write(
        "RDKit is required to prepare the ZINC dataset. Please install RDKit and try again.\n"
    )
    raise


def featurise_smiles(smiles: str, radius: int = 2, n_bits: int = 1024) -> list:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [0] * n_bits
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return list(fp)


def process_train_csv(path: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(path)
    if not {"smiles", "solubility"}.issubset(df.columns):
        raise ValueError(
            f"Training CSV {path} must contain columns 'smiles' and 'solubility'."
        )
    smiles_list = df["smiles"].astype(str).tolist()
    fingerprints = [featurise_smiles(s) for s in smiles_list]
    X = pd.DataFrame(fingerprints)
    X.index = df.index
    y = df["solubility"].astype(float)
    smiles_series = pd.Series(smiles_list, index=df.index)
    return X, y, smiles_series


def process_test_csv(path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if "smiles" not in df.columns:
        raise ValueError(
            f"Test CSV {path} must contain a 'smiles' column."
        )
    smiles_list = df["smiles"].astype(str).tolist()
    fingerprints = [featurise_smiles(s) for s in smiles_list]
    X = pd.DataFrame(fingerprints)
    X.index = df.index
    smiles_series = pd.Series(smiles_list, index=df.index)
    return X, smiles_series


def main() -> None:
    here = os.path.dirname(__file__)
    data_dir = os.path.join(here, "data")
    train_csv = os.path.join(data_dir, "zinc_train.csv")
    test_csv = os.path.join(data_dir, "zinc_test.csv")
    if not os.path.exists(train_csv) or not os.path.exists(test_csv):
        sys.stderr.write(
            f"Dataset files not found. Expected {train_csv} and {test_csv}.\n"
        )
        sys.exit(1)
    X_train, y_train, smiles_train = process_train_csv(train_csv)
    X_test, smiles_test = process_test_csv(test_csv)
    # Serialize
    with open(os.path.join(here, "train.pkl"), "wb") as f:
        pickle.dump({"X": X_train, "y": y_train, "smiles": smiles_train.tolist()}, f)
    with open(os.path.join(here, "test.pkl"), "wb") as f:
        pickle.dump({"X": X_test, "smiles": smiles_test.tolist()}, f)
    print("Prepared ZINC dataset written to train.pkl and test.pkl")


if __name__ == "__main__":
    main()