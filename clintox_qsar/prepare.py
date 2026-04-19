#!/usr/bin/env python
"""
prepare.py

Prepares the ClinTox dataset for model training by computing molecular fingerprints and
serialising the processed data to disk.  The script expects two CSV files in a
`data/` subdirectory: `clintox_train.csv` and `clintox_test.csv`.  Each CSV must
contain the columns `smiles`, `fda_approved` and `ct_tox`.  The output files
`train.pkl` and `test.pkl` will be saved to the project directory and contain
feature matrices (`X`) and label arrays (`y1`, `y2`) for the two tasks.
"""

import os
import sys
import pickle
from typing import Tuple

import pandas as pd

# Try to import RDKit for fingerprint generation.  If unavailable, raise an informative
# error instructing the user to install it.  RDKit is required for computing Morgan
# fingerprints; without it, the task cannot proceed.
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError as e:
    sys.stderr.write(
        "RDKit is required to prepare the ClinTox dataset. Please install RDKit and try again.\n"
    )
    raise

def featurise_smiles(smiles: str, radius: int = 2, n_bits: int = 1024) -> list:
    """Compute a Morgan fingerprint for a single SMILES string.

    Returns a list of integers representing the bit vector.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # In case of invalid SMILES, return a zero vector
        return [0] * n_bits
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return list(fp)


def process_csv(path: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load a CSV file and compute features and labels.

    Parameters
    ----------
    path : str
        Path to the CSV file containing columns `smiles`, `fda_approved`, `ct_tox`.

    Returns
    -------
    X : pd.DataFrame
        DataFrame of shape (n_samples, n_bits) with binary fingerprint features.
    y1 : pd.Series
        Binary labels for FDA approval.
    y2 : pd.Series
        Binary labels for clinical trial toxicity.
    """
    df = pd.read_csv(path)
    if not {"smiles", "fda_approved", "ct_tox"}.issubset(df.columns):
        raise ValueError(
            f"Input CSV {path} must contain columns 'smiles', 'fda_approved' and 'ct_tox'."
        )
    # Compute fingerprints
    smiles_list = df["smiles"].astype(str).tolist()
    fingerprints = [featurise_smiles(s) for s in smiles_list]
    X = pd.DataFrame(fingerprints)
    X.index = df.index
    y1 = df["fda_approved"].astype(int)
    y2 = df["ct_tox"].astype(int)
    smiles_series = pd.Series(smiles_list, index=df.index)
    return X, y1, y2, smiles_series


def main() -> None:
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    train_csv = os.path.join(data_dir, "clintox_train.csv")
    test_csv = os.path.join(data_dir, "clintox_test.csv")
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        sys.stderr.write(
            f"ClinTox CSV files not found. Expected {train_csv} and {test_csv}.\n"
        )
        sys.exit(1)
    # Process training and test sets
    X_train, y_train1, y_train2, smiles_train = process_csv(train_csv)
    X_test, y_test1, y_test2, smiles_test = process_csv(test_csv)
    # Save pickled data
    with open(os.path.join(os.path.dirname(__file__), "train.pkl"), "wb") as f:
        pickle.dump({
            "X": X_train,
            "y_fda": y_train1,
            "y_ct": y_train2,
            "smiles": smiles_train.tolist(),
        }, f)
    with open(os.path.join(os.path.dirname(__file__), "test.pkl"), "wb") as f:
        pickle.dump({
            "X": X_test,
            "y_fda": y_test1,
            "y_ct": y_test2,
            "smiles": smiles_test.tolist(),
        }, f)
    print("Prepared dataset written to train.pkl and test.pkl")

    return


if __name__ == "__main__":
    main()