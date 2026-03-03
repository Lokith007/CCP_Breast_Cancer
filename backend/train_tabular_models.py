"""
Offline training script for tabular models.

This script:
- Loads the Breast Cancer Wisconsin dataset from data.csv
- Trains a Logistic Regression and Random Forest classifier
- Persists the scaler and models as .pkl files under backend/models/

IMPORTANT:
- Run this script manually (e.g. `python backend/train_tabular_models.py`)
  BEFORE starting the Flask server if you want to use real trained models.
- The web application itself never trains; it only performs inference.
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "backend", "models")


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_PATH)

    # Map diagnosis: M -> 1 (Malignant), B -> 0 (Benign)
    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})

    # Drop non-feature columns (id, diagnosis)
    X = df.drop(columns=["id", "diagnosis"]).values
    y = df["diagnosis"].values
    return X, y


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=500, solver="lbfgs")
    logreg.fit(X_train_scaled, y_train)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
    )
    rf.fit(X_train_scaled, y_train)

    # Simple evaluation printed to console
    train_acc_lr = logreg.score(X_train_scaled, y_train)
    test_acc_lr = logreg.score(X_test_scaled, y_test)
    train_acc_rf = rf.score(X_train_scaled, y_train)
    test_acc_rf = rf.score(X_test_scaled, y_test)

    print(f"Logistic Regression accuracy: train={train_acc_lr:.3f}, test={test_acc_lr:.3f}")
    print(f"Random Forest accuracy:      train={train_acc_rf:.3f}, test={test_acc_rf:.3f}")

    # Persist artifacts
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODELS_DIR, "logreg_model.pkl"), "wb") as f:
        pickle.dump(logreg, f)
    with open(os.path.join(MODELS_DIR, "rf_model.pkl"), "wb") as f:
        pickle.dump(rf, f)

    print(f"Saved models to: {MODELS_DIR}")


if __name__ == "__main__":
    main()

