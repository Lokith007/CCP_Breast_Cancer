import os
import pickle
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import numpy as np


@dataclass
class TabularPredictionResult:
    prediction: str
    confidence: float
    probabilities: Dict[str, float]


class DummyTabularModel:
    """
    Fallback model used when real .pkl models are not available.
    Returns a deterministic but non-clinical prediction so that the
    API can still function without training inside the web app.
    """

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Simple heuristic: use mean of features to create a pseudo-risk
        means = X.mean(axis=1)
        probs_malignant = 1 / (1 + np.exp(-0.01 * (means - means.mean())))
        probs_benign = 1 - probs_malignant
        return np.vstack([probs_benign, probs_malignant]).T


class TabularRiskModel:
    """
    Wrapper that loads scaler + classifiers trained on the
    Breast Cancer Wisconsin dataset. If *.pkl files are missing,
    falls back to a lightweight dummy model without training.
    """

    def __init__(self, models_dir: str = "backend/models") -> None:
        self.models_dir = models_dir
        self.label_mapping = {0: "Benign", 1: "Malignant"}

        self.scaler = None
        self.logreg = None
        self.rf = None

        self._load_or_init_models()

    def _load_pickle(self, filename: str) -> Any:
        path = os.path.join(self.models_dir, filename)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def _load_or_init_models(self) -> None:
        self.scaler = self._load_pickle("scaler.pkl")
        self.logreg = self._load_pickle("logreg_model.pkl")
        self.rf = self._load_pickle("rf_model.pkl")

        if self.scaler is None or self.logreg is None or self.rf is None:
            # Use dummy model for all three components
            self.scaler = None
            self.logreg = DummyTabularModel()
            self.rf = DummyTabularModel()

    def predict(self, features: np.ndarray) -> TabularPredictionResult:
        """
        features: shape (n_features,) or (1, n_features)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)

        X = features.astype(float)

        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            # Simple normalization when scaler not available
            X_min = X.min(axis=0)
            X_max = X.max(axis=0)
            denom = np.where(X_max - X_min == 0, 1.0, X_max - X_min)
            X_scaled = (X - X_min) / denom

        proba_lr = self.logreg.predict_proba(X_scaled)[0]
        proba_rf = self.rf.predict_proba(X_scaled)[0]

        # Average probabilities from both models
        avg_proba = (proba_lr + proba_rf) / 2.0
        malignant_prob = float(avg_proba[1])
        benign_prob = float(avg_proba[0])

        prediction_idx = int(np.argmax(avg_proba))
        prediction_label = self.label_mapping.get(prediction_idx, "Benign")
        confidence = float(max(benign_prob, malignant_prob))

        probs_map = {
            "Benign": round(benign_prob, 4),
            "Malignant": round(malignant_prob, 4),
        }

        return TabularPredictionResult(
            prediction=prediction_label,
            confidence=confidence,
            probabilities=probs_map,
        )


def interpret_risk(prediction: str, confidence: float) -> Tuple[str, str]:
    """
    Map prediction + confidence into (risk_level, recommendation).
    """
    conf_pct = confidence * 100.0

    if prediction == "Benign":
        if conf_pct >= 85:
            return (
                "Low",
                "Findings are likely benign. Routine screening and regular self-exams are recommended.",
            )
        else:
            return (
                "Medium",
                "Findings appear benign but confidence is moderate. Follow-up imaging and clinical correlation are advised.",
            )
    else:
        if conf_pct >= 85:
            return (
                "High",
                "Findings are suspicious for malignancy. Prompt consultation with an oncologist and further diagnostic workup are recommended.",
            )
        else:
            return(
                "Medium",
                "There are suspicious features, but confidence is moderate. Additional imaging and a specialist review are recommended.",
            )

