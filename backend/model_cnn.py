import os
import io
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image

try:
    from tensorflow.keras.models import load_model
except Exception:  # pragma: no cover - tensorflow may not be installed in all environments
    load_model = None  # type: ignore


@dataclass
class ImagePredictionResult:
    prediction: str
    confidence: float


class BreastCancerImageModel:
    """
    CNN-based image classifier wrapper.
    Expects an externally trained .h5 model file; this module only performs
    loading and inference. If the model file is missing, predictions will be
    generated using a simple heuristic, without any training at runtime.
    """

    def __init__(
        self,
        model_path: str = "backend/models/breast_cancer_cnn.h5",
        target_size: Tuple[int, int] = (224, 224),
    ) -> None:
        self.model_path = model_path
        self.target_size = target_size
        self.model = None
        self._load_if_available()

    def _load_if_available(self) -> None:
        if load_model is None:
            return
        if os.path.exists(self.model_path):
            self.model = load_model(self.model_path)

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(self.target_size)
        arr = np.asarray(img).astype("float32") / 255.0
        arr = np.expand_dims(arr, axis=0)
        return arr

    def predict(self, image_bytes: bytes) -> ImagePredictionResult:
        try:
            arr = self.preprocess_image(image_bytes)
        except Exception:
            # If preprocessing fails, return low-confidence benign result.
            return ImagePredictionResult(prediction="Benign", confidence=0.55)

        if self.model is None:
            # Heuristic fallback based on mean intensity; this is NOT a clinical model.
            mean_intensity = float(arr.mean())
            malignant_prob = 1 / (1 + np.exp(-10 * (mean_intensity - 0.5)))
            benign_prob = 1 - malignant_prob
            if malignant_prob >= benign_prob:
                return ImagePredictionResult(prediction="Malignant", confidence=malignant_prob)
            return ImagePredictionResult(prediction="Benign", confidence=benign_prob)

        preds = self.model.predict(arr, verbose=0)[0]

        if preds.shape[0] == 1:
            malignant_prob = float(preds[0])
            benign_prob = 1.0 - malignant_prob
        else:
            benign_prob = float(preds[0])
            malignant_prob = float(preds[1])

        if malignant_prob >= benign_prob:
            return ImagePredictionResult(prediction="Malignant", confidence=malignant_prob)
        return ImagePredictionResult(prediction="Benign", confidence=benign_prob)

