"""Conformal calibration using MAPIE 1.x split conformal classifier."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from mapie.classification import SplitConformalClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import joblib


class PassthroughClassifier(BaseEstimator, ClassifierMixin):
    """Dummy sklearn wrapper — input to predict_proba is already probabilities."""
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.classes_ = np.arange(num_classes)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X.argmax(axis=1)

    def predict_proba(self, X):
        return X


class ConformalCalibrator:
    def __init__(self, alpha: float = 0.10, method: str = "aps"):
        self.alpha = alpha
        self.method = method
        self.mapie = None

    def calibrate(self, model, cal_loader, num_classes, device):
        from defernet.uncertainty import extract_evidential_uncertainty
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, labels in cal_loader:
                images = images.to(device)
                logits = model(images, head="evidential")
                ev = extract_evidential_uncertainty(logits, num_classes)
                all_probs.append(ev["expected_prob"].cpu().numpy())
                all_labels.append(labels.numpy())

        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels)

        wrapper = PassthroughClassifier(num_classes)
        self.mapie = SplitConformalClassifier(
            estimator=wrapper,
            confidence_level=1.0 - self.alpha,
            prefit=True,
            random_state=42,
        )
        # conformalize needs separate cal data — that's the whole point of the cal split
        self.mapie.conformalize(probs, labels)
        print(f"Conformal calibrator fitted on {len(labels)} calibration samples.")

    def predict(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mapie is None:
            raise RuntimeError("Call calibrate() first.")
        preds, sets = self.mapie.predict(probs)
        if sets.ndim == 3:
            sets = sets[:, :, 0]  # MAPIE sometimes returns [N, K, 1]
        return preds, sets

    def save(self, path: str):
        joblib.dump(self.mapie, path)

    def load(self, path: str):
        self.mapie = joblib.load(path)
