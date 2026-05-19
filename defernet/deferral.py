"""Selective deferral gate — decides when to hand off to a human."""

import torch
import numpy as np
from defernet.uncertainty import UncertaintyResult


class DeferralGate:
    """
    Threshold-based deferral: defer when combined uncertainty > tau.
    Tau is tuned on the validation set to hit a target coverage.
    """

    def __init__(self, threshold: float = 0.35):
        self.threshold = threshold

    def should_defer(self, uncertainty: UncertaintyResult) -> torch.Tensor:
        """Returns boolean tensor [B] — True means defer to dermatologist."""
        return uncertainty.combined_score > self.threshold

    def tune_threshold(
        self,
        combined_scores: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
        target_coverage: float = 0.90,
    ) -> float:
        """
        Find tau such that the model retains exactly target_coverage fraction of inputs.
        Samples with score above tau get deferred.
        """
        sorted_idx = np.argsort(combined_scores)
        n_retain = int(len(combined_scores) * target_coverage)
        retained_idx = sorted_idx[:n_retain]

        # threshold is the score of the last retained sample
        self.threshold = float(combined_scores[sorted_idx[n_retain - 1]])
        retained_acc = (predictions[retained_idx] == labels[retained_idx]).mean()

        print(f"Tuned threshold: {self.threshold:.4f}")
        print(f"Coverage: {target_coverage:.0%}, Retained accuracy: {retained_acc:.4f}")
        return self.threshold

    def selective_accuracy(
        self,
        combined_scores: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
    ) -> dict:
        """Selective accuracy at 100/90/80/70% coverage — main eval table."""
        results = {}
        for coverage in [1.00, 0.90, 0.80, 0.70]:
            n_retain = int(len(combined_scores) * coverage)
            sorted_idx = np.argsort(combined_scores)
            retained = sorted_idx[:n_retain]
            acc = (predictions[retained] == labels[retained]).mean() if n_retain > 0 else 0.0
            results[f"acc@{int(coverage*100)}cov"] = float(acc)
        return results
