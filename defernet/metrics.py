"""ECE, reliability diagram, risk-coverage curve, OOD AUROC."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.calibration import calibration_curve


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """ECE: weighted avg gap between confidence and accuracy across bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def plot_reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    title: str = "Reliability Diagram",
    save_path: str = None,
):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    fraction_of_positives, mean_predicted_value = calibration_curve(
        correct, confidences, n_bins=15, strategy="quantile"
    )
    ece = expected_calibration_error(probs, labels)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(mean_predicted_value, fraction_of_positives, "b-o", label=f"Model (ECE={ece:.3f})")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Fraction of correct predictions")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_risk_coverage_curve(
    combined_scores: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    save_path: str = None,
):
    """
    Risk (error rate) vs coverage (fraction retained).
    Ideal model hugs the bottom-right — low error even at high coverage.
    """
    sorted_idx = np.argsort(combined_scores)
    n = len(combined_scores)
    coverages, errors = [], []

    for k in range(10, n + 1, max(1, n // 100)):
        retained = sorted_idx[:k]
        error = 1.0 - (predictions[retained] == labels[retained]).mean()
        coverages.append(k / n)
        errors.append(error)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverages, errors, "b-", linewidth=2)
    ax.axhline(y=1.0 - (predictions == labels).mean(), color="r", linestyle="--",
               label="Unselective accuracy")
    ax.set_xlabel("Coverage (fraction of predictions retained)")
    ax.set_ylabel("Error rate")
    ax.set_title("Risk-Coverage Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def ood_auroc(
    in_dist_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> float:
    """AUROC for OOD detection — higher uncertainty on OOD inputs = higher score."""
    scores = np.concatenate([in_dist_scores, ood_scores])
    labels = np.concatenate([
        np.zeros(len(in_dist_scores)),
        np.ones(len(ood_scores))
    ])
    return float(roc_auc_score(labels, scores))


def macro_auroc(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Macro-averaged one-vs-rest AUROC — better summary than accuracy on imbalanced data."""
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    return float(roc_auc_score(y_bin, probs, multi_class="ovr", average="macro"))
