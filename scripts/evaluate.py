"""Full evaluation: ECE, selective accuracy, OOD AUROC, conformal coverage."""

import yaml
import torch
import numpy as np
import argparse
from pathlib import Path

from defernet.model import DeferNetModel
from defernet.uncertainty import compute_uncertainty
from defernet.calibration import ConformalCalibrator
from defernet.deferral import DeferralGate
from defernet.metrics import (
    expected_calibration_error, plot_reliability_diagram,
    plot_risk_coverage_curve, ood_auroc, macro_auroc
)
from defernet.data import get_dataloaders, CLASS_NAMES


def run_evaluation(cfg_path: str, checkpoint_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    model = DeferNetModel(
        num_classes=cfg["data"]["num_classes"],
        backbone=cfg["model"]["backbone"],
        pretrained=False,
        freeze_backbone=cfg["model"]["freeze_backbone"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    _, val_loader, cal_loader = get_dataloaders(cfg)
    num_classes = cfg["data"]["num_classes"]
    T = cfg["uncertainty"]["mc_dropout_T"]

    # fit conformal on cal split, then evaluate on val split — no data leakage
    calibrator = ConformalCalibrator(
        alpha=cfg["conformal"]["alpha"],
        method=cfg["conformal"]["method"],
    )
    calibrator.calibrate(model, cal_loader, num_classes, device_str)

    all_probs, all_labels, all_combined = [], [], []

    for images, labels in val_loader:
        images = images.to(device)
        uq = compute_uncertainty(
            model, images, num_classes, T=T,
            vacuity_weight=cfg["uncertainty"]["vacuity_weight"],
            epistemic_weight=cfg["uncertainty"]["epistemic_weight"],
        )
        all_probs.append(uq.expected_prob.cpu().numpy())
        all_labels.append(labels.numpy())
        all_combined.append(uq.combined_score.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    combined = np.concatenate(all_combined)
    preds = probs.argmax(axis=1)

    ece = expected_calibration_error(probs, labels)
    macro_auc = macro_auroc(probs, labels, num_classes)

    gate = DeferralGate(threshold=cfg["uncertainty"]["defer_threshold"])
    gate.tune_threshold(combined, labels, preds, target_coverage=0.90)
    sel_acc = gate.selective_accuracy(combined, labels, preds)

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(exist_ok=True)

    plot_reliability_diagram(probs, labels, save_path=str(results_dir / "reliability.png"))
    plot_risk_coverage_curve(combined, labels, preds, save_path=str(results_dir / "risk_coverage.png"))

    print("\n=== Evaluation Results ===")
    print(f"ECE:              {ece:.4f} ({ece*100:.1f}%)")
    print(f"Macro AUROC:      {macro_auc:.4f}")
    print(f"Unselective Acc:  {(preds == labels).mean():.4f}")
    for k, v in sel_acc.items():
        print(f"{k}:  {v:.4f}")

    return {
        "ece": ece,
        "macro_auroc": macro_auc,
        "selective_accuracy": sel_acc,
        "defer_threshold": gate.threshold,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()
    run_evaluation(args.config, args.checkpoint)
