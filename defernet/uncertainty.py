"""Uncertainty extraction from evidential and MC-Dropout outputs."""

import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class UncertaintyResult:
    expected_prob: torch.Tensor      # [B, K] predicted class probabilities
    vacuity: torch.Tensor            # [B] total uncertainty (lack of evidence)
    dissonance: torch.Tensor         # [B] conflicting evidence across classes
    alpha: torch.Tensor              # [B, K] Dirichlet concentration params
    mc_mean: torch.Tensor            # [B, K] MC-Dropout mean
    mc_epistemic: torch.Tensor       # [B] MC-Dropout epistemic uncertainty
    combined_score: torch.Tensor     # [B] final uncertainty score for deferral


def extract_evidential_uncertainty(
    logits: torch.Tensor,
    num_classes: int,
) -> dict:
    """Derive vacuity and dissonance from raw evidential logits."""
    alpha = F.softplus(logits) + 1.0
    S = alpha.sum(dim=1, keepdim=True)

    expected_prob = alpha / S
    vacuity = num_classes / S.squeeze(1)  # K/S approaches 1 when total evidence is low

    # dissonance captures belief conflict — high when evidence is spread across classes
    belief = (alpha - 1.0) / S
    diss_num = torch.zeros(alpha.shape[0], device=alpha.device)
    diss_denom = torch.zeros(alpha.shape[0], device=alpha.device) + 1e-8

    for i in range(num_classes):
        for j in range(num_classes):
            if i != j:
                b_i = belief[:, i]
                b_j = belief[:, j]
                # balance factor is small when beliefs are very different
                balance = 1.0 - torch.abs(b_i - b_j) / (b_i + b_j + 1e-8)
                diss_num += b_i * balance
                diss_denom += b_i

    dissonance = diss_num / diss_denom

    return {
        "alpha": alpha,
        "expected_prob": expected_prob,
        "vacuity": vacuity,
        "dissonance": dissonance,
    }


def mc_dropout_inference(
    model: torch.nn.Module,
    x: torch.Tensor,
    T: int = 30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run T stochastic forward passes — model.train() keeps dropout active."""
    model.train()
    preds = []
    with torch.no_grad():
        for _ in range(T):
            logits = model(x, head="mc")
            preds.append(F.softmax(logits, dim=1))
    model.eval()

    preds = torch.stack(preds)  # [T, B, K]
    mean_pred = preds.mean(0)
    epistemic = preds.var(0).sum(1)  # total predictive variance across classes

    return mean_pred, epistemic


def compute_uncertainty(
    model: torch.nn.Module,
    x: torch.Tensor,
    num_classes: int,
    T: int = 30,
    vacuity_weight: float = 0.5,
    epistemic_weight: float = 0.5,
) -> UncertaintyResult:
    """Combined evidential + MC-Dropout uncertainty for a batch of images."""
    model.eval()

    with torch.no_grad():
        ev_logits = model(x, head="evidential")
    ev = extract_evidential_uncertainty(ev_logits, num_classes)

    mc_mean, mc_epistemic = mc_dropout_inference(model, x, T=T)

    # rough normalization — max variance for K-class uniform is K * 0.25
    max_mc = num_classes * 0.25
    mc_norm = (mc_epistemic / max_mc).clamp(0.0, 1.0)

    combined = vacuity_weight * ev["vacuity"] + epistemic_weight * mc_norm

    return UncertaintyResult(
        expected_prob=ev["expected_prob"],
        vacuity=ev["vacuity"],
        dissonance=ev["dissonance"],
        alpha=ev["alpha"],
        mc_mean=mc_mean,
        mc_epistemic=mc_epistemic,
        combined_score=combined,
    )
