"""Dirichlet evidential loss for classification (Sensoy et al., NeurIPS 2018)."""

import torch
import torch.nn.functional as F


def kl_divergence_dirichlet(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    """KL( Dir(alpha) || Dir(1,...,1) ) per sample — closed form."""
    ones = torch.ones_like(alpha)
    S_alpha = alpha.sum(dim=1, keepdim=True)
    S_ones = torch.tensor(float(num_classes), device=alpha.device)

    kl = (
        torch.lgamma(S_alpha).squeeze(1)
        - torch.lgamma(S_ones)
        - torch.lgamma(alpha).sum(dim=1)
        + torch.lgamma(ones).sum(dim=1)
        + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(S_alpha))).sum(dim=1)
    )
    return kl


def evidential_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    epoch: int,
    num_classes: int,
    annealing_step: int = 10,
) -> torch.Tensor:
    """
    NLL-Dirichlet + annealed KL regularizer. See Eq. 4 in the paper.

    logits are raw outputs — softplus + 1 is applied here to get alpha >= 1.
    KL weight ramps linearly from 0 to 1 over annealing_step epochs so the
    model can form beliefs before we start penalizing vacuity.
    """
    y = F.one_hot(labels, num_classes).float()

    # concentrations must be >= 1 so the Dirichlet is well-defined
    alpha = F.softplus(logits) + 1.0
    S = alpha.sum(dim=1, keepdim=True)

    # expected log-likelihood under the Dirichlet predictive
    nll = (y * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)

    # zero out GT class evidence before KL — we only penalize off-class vacuity
    annealing_coef = min(1.0, epoch / max(annealing_step, 1))
    alpha_hat = y + (1.0 - y) * alpha
    kl = kl_divergence_dirichlet(alpha_hat, num_classes)

    loss = (nll + annealing_coef * kl).mean()
    return loss
