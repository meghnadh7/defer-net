"""Tests for evidential loss function."""

import pytest
import torch
from defernet.loss import evidential_loss, kl_divergence_dirichlet


def test_evidential_loss_returns_scalar():
    logits = torch.randn(8, 7)
    labels = torch.randint(0, 7, (8,))
    loss = evidential_loss(logits, labels, epoch=5, num_classes=7)
    assert loss.shape == ()
    assert loss.item() >= 0


def test_evidential_loss_annealing():
    logits = torch.randn(8, 7)
    labels = torch.randint(0, 7, (8,))
    # KL is zero at epoch 0, full at epoch >= annealing_step — both should be finite
    loss_early = evidential_loss(logits, labels, epoch=0, num_classes=7, annealing_step=10)
    loss_late = evidential_loss(logits, labels, epoch=10, num_classes=7, annealing_step=10)
    assert torch.isfinite(loss_early)
    assert torch.isfinite(loss_late)


def test_kl_divergence_non_negative():
    alpha = torch.rand(4, 7) + 1.0
    kl = kl_divergence_dirichlet(alpha, 7)
    assert (kl >= -1e-5).all(), "KL divergence should be non-negative"
