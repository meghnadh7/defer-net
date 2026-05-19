"""Tests for uncertainty extraction."""

import pytest
import torch
from defernet.uncertainty import extract_evidential_uncertainty, compute_uncertainty
from defernet.model import DeferNetModel


def test_vacuity_in_range():
    logits = torch.randn(4, 7)
    result = extract_evidential_uncertainty(logits, num_classes=7)
    assert (result["vacuity"] >= 0).all()
    assert (result["vacuity"] <= 1).all()


def test_expected_prob_sums_to_one():
    logits = torch.randn(4, 7)
    result = extract_evidential_uncertainty(logits, num_classes=7)
    sums = result["expected_prob"].sum(dim=1)
    assert torch.allclose(sums, torch.ones(4), atol=1e-5)


def test_dissonance_in_range():
    # dissonance should be bounded — just checking it doesn't blow up
    logits = torch.randn(4, 7)
    result = extract_evidential_uncertainty(logits, num_classes=7)
    assert (result["dissonance"] >= 0).all()
