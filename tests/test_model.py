"""Tests for DeferNet model architecture."""

import pytest
import torch
from defernet.model import DeferNetModel


@pytest.fixture(scope="module")
def model():
    # pretrained=False so tests don't need a network connection
    return DeferNetModel(num_classes=7, pretrained=False, freeze_backbone=False)


def test_evidential_head_shape(model):
    x = torch.randn(2, 3, 224, 224)
    out = model(x, head="evidential")
    assert out.shape == (2, 7)


def test_mc_head_shape(model):
    x = torch.randn(2, 3, 224, 224)
    out = model(x, head="mc")
    assert out.shape == (2, 7)


def test_invalid_head_raises(model):
    x = torch.randn(2, 3, 224, 224)
    with pytest.raises(ValueError):
        model(x, head="invalid")


def test_feature_extraction_shape(model):
    x = torch.randn(2, 3, 224, 224)
    feats = model.get_features(x)
    assert feats.shape == (2, 768)  # ViT-B/16 feature dim
