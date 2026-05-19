"""DeferNet model: ViT-B/16 backbone + evidential head + MC-Dropout head."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DeferNetModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        backbone: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_p: float = 0.3,
    ):
        super().__init__()

        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        if freeze_backbone:
            # freeze so we don't blow up memory training the whole ViT on 10k images
            for param in self.backbone.parameters():
                param.requires_grad = False

        feat_dim = self.backbone.num_features  # 768 for ViT-B/16
        self.num_classes = num_classes

        # evidential head outputs concentration params, not logits — softplus applied later
        self.evidential_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(512, num_classes),
        )

        # mc head keeps dropout active at inference time for epistemic uncertainty sampling
        self.mc_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=dropout_p),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor, head: str = "evidential") -> torch.Tensor:
        features = self.backbone(x)

        if head == "evidential":
            return self.evidential_head(features)
        elif head == "mc":
            return self.mc_head(features)
        else:
            raise ValueError(f"Unknown head: {head}")

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
