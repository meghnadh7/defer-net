"""Training script for DeferNet — evidential loss + cosine LR schedule."""

import yaml
import torch
import torch.nn.functional as F
import numpy as np
import random
import os
import argparse
from pathlib import Path
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb

from defernet.model import DeferNetModel
from defernet.loss import evidential_loss
from defernet.data import get_dataloaders, CLASS_NAMES
from defernet.uncertainty import extract_evidential_uncertainty
from defernet.metrics import expected_calibration_error, macro_auroc


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_device(cfg: dict) -> torch.device:
    requested = cfg["training"]["device"]
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, loader, device, num_classes, epoch=0):
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images, head="evidential")
            ev = extract_evidential_uncertainty(logits, num_classes)
            all_probs.append(ev["expected_prob"].cpu().numpy())
            all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = probs.argmax(axis=1)

    accuracy = (preds == labels).mean()
    ece = expected_calibration_error(probs, labels)
    macro_auc = macro_auroc(probs, labels, num_classes)

    return {
        "accuracy": float(accuracy),
        "ece": float(ece),
        "macro_auroc": float(macro_auc),
    }


def train(cfg_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["training"]["seed"])
    device = get_device(cfg)
    print(f"Using device: {device}")

    wandb.init(
        project=cfg["logging"]["wandb_project"],
        entity=cfg["logging"].get("wandb_entity"),
        config=cfg,
        name=f"defernet-evidential-seed{cfg['training']['seed']}",
    )

    train_loader, val_loader, cal_loader = get_dataloaders(cfg)
    num_classes = cfg["data"]["num_classes"]

    model = DeferNetModel(
        num_classes=num_classes,
        backbone=cfg["model"]["backbone"],
        pretrained=cfg["model"]["pretrained"],
        freeze_backbone=cfg["model"]["freeze_backbone"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")

    # only pass requires_grad params to AdamW — backbone is frozen
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(exist_ok=True)

    best_val_auc = 0.0

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)

            logits = model(images, head="evidential")
            loss = evidential_loss(
                logits, labels, epoch, num_classes,
                annealing_step=cfg["training"]["annealing_step"]
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / n_batches

        val_metrics = evaluate(model, val_loader, device, num_classes, epoch)

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": avg_loss,
            "val/accuracy": val_metrics["accuracy"],
            "val/ece": val_metrics["ece"],
            "val/macro_auroc": val_metrics["macro_auroc"],
        })

        print(
            f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"ECE: {val_metrics['ece']:.4f} | "
            f"AUROC: {val_metrics['macro_auroc']:.4f}"
        )

        if val_metrics["macro_auroc"] > best_val_auc:
            best_val_auc = val_metrics["macro_auroc"]
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "cfg": cfg,
            }, checkpoint_dir / "best.pt")
            print(f"  Saved best checkpoint (AUROC: {best_val_auc:.4f})")

    wandb.finish()
    print("Training complete.")
    return model, val_loader, cal_loader, cfg, device


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)
