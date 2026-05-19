"""FastAPI inference server for DeferNet."""

import io
import os
import yaml
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import albumentations as A
from albumentations.pytorch import ToTensorV2

from defernet.model import DeferNetModel
from defernet.uncertainty import compute_uncertainty
from defernet.calibration import ConformalCalibrator
from defernet.deferral import DeferralGate
from defernet.data import CLASS_NAMES
from api.schemas import PredictionResponse

app = FastAPI(
    title="DeferNet API",
    description="Uncertainty-aware skin lesion classification with selective deferral",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# module-level globals — loaded once at startup, shared across requests
model = None
calibrator = None
gate = None
device = None
cfg = None
transform = None


@app.on_event("startup")
async def load_model():
    global model, calibrator, gate, device, cfg, transform

    cfg_path = os.environ.get("CONFIG_PATH", "configs/default.yaml")
    ckpt_path = os.environ.get("CHECKPOINT_PATH", "checkpoints/best.pt")
    cal_path = os.environ.get("CALIBRATOR_PATH", "checkpoints/calibrator.pkl")

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DeferNetModel(
        num_classes=cfg["data"]["num_classes"],
        backbone=cfg["model"]["backbone"],
        pretrained=False,  # weights come from the checkpoint, not timm
        freeze_backbone=cfg["model"]["freeze_backbone"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    calibrator = ConformalCalibrator(
        alpha=cfg["conformal"]["alpha"],
        method=cfg["conformal"]["method"],
    )
    if Path(cal_path).exists():
        calibrator.load(cal_path)

    gate = DeferralGate(threshold=cfg["uncertainty"]["defer_threshold"])

    image_size = cfg["data"]["image_size"]
    transform = A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    print(f"Model loaded on {device}")


def preprocess(image_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    augmented = transform(image=img_np)
    return augmented["image"].unsqueeze(0).to(device)


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    image_bytes = await file.read()
    x = preprocess(image_bytes)

    num_classes = cfg["data"]["num_classes"]
    T = cfg["uncertainty"]["mc_dropout_T"]

    uq = compute_uncertainty(
        model, x, num_classes, T=T,
        vacuity_weight=cfg["uncertainty"]["vacuity_weight"],
        epistemic_weight=cfg["uncertainty"]["epistemic_weight"],
    )

    probs_np = uq.expected_prob.cpu().numpy()
    label_idx = int(probs_np.argmax())

    # use conformal set if calibrator was loaded, else fall back to top-1
    if calibrator.mapie is not None:
        _, pred_sets = calibrator.predict(probs_np)
        pred_set_labels = [CLASS_NAMES[i] for i, in_set in enumerate(pred_sets[0]) if in_set]
    else:
        pred_set_labels = [CLASS_NAMES[label_idx]]

    defer = bool(gate.should_defer(uq)[0].item())

    return PredictionResponse(
        label=CLASS_NAMES[label_idx],
        label_idx=label_idx,
        confidence=float(probs_np.max()),
        vacuity=float(uq.vacuity[0]),
        dissonance=float(uq.dissonance[0]),
        mc_epistemic=float(uq.mc_epistemic[0]),
        combined_score=float(uq.combined_score[0]),
        prediction_set=pred_set_labels,
        conformal_coverage=1.0 - cfg["conformal"]["alpha"],
        defer=defer,
        defer_reason="High uncertainty — refer to dermatologist" if defer else None,
    )


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(device)}
