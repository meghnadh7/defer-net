"""Pydantic response schema for the /predict endpoint."""

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    label: str
    label_idx: int
    confidence: float
    vacuity: float
    dissonance: float
    mc_epistemic: float
    combined_score: float
    prediction_set: list[str]
    conformal_coverage: float
    defer: bool
    defer_reason: str | None

    model_config = {"json_schema_extra": {
        "example": {
            "label": "melanoma",
            "label_idx": 0,
            "confidence": 0.71,
            "vacuity": 0.18,
            "dissonance": 0.09,
            "mc_epistemic": 0.12,
            "combined_score": 0.15,
            "prediction_set": ["melanoma", "benign_keratosis"],
            "conformal_coverage": 0.90,
            "defer": False,
            "defer_reason": None,
        }
    }}
