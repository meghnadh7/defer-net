"""Streamlit dashboard for DeferNet — upload an image, get a prediction + uncertainty breakdown."""

import streamlit as st
import requests
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib.patches as patches

API_URL = "http://localhost:8000"

CLASS_NAMES = [
    "melanoma", "basal_cell_carcinoma", "benign_keratosis",
    "dermatofibroma", "melanocytic_nevi", "squamous_cell_carcinoma", "vascular_lesion"
]

st.set_page_config(page_title="DeferNet", page_icon="🔬", layout="wide")
st.title("🔬 DeferNet — Uncertainty-Aware Skin Lesion Triage")
st.markdown(
    "Upload a dermatoscopic image. DeferNet classifies the lesion and quantifies "
    "its uncertainty. If uncertain, it defers to a human dermatologist."
)

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(uploaded, caption="Input image", use_column_width=True)

    with col2:
        with st.spinner("Running inference..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
            try:
                resp = requests.post(f"{API_URL}/predict", files=files, timeout=60)
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:
                st.error(f"API error: {e}")
                st.stop()

        if result["defer"]:
            st.error(f"⚠️ DEFER — {result['defer_reason']}")
        else:
            st.success(f"✅ PREDICT — Confident enough to classify")

        st.markdown(f"### Predicted: **{result['label'].replace('_', ' ').title()}**")
        st.markdown(f"Confidence: **{result['confidence']:.1%}**")

        # show full conformal set when it contains more than one class
        if len(result["prediction_set"]) > 1:
            labels_str = ", ".join(
                l.replace("_", " ").title() for l in result["prediction_set"]
            )
            st.info(f"90% conformal prediction set: {labels_str}")
        else:
            st.info(f"90% conformal prediction set: {result['label'].replace('_', ' ').title()}")

        st.divider()

        st.markdown("#### Uncertainty breakdown")
        metrics = {
            "Vacuity (lack of evidence)": result["vacuity"],
            "Dissonance (conflicting evidence)": result["dissonance"],
            "Epistemic (MC-Dropout)": result["mc_epistemic"] / (7 * 0.25),  # normalize to [0,1]
            "Combined score": result["combined_score"],
        }

        for name, val in metrics.items():
            clamped = min(1.0, max(0.0, val))
            # NOTE: color thresholds match the deferral gate defaults in deferral.py
            color = "red" if clamped > 0.35 else "orange" if clamped > 0.20 else "green"
            st.markdown(f"**{name}:** {clamped:.3f}")
            st.progress(clamped)

        st.divider()
        st.markdown("#### Raw values")
        st.json({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})
