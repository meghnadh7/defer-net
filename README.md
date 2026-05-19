# DeferNet — Uncertainty-Aware Skin Lesion Triage with Selective Deferral

> **"When the model doesn't know, it says so."**  
> A production-grade medical imaging system that classifies 7 types of skin lesions and automatically defers ambiguous cases to a human dermatologist.

---

## What It Does

- **Evidential Deep Learning** — replaces standard softmax with a Dirichlet distribution over class probabilities, producing vacuity (lack of evidence) and dissonance (conflicting evidence) as first-class uncertainty signals
- **MC-Dropout Ensemble** — runs 30 stochastic forward passes through a dedicated dropout head to estimate epistemic (model) uncertainty
- **Selective Deferral Gate** — fuses both uncertainty signals into a combined score; inputs above a tunable threshold are deferred to a dermatologist rather than classified
- **Split-Conformal Calibration** — uses MAPIE's Adaptive Prediction Sets (APS) to produce prediction sets with guaranteed 90% marginal coverage on held-out calibration data
- **Imbalance-Aware Training** — weighted random sampler corrects for severe class imbalance in HAM10000 (melanocytic nevi: ~67% vs vascular lesions: ~1%)
- **Production API** — FastAPI endpoint accepts JPEG/PNG uploads and returns label, confidence, uncertainty breakdown, prediction set, and deferral decision in a single JSON response
- **Interactive Dashboard** — Streamlit UI visualizes uncertainty metrics with color-coded gauges and conformal prediction sets

---

## Architecture

```
Input Image (224x224)
       │
       ▼
  ViT-B/16 Backbone (frozen ImageNet weights)
       │  768-dim CLS token
       ├──────────────────────┐
       ▼                      ▼
 Evidential Head          MC-Dropout Head
 LayerNorm → Linear(512)  LayerNorm → Dropout(0.3)
 GELU → Dropout(0.1)      Linear(512) → GELU
 Linear(7)                Dropout(0.3) → Linear(7)
       │                      │
       ▼                      ▼
 Dirichlet alpha [B,7]    Softmax probs [T,B,7]
       │                      │
       ▼                      ▼
 Vacuity + Dissonance     Epistemic Variance
       │                      │
       └──────────┬───────────┘
                  ▼
         Combined Uncertainty Score
                  │
          ┌───────┴────────┐
          ▼                ▼
      defer=True       defer=False
  (refer to MD)     Conformal Pred Set
                    + Class Label
```

**Key design choices:**
- Backbone frozen for first training run; unfreeze top transformer blocks for fine-tuning
- KL annealing prevents posterior collapse in early epochs
- Calibration split (15%) is held out of training and used exclusively for MAPIE fitting
- Deferral threshold tuned to achieve 90% coverage on the validation set

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/yourusername/defernet.git
cd defernet
pip install -e ".[dev]"
```

### 2. Download Data

```bash
python scripts/download_data.py
```

### 3. Train

```bash
python scripts/train.py --config configs/default.yaml
```

Training runs for 30 epochs. Best checkpoint (by macro AUROC) is saved to `checkpoints/best.pt`. W&B logging is enabled by default — set `wandb_entity` in `configs/default.yaml` or run `wandb login` first.

### 4. Evaluate

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best.pt
```

Outputs ECE, macro AUROC, selective accuracy at 70/80/90/100% coverage, and saves reliability diagram + risk-coverage curve to `results/`.

### 5. Serve API

```bash
uvicorn api.server:app --reload --port 8000
```

Test with curl:
```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@path/to/lesion.jpg"
```

### 6. Run Dashboard

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

### 7. Docker (API + Dashboard together)

```bash
docker-compose up --build
```

API: `http://localhost:8000` | Dashboard: `http://localhost:8501`

### 8. Run Tests

```bash
pytest tests/ -v --tb=short
```

---

## HPC: Northeastern Discovery Cluster

DeferNet is designed to run on Northeastern's Discovery cluster with A100 GPUs.

### Environment Setup

```bash
# Load modules
module load python/3.11.4
module load cuda/12.1
module load gcc/12.1.0

# Create environment
python -m venv ~/.venvs/defernet
source ~/.venvs/defernet/bin/activate
pip install -e ".[dev]"
```

### SLURM Job Script

```bash
#!/bin/bash
#SBATCH --job-name=defernet-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/defernet_%j.out
#SBATCH --error=logs/defernet_%j.err

source ~/.venvs/defernet/bin/activate
cd /work/yourusername/defernet

python scripts/download_data.py
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best.pt
```

Submit with:
```bash
mkdir -p logs
sbatch slurm_train.sh
```

### Config Adjustments for Discovery

In `configs/default.yaml`, update:
```yaml
training:
  device: "cuda"
  batch_size: 64      # A100 has 80GB VRAM
  num_workers: 8

model:
  freeze_backbone: false   # Unfreeze for full fine-tuning on A100
```

---

## Results

| Metric | Value |
|---|---|
| Macro AUROC | — |
| Unselective Accuracy | — |
| ECE | — |
| Selective Acc @ 90% coverage | — |
| Selective Acc @ 80% coverage | — |
| Selective Acc @ 70% coverage | — |
| Conformal Coverage (nominal 90%) | — |
| OOD AUROC | — |
| Deferral Rate | — |

*Results to be filled after training on HAM10000.*

---

## Project Structure

```
defernet/
├── defernet/           # Core library
│   ├── __init__.py
│   ├── data.py         # HAM10000 loading, augmentation, splits
│   ├── model.py        # ViT-B/16 + evidential + MC-Dropout heads
│   ├── loss.py         # Dirichlet evidential loss (Sensoy et al. 2018)
│   ├── uncertainty.py  # Vacuity, dissonance, MC-Dropout inference
│   ├── calibration.py  # MAPIE split-conformal calibration
│   ├── deferral.py     # Threshold gate + selective accuracy
│   └── metrics.py      # ECE, reliability diagram, risk-coverage, AUROC
├── api/
│   ├── schemas.py      # Pydantic request/response models
│   └── server.py       # FastAPI inference endpoint
├── dashboard/
│   └── app.py          # Streamlit visualization UI
├── scripts/
│   ├── train.py        # Training loop with W&B logging
│   ├── evaluate.py     # Full evaluation suite
│   └── download_data.py
├── tests/              # pytest test suite
├── configs/
│   └── default.yaml    # All hyperparameters
├── notebooks/          # Step-by-step exploration notebooks
├── checkpoints/        # Saved model weights (git-ignored)
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## References

- Sensoy, M., Kaplan, L., & Kandemir, M. (2018). Evidential Deep Learning to Quantify Classification Uncertainty. *NeurIPS 2018*. [arXiv:1806.01768](https://arxiv.org/abs/1806.01768)
- Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. *ICML 2016*.
- Tschandl, P., et al. (2018). The HAM10000 dataset: A large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*.
- MAPIE: Model Agnostic Prediction Interval Estimator. [GitHub](https://github.com/scikit-learn-contrib/MAPIE)
