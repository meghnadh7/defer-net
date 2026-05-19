# DeferNet

Skin lesion classifier that knows when to say "I don't know." Built on HAM10000 (10k dermatoscopy images, 7 classes) using a frozen ViT-B/16 backbone with an evidential head on top.

The core idea: instead of always returning a prediction, the model estimates its own uncertainty and defers ambiguous cases to a human dermatologist. In practice, deferring the least confident 10% of cases bumps accuracy from 75% to ~80%. Defer 30% and it hits 88%.

---

## Why I built this

Standard classifiers always give an answer. In medical imaging that's a problem — a model that's 70% accurate but confidently wrong on melanoma cases is worse than one that admits uncertainty and asks for help. This project is my attempt at making that deferral mechanism principled rather than just thresholding on softmax confidence (which is notoriously poorly calibrated).

The uncertainty comes from three places:
- **Vacuity** — the model hasn't seen enough evidence to commit (Dirichlet evidential learning)
- **Dissonance** — the image looks like multiple classes at once (conflicting Dirichlet beliefs)  
- **Epistemic** — model variance under MC-Dropout (30 stochastic forward passes)

On top of that, I added split-conformal calibration via MAPIE so the prediction sets have a statistical 90% coverage guarantee — not just "here's our best guess" but "the true class is in this set 9 out of 10 times."

---

## Results

Trained 30 epochs on a V100-SXM2 (32GB) on Northeastern's Discovery cluster. Frozen backbone, only the two classification heads were trained (~797k parameters).

| | |
|---|---|
| Macro AUROC | **0.944** |
| Accuracy (full) | 75.3% |
| Accuracy @ 90% coverage | **79.8%** |
| Accuracy @ 80% coverage | **84.0%** |
| Accuracy @ 70% coverage | **88.4%** |
| ECE | 23.5% |
| Deferral threshold τ | 0.446 |

ECE is high — the model is overconfident on its correct predictions. The conformal calibration handles this at inference time by widening the prediction sets, but it's something worth fixing with temperature scaling in a future run.

---

## Setup

```bash
git clone https://github.com/meghnadh7/defer-net.git
cd defer-net
pip install -e ".[dev]"
```

Python 3.11+ required. If you're on a Mac with MPS, training will work but slowly — set `device: mps` in the config.

---

## Usage

**Download data** (streams from HuggingFace, ~3GB, cached locally after first run):
```bash
python scripts/download_data.py
```

**Train:**
```bash
python scripts/train.py --config configs/default.yaml
```

Best checkpoint saved to `checkpoints/best.pt` by macro AUROC. W&B logging is on by default — either run `wandb login` or set `wandb_project: null` in the config to skip it.

**Evaluate** (runs conformal calibration + plots risk-coverage curve):
```bash
python scripts/evaluate.py --checkpoint checkpoints/best.pt
```

**API:**
```bash
uvicorn api.server:app --reload --port 8000

# test it
curl -X POST http://localhost:8000/predict -F "file=@lesion.jpg"
```

Response looks like:
```json
{
  "label": "melanoma",
  "confidence": 0.71,
  "vacuity": 0.18,
  "dissonance": 0.09,
  "combined_score": 0.15,
  "prediction_set": ["melanoma", "benign_keratosis"],
  "conformal_coverage": 0.90,
  "defer": false,
  "defer_reason": null
}
```

**Dashboard:**
```bash
streamlit run dashboard/app.py
```

**Docker:**
```bash
docker-compose up --build
```

**Tests:**
```bash
pytest tests/ -v
```

---

## Architecture

ViT-B/16 pretrained on ImageNet-21k, backbone frozen. Two heads share the same 768-dim CLS token output:

```
ViT-B/16 (frozen)
    │
    ├─── Evidential head: LayerNorm → Linear(512) → GELU → Dropout → Linear(7)
    │         outputs Dirichlet concentration params (not logits)
    │
    └─── MC-Dropout head: LayerNorm → Dropout(0.3) → Linear(512) → GELU → Dropout(0.3) → Linear(7)
              run 30x at inference with dropout active
```

The loss is the Dirichlet evidential loss from [Sensoy et al., NeurIPS 2018](https://arxiv.org/abs/1806.01768): NLL under the Dirichlet predictive + KL regularizer that penalizes off-class evidence. KL weight ramps from 0→1 over the first 10 epochs so the model can form beliefs before we start squeezing vacuity.

HAM10000 is heavily imbalanced (melanocytic nevi ~67% of samples). I used a weighted random sampler during training — without it the model just predicts nevi for everything.

---

## Project layout

```
defernet/          core library (data, model, loss, uncertainty, calibration, deferral, metrics)
api/               FastAPI server + Pydantic schemas
dashboard/         Streamlit UI
scripts/           train, evaluate, download_data
tests/             pytest suite
configs/           default.yaml — all hyperparameters in one place
hpc/               SLURM scripts for Northeastern Discovery cluster
notebooks/         exploration notebooks (WIP)
```

---

## HPC (Northeastern Discovery)

Scripts are in `hpc/`. Tested on V100-SXM2 nodes with CUDA 12.8 and Python 3.13.

```bash
# one-time setup on a login node
bash hpc/setup_env.sh

# download dataset to /scratch (do this before submitting training)
sbatch hpc/download_data.sbatch

# train (~2-3 hours on V100)
sbatch hpc/train.sbatch

# evaluate
sbatch hpc/evaluate.sbatch
```

A few things I ran into that aren't obvious:
- The `explorer-*` nodes don't have `sbatch` — you need to SSH to a login node first
- Compute nodes don't have internet, so W&B runs in offline mode and you sync after: `wandb sync wandb/offline-run-*`
- Dataset HuggingFace cache should go to `/scratch/$USER` not home (quota)

---

## References

- Sensoy et al. (2018). Evidential Deep Learning to Quantify Classification Uncertainty. *NeurIPS*. [arXiv:1806.01768](https://arxiv.org/abs/1806.01768)
- Angelopoulos & Bates (2021). A Gentle Introduction to Conformal Prediction. [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
- Gal & Ghahramani (2016). Dropout as a Bayesian Approximation. *ICML*.
- Tschandl et al. (2018). The HAM10000 dataset. *Scientific Data*.
