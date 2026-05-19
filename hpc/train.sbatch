#!/bin/bash
#SBATCH --job-name=defernet-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=bijnapally.m@northeastern.edu

# ── Environment ───────────────────────────────────────────────────────────────
module load cuda/12.8.0
module load python/3.13.5

source ~/.venvs/defernet/bin/activate

cd $SLURM_SUBMIT_DIR

# ── W&B — run offline on compute nodes, sync manually afterward ───────────────
export WANDB_MODE=offline
# export WANDB_API_KEY=<your_key>

# ── CUDA lib path — needed when cuda module doesn't set it automatically ──────
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ── HuggingFace — point to scratch so large datasets don't fill home quota ────
export HF_HOME=/scratch/$USER/.cache/huggingface
export HF_DATASETS_CACHE=/scratch/$USER/.cache/huggingface/datasets

# ── Scratch dirs — faster I/O than home for checkpoints ──────────────────────
SCRATCH_DIR=/scratch/$USER/defernet
mkdir -p $SCRATCH_DIR/checkpoints $SCRATCH_DIR/results logs

export DEFERNET_CHECKPOINT_DIR=$SCRATCH_DIR/checkpoints
export DEFERNET_RESULTS_DIR=$SCRATCH_DIR/results

echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURMD_NODENAME"
echo "GPU:        $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Python:     $(python --version)"
echo "Start:      $(date)"

# ── Training ──────────────────────────────────────────────────────────────────
python3 -u scripts/train.py --config configs/default.yaml

echo "End: $(date)"

# ── Copy results back to home (syncs to OneDrive) ────────────────────────────
cp -r $SCRATCH_DIR/checkpoints ./checkpoints/
cp -r $SCRATCH_DIR/results ./results/
echo "Checkpoints copied to $(pwd)/checkpoints/"
