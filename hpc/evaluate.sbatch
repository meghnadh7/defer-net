#!/bin/bash
#SBATCH --job-name=defernet-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=bijnapally.m@northeastern.edu

module load cuda/12.8.0
module load python/3.13.5
source ~/.venvs/defernet/bin/activate

cd $SLURM_SUBMIT_DIR

export HF_HOME=/scratch/$USER/.cache/huggingface
export HF_DATASETS_CACHE=/scratch/$USER/.cache/huggingface/datasets

# default to best.pt if no checkpoint arg passed
CHECKPOINT=${1:-checkpoints/best.pt}

echo "Evaluating checkpoint: $CHECKPOINT"
echo "Start: $(date)"

python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint "$CHECKPOINT"

echo "End: $(date)"
