#!/bin/bash
# Pre-download HAM10000 to scratch storage before training.
# Run this once: sbatch hpc/download_data.sbatch
#SBATCH --job-name=defernet-data
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/download_%j.out
#SBATCH --error=logs/download_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=bijnapally.m@northeastern.edu

module load python/3.13.5
source ~/.venvs/defernet/bin/activate

cd $SLURM_SUBMIT_DIR

export HF_HOME=/scratch/$USER/.cache/huggingface
export HF_DATASETS_CACHE=/scratch/$USER/.cache/huggingface/datasets

mkdir -p /scratch/$USER/.cache/huggingface/datasets
mkdir -p logs

echo "Downloading HAM10000 to /scratch/$USER/.cache/huggingface/datasets"
python scripts/download_data.py
echo "Done: $(date)"
