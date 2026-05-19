# DeferNet on Northeastern Discovery HPC

Discovery uses SLURM. All scripts are in `hpc/`.

## One-time setup (login node)

```bash
# SSH into Discovery
ssh bijnapally.m@login.discovery.neu.edu

# Clone / transfer the project (from your Mac via OneDrive or scp)
scp -r ~/path/to/defernet bijnapally.m@login.discovery.neu.edu:~/defernet
cd ~/defernet

# Create venv and install (runs on login node — no GPU needed)
bash hpc/setup_env.sh
```

## Step 1 — Pre-download dataset to scratch (run once)

Dataset is ~3 GB. Download to `/scratch` (faster NVMe I/O) before training.

```bash
sbatch hpc/download_data.sbatch
squeue -u $USER   # watch job status
```

`/scratch/$USER` is NOT backed up. After training, copy checkpoints back to
`~/defernet/checkpoints/` or your OneDrive-mounted directory.

## Step 2 — Train

```bash
sbatch hpc/train.sbatch
squeue -u $USER            # monitor queue
tail -f logs/train_<JOBID>.out   # stream live output
```

The job requests 1× V100, 32 GB RAM, 8 hours. Expected wall-clock: ~2–3 h for
30 epochs with frozen backbone.

### Tuning resources

| Scenario | Change in train.sbatch |
|---|---|
| Need A100 (faster) | `--partition=gpu --constraint=a100` |
| Multi-GPU (DDP) | `--gres=gpu:v100:2`, add `torchrun --nproc_per_node=2` |
| Longer run | Increase `--time=` up to 24:00:00 on `gpu` partition |
| Debug / short test | `--partition=debug --time=00:30:00 --gres=gpu:1` |

### W&B on compute nodes (no internet)

Discovery compute nodes have no outbound internet. Options:

1. **Offline mode** (recommended): set `WANDB_MODE=offline` in the sbatch script,
   then sync after the job: `wandb sync wandb/offline-run-*`
2. **Skip W&B**: pass `--config configs/no_wandb.yaml` with `wandb_project: null`

## Step 3 — Evaluate

```bash
sbatch hpc/evaluate.sbatch checkpoints/best.pt
```

Or pass a specific checkpoint:

```bash
sbatch hpc/evaluate.sbatch /scratch/$USER/defernet/checkpoints/best.pt
```

## Step 4 — Copy results home

The train script auto-copies checkpoints from scratch to `./checkpoints/` at
the end. If the job is cancelled, copy manually:

```bash
cp /scratch/$USER/defernet/checkpoints/best.pt ~/defernet/checkpoints/
```

Then sync back to your Mac via OneDrive or `scp`.

## Useful SLURM commands

```bash
squeue -u $USER                  # your jobs
scancel <JOBID>                  # cancel a job
sinfo -p gpu --format="%N %G %t" # GPU node availability
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS  # job accounting
```

## Storage quotas

| Path | Quota | Use for |
|---|---|---|
| `$HOME` (~/) | 50 GB | code, small configs |
| `/scratch/$USER` | 1 TB (no backup) | dataset cache, checkpoints |
| `/work/$USER` | 256 GB (backed up) | final model artifacts |

Store the HuggingFace dataset cache and training checkpoints in `/scratch`.
Move final `best.pt` to `/work` or download to your Mac.
