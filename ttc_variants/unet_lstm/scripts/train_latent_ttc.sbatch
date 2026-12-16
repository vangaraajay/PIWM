#!/bin/bash
#SBATCH --job-name=piwm_latent_ttc
#SBATCH --output=/home/avangara/physics-wm-main/logs/latent_ttc_%j.log
#SBATCH --error=/home/avangara/physics-wm-main/logs/latent_ttc_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=avangara@ufl.edu
#SBATCH --account=iruchkin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=24:00:00

module purge
module load conda
module load cuda/12.4.1

conda activate piwmenv-home

cd /home/avangara/physics-wm-main
mkdir -p logs checkpoints /blue/iruchkin/avangara/piwm_ttc

# Same checkpoint / data as scripts/predict_baseline.sbatch
CKPT=/blue/iruchkin/avangara/piwm_runs/2026-10-25/14-12-33/checkpoints/agent_versions/agent_epoch_00048.pt
DATA=/blue/iruchkin/avangara/dataset_episodes_1000_200steps/low_res
TTC_OUT=/blue/iruchkin/avangara/piwm_ttc/best_latent_ttc.pt

echo "=== Train Latent TTC Head ==="
python scripts/train_latent_ttc.py \
    --checkpoint "$CKPT" \
    --dataset_path "$DATA" \
    --save_path "$TTC_OUT" \
    --loss_fn huber \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --hidden_dim 128 \
    --context_len 20 \
    --dt 0.1 \
    --dropout 0.1 \
    --device cuda

echo "=== Evaluate Latent TTC ==="
python scripts/evaluate_piwm_ttc.py \
    --checkpoint "$CKPT" \
    --ttc-model "$TTC_OUT" \
    --dataset_path "$DATA" \
    --mode latent \
    --episodes 20 \
    --context_len 20 \
    --rollout_steps 20 \
    --dt 0.1 \
    --output_dir /blue/iruchkin/avangara/piwm_ttc/eval_epoch48

echo "Done at $(date)"
