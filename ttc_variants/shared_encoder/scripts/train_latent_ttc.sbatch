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

# TTC variant: shared Encoder -> TTCPredictor (see ttc_variants/README.md to switch back)

module purge
module load conda
module load cuda/12.4.1

conda activate piwmenv-home

cd /home/avangara/physics-wm-main
set -e  # do not evaluate if training failed
mkdir -p logs /blue/iruchkin/avangara/piwm_ttc/shared_encoder

# Same checkpoint / data as scripts/predict_baseline.sbatch
CKPT=/blue/iruchkin/avangara/piwm_runs/2026-10-25/14-12-33/checkpoints/agent_versions/agent_epoch_00048.pt
DATA=/blue/iruchkin/avangara/dataset_episodes_1000_200steps/low_res
# Encoder weights shared with the Mamba model (state_dict of models.encoder_decoder.Encoder).
# Put that file here or change this path. No weights yet? See ttc_variants/README.md (--train_encoder).
ENCODER_CKPT=/blue/iruchkin/avangara/shared_encoder/encoder.pt
TTC_OUT=/blue/iruchkin/avangara/piwm_ttc/shared_encoder/best_ttc.pt

echo "=== Train shared Encoder -> TTCPredictor ==="
python scripts/train_latent_ttc.py \
    --encoder_ckpt "$ENCODER_CKPT" \
    --dataset_path "$DATA" \
    --save_path "$TTC_OUT" \
    --loss_fn huber \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --hidden_dim 256 \
    --context_len 20 \
    --dt 0.1 \
    --dropout 0.2 \
    --device cuda

echo "=== Evaluate TTC on PIWM dreams ==="
python scripts/evaluate_piwm_ttc.py \
    --checkpoint "$CKPT" \
    --ttc-model "$TTC_OUT" \
    --dataset_path "$DATA" \
    --mode latent \
    --episodes 20 \
    --context_len 20 \
    --rollout_steps 20 \
    --dt 0.1 \
    --output_dir /blue/iruchkin/avangara/piwm_ttc/shared_encoder/eval_epoch48

echo "Done at $(date)"
