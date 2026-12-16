#!/bin/bash
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --job-name=eval_upsample
#SBATCH --output=logs/eval_upsample_%j.log
#SBATCH --error=logs/eval_upsample_%j.err

module load python/3.11
module load cuda/12.4.1
source .venv/bin/activate

cd /home/r.kothamasu/research/physics-wm-clean
mkdir -p logs

echo "Running 10-Step Order-2 Evaluation (Epoch 33)..."
python3 test_checkpoint_upsampled.py \
    --ckpt_path outputs/2026-08-14/19-02-20/checkpoints/agent_versions/agent_epoch_00033.pt \
    --steps 10 \
    --order 2 \
    --use_upsampler \
    --output_img checkpoint_test_ep15_steps10_order2.png
