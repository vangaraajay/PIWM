#!/bin/bash
#SBATCH --job-name=train_piwm
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=avangara@ufl.edu # Adjust to your actual email if needed
#SBATCH --account=iruchkin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00        # Max time 48 hours

# Load required modules for HiPerGator
module purge
module load conda
module load cuda/12.4.1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

conda activate piwmenv-home

cd /home/avangara/physics-wm-main

echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)"
echo "Working Directory = $(pwd)"
echo "CUDA Devices      = $CUDA_VISIBLE_DEVICES"
echo ""

# Ensure logs directory exists
mkdir -p logs
mkdir -p /blue/iruchkin/avangara/piwm_runs

# Execute the training script
# Note: DDP requires specific environment variables if running on multiple GPUs
# but for 1 GPU, this is sufficient.
echo "[INFO] Removing any stale .run_is_over flags..."
find . -name ".run_is_over" -type f -delete

echo "Starting training..."

python src/main.py \
    env.path_data_low_res=/blue/iruchkin/avangara/dataset_episodes_1000_200steps/low_res \
    env.path_data_full_res=/blue/iruchkin/avangara/dataset_episodes_1000_200steps \
    denoiser.training.batch_size=8 \
    denoiser.training.grad_acc_steps=10 \
    common.resume=false \
    hydra.run.dir=/blue/iruchkin/avangara/piwm_runs/$(date +%Y-%m-%d/%H-%M-%S)

echo ""
echo "Training completed at $(date)"
