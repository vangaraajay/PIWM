#!/bin/bash
#SBATCH --job-name=predict_frames
#SBATCH --output=/home/avangara/physics-wm-main/logs/predict_%j.log
#SBATCH --error=/home/avangara/physics-wm-main/logs/predict_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=avangara@ufl.edu # Adjust to your actual email if needed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --account=iruchkin

module purge
module load conda
module load cuda/12.4.1

conda activate piwmenv-home

cd /home/avangara/physics-wm-main

date;hostname;pwd
echo "[INFO] Starting Frame Prediction Inference on $HOSTNAME"

mkdir -p logs
mkdir -p /blue/iruchkin/avangara/piwm_tests-2

# Replace <date>/<time> and the epoch with your actual training run
python scripts/visualize_trajectories.py \
    --rollout_steps 20 \
    --num_episodes 5 \
    --ckpt_path /blue/iruchkin/avangara/piwm_runs-2/2026-10-25/14-12-33/checkpoints/agent_versions/agent_epoch_00048.pt \
    --output_dir /blue/iruchkin/avangara/piwm_tests-2/epoch48 \
    --data_dir /blue/iruchkin/avangara/dataset_episodes_1000_200steps/low_res/test \
    --full_res_dir /blue/iruchkin/avangara/dataset_episodes_1000_200steps

echo "[INFO] Prediction completed at $(date)"
