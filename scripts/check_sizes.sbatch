#!/bin/bash
#SBATCH --job-name=check_sizes
#SBATCH --output=/home/avangara/physics-wm-main/logs/check_sizes_%j.log
#SBATCH --error=/home/avangara/physics-wm-main/logs/check_sizes_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=avangara@ufl.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=00:20:00
#SBATCH --account=iruchkin

module purge
module load conda
module load cuda/12.4.1

conda activate piwmenv-home

cd /home/avangara/physics-wm-main

date;hostname;pwd
echo "[INFO] Counting PIWM / TTC parameter sizes on $HOSTNAME"

mkdir -p logs

python scripts/count_params.py --include-upsampler --include-legacy-ttc

echo "[INFO] Size check completed at $(date)"
