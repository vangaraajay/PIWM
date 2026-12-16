#!/bin/bash
#SBATCH --job-name=test_ep21
#SBATCH --output=logs/test_ep21_%j.log
#SBATCH --error=logs/test_ep21_%j.err
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --mem=16gb
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
source /home/r.kothamasu/research/physics-wm-clean/.venv/bin/activate
cd /home/r.kothamasu/research/physics-wm-clean
python3 test_checkpoint.py
