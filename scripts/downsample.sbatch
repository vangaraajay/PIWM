#!/bin/bash
#SBATCH --job-name=downsample_PIWM
#SBATCH --mail-type=ALL
#SBATCH --mail-user=avangara@ufl.edu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/staged_resume_%j.out
#SBATCH --error=logs/staged_resume_%j.err
#SBATCH --mem=32000
#SBATCH --partition=hpg-turin


module load conda
conda activate piwmenv

cd /home/avangara/physics-wm-main 

python scripts/convert_npz_csv_dataset.py \
  /home/avangara/dataset_episodes_1000 \
  /home/avangara/dataset_episodes_1000/low_res