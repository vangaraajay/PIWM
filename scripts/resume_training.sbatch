#!/bin/bash
#SBATCH --job-name=resume_piwm
#SBATCH --output=logs/resume_%j.log
#SBATCH --error=logs/resume_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=29397251@ufid.it.ufl.edu
#SBATCH --account=iruchkin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=72:00:00
module purge
module load python/3.11
module load cuda/12.4.1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)"
echo "Working Directory = $(pwd)"
echo "CUDA Devices      = $CUDA_VISIBLE_DEVICES"
mkdir -p logs
find . -name ".run_is_over" -type f -delete
source /home/avangara/physics-wm-main/.venv/bin/activate
#source /home/avangara/research/physics-wm-clean/.venv/bin/activate
echo "Starting resumed training from epoch 9..."
cs /home/avangara/physics-wm-main/outputs/2026-08-14/19-02-20
#cd /home/avangara/research/physics-wm-clean/outputs/2026-08-14/19-02-20
python src/main.py \
    common.resume=True \
    hydra.output_subdir=null \
    hydra.run.dir=.
echo "Training completed at $(date)"
