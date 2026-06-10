#!/bin/bash
#SBATCH --job-name=gen_submission
#SBATCH -o slurm/o/%x.o%j
#SBATCH -e slurm/e/%x.e%j
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodelist=soda-03
#SBATCH --qos=new_default

set -e

source ~/anaconda3/etc/profile.d/conda.sh
conda activate DiT_DGM

mkdir -p slurm/o slurm/e

python generate_submission.py \
  --ckpt ./checkpoints/dit_b2_celebvhq/ckpt_epoch_1000.pt \
  --out_dir ./submission_images_epoch1000_seed0 \
  --zip_path ./submission_epoch200_seed0_1000stp.zip \
  --model DiT-B/2 \
  --vae_path stabilityai/sd-vae-ft-mse \
  --num_images 1000 \
  --batch_size 32 \
  --num_sampling_steps 1000 \
  --seed 0 \
  --jpeg_quality 100