#!/bin/bash
#SBATCH --job-name=ft_sd_vae_weak
#SBATCH -o slurm/o/%x.o%j
#SBATCH -e slurm/e/%x.e%j
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodelist=soda-03
#SBATCH --qos=new_default

set -e

source ~/anaconda3/etc/profile.d/conda.sh
conda activate DiT_DGM

accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --num_machines 1 \
  --mixed_precision fp16 \
  --dynamo_backend no \
  train_dit_latent.py \
  --latent_path /workspace/1003lky/deep_generative_challenge/data/latents_sdvae_float32.pt \
  --out_dir ./checkpoints/dit_b2_celebvhq \
  --model DiT-B/2 \
  --latent_size 32 \
  --in_channels 4 \
  --batch_size 48 \
  --epochs 1000 \
  --lr 1e-4 \
  --num_workers 4 \
  --save_every 10 \
  --sample_every 10 \
  --num_sample 16 \
  --vae_path stabilityai/sd-vae-ft-mse \
  --resume /workspace/1003lky/deep_generative_challenge/DiT/checkpoints/dit_b2_celebvhq/ckpt_epoch_820.pt \
  --start_epoch 820