# Face Generation Challenge using Latent Diffusion Transformer

This repository contains the implementation used for the **Face Generation Challenge** in the **Deep Generative Models** course.

The proposed framework combines a pretrained Stable Diffusion Variational Autoencoder (SD-VAE) with a Diffusion Transformer (DiT) to perform face generation in latent space. Instead of directly modeling images in pixel space, images are first compressed into low-dimensional latent representations and then modeled using a diffusion process.

---

# Overview

The overall pipeline is summarized as follows:

```text
CelebV-HQ Videos
        │
        ▼
Frame Extraction
        │
        ▼
Image Preprocessing (256×256)
        │
        ▼
SD-VAE Encoder
        │
        ▼
Latent Representation (32×32×4)
        │
        ▼
DiT-B/2 Training
        │
        ▼
Latent Sampling
        │
        ▼
SD-VAE Decoder
        │
        ▼
Generated Face Images
```

The goal of this project is to investigate latent diffusion for face generation while maintaining full reproducibility of the generation process.

---

# Dataset

Dataset used:

* CelebV-HQ

Since CelebV-HQ is distributed as a video dataset, image frames are first extracted from videos before training.

Additional preprocessing includes:

* Frame extraction
* Image resizing to 256×256
* Removal of low-quality frames when possible
* Latent extraction using SD-VAE

---

# Model

## Autoencoder

Pretrained VAE:

```text
stabilityai/sd-vae-ft-mse
```

Input image:

```text
256 × 256 × 3
```

Latent representation:

```text
32 × 32 × 4
```

A VAE fine-tuning experiment was also conducted on CelebV-HQ images. However, reconstruction quality improvements were marginal, so the final system primarily relies on the pretrained SD-VAE.

---

## Diffusion Model

Model:

```text
DiT-B/2
```

Training objective:

```math
L = E[ || ε - εθ(zt,t) ||² ]
```

where the model learns to predict the noise injected during the forward diffusion process.

Training configuration:

* DiT-B/2
* Latent diffusion
* FP16 mixed precision
* Multi-GPU distributed training
* No EMA
* Fixed random seed

---

# Environment Setup

Create the environment using:

```bash
conda env create -f environment.yml
conda activate DiT_DGM
```

---

# Training

Train the latent diffusion model:

```bash
bash train_dit_latent.sh
```

or

```bash
accelerate launch \
    --multi_gpu \
    train_dit_latent.py
```

During training:

* Checkpoints are periodically saved.
* Sample images are generated for monitoring.
* Training is fully reproducible through fixed random seeds.

---

# Image Generation

Generate challenge submission images:

```bash
bash generate_submission.sh
```

The script automatically:

1. Loads the trained checkpoint.
2. Generates latent samples.
3. Decodes latents using SD-VAE.
4. Saves images.
5. Packages the generated images into a submission zip file.

---

# Challenge Results

Final submission scores:

| Metric |   Score |
| ------ | ------: |
| FID    | 36.2554 |
| IS     |  4.2154 |
| KID    |  0.0089 |
| TopPR  |  0.8913 |

These results demonstrate that latent diffusion can generate realistic face images while maintaining stable training and reasonable diversity.

---

# Reproducibility

The challenge requires complete reproducibility.

Final submission information:

```text
Model: DiT-B/2
Dataset: CelebV-HQ
Number of Images: 1000
```

Generation parameters:

```text
Seed: [INSERT FINAL SEED]
Checkpoint: [INSERT FINAL CHECKPOINT]
Sampling Steps: [INSERT FINAL SAMPLING STEPS]
```

To reproduce the submission:

1. Create the environment.
2. Load the provided checkpoint.
3. Use the same random seed.
4. Run the generation script.

---

# Repository Structure

```text
.
├── train_dit_latent.py
├── train_dit_latent.sh
├── generate_submission.py
├── generate_submission.sh
├── environment.yml
├── README.md
└── checkpoints/
```

Large files such as checkpoints, latent datasets, generated images, and logs are excluded from the repository.

---

# Future Improvements

Potential future directions include:

* DiT-L/2 or DiT-XL/2 training
* EMA parameter averaging
* Improved latent priors
* Better frame filtering
* Increased diffusion sampling steps
* Comparison with GAN-based face generation models

---

# Academic Integrity

All images were generated exclusively using the provided CelebV-HQ dataset and the trained diffusion model.

No external image generation services (e.g., Midjourney, DALL-E, Stable Diffusion web services) were used.

No real face images were scraped from the internet.

---

# Author

**Keumyong Lee**

Deep Generative Models (2026 Spring)

Ulsan National Institute of Science and Technology (UNIST)
