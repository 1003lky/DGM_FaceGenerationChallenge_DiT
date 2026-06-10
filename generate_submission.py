import os
import json
import argparse
import zipfile
from PIL import Image

import torch
from diffusers import AutoencoderKL
from tqdm import tqdm

from models import DiT_models
from diffusion import create_diffusion


def tensor_to_pil(x):
    x = x.detach().cpu().clamp(0, 1)
    x = (x * 255).to(torch.uint8)
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./submission_images")
    parser.add_argument("--zip_path", type=str, default="./submission.zip")

    parser.add_argument("--model", type=str, default="DiT-B/2")
    parser.add_argument("--vae_path", type=str, default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--class_label", type=int, default=0)
    parser.add_argument("--scaling_factor", type=float, default=0.18215)

    parser.add_argument("--num_images", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_sampling_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jpeg_quality", type=int, default=95)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    print("seed:", args.seed)

    model = DiT_models[args.model](
        input_size=args.latent_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state_dict)
    model.eval()

    vae = AutoencoderKL.from_pretrained(args.vae_path).to(device)
    vae.eval()
    vae.requires_grad_(False)

    diffusion = create_diffusion(str(args.num_sampling_steps))

    saved = 0

    with torch.no_grad():
        pbar = tqdm(total=args.num_images)

        while saved < args.num_images:
            cur_bs = min(args.batch_size, args.num_images - saved)

            z = torch.randn(
                cur_bs,
                args.in_channels,
                args.latent_size,
                args.latent_size,
                device=device,
            )

            y = torch.full(
                (cur_bs,),
                args.class_label,
                dtype=torch.long,
                device=device,
            )

            samples = diffusion.p_sample_loop(
                model.forward,
                z.shape,
                z,
                clip_denoised=False,
                model_kwargs={"y": y},
                progress=False,
                device=device,
            )

            samples = samples / args.scaling_factor
            imgs = vae.decode(samples).sample
            imgs = (imgs.clamp(-1, 1) + 1) / 2

            for i in range(cur_bs):
                img = tensor_to_pil(imgs[i])
                img_path = os.path.join(args.out_dir, f"img_{saved:04d}.jpg")
                img.save(img_path, quality=args.jpeg_quality)
                saved += 1
                pbar.update(1)

        pbar.close()

    meta = {
        "ckpt": args.ckpt,
        "model": args.model,
        "vae_path": args.vae_path,
        "seed": args.seed,
        "num_images": args.num_images,
        "num_sampling_steps": args.num_sampling_steps,
        "class_label": args.class_label,
        "scaling_factor": args.scaling_factor,
    }

    with open(os.path.join(args.out_dir, "generation_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    with zipfile.ZipFile(args.zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(args.num_images):
            filename = f"img_{i:04d}.jpg"
            img_path = os.path.join(args.out_dir, filename)
            zf.write(img_path, arcname=filename)

    print("Saved zip:", args.zip_path)


if __name__ == "__main__":
    main()