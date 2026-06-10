import os
import copy
import argparse

import torch
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from tqdm import tqdm
from torchvision.utils import save_image
from diffusers import AutoencoderKL

from models import DiT_models
from diffusion import create_diffusion


class LatentDataset(Dataset):
    def __init__(self, latent_path):
        data = torch.load(latent_path, map_location="cpu")
        self.latents = data["latents"].float()
        print("Loaded latents:", self.latents.shape, self.latents.dtype)

    def __len__(self):
        return self.latents.shape[0]

    def __getitem__(self, idx):
        return self.latents[idx]


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = dict(ema_model.named_parameters())
    model_params = dict(model.named_parameters())

    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


@torch.no_grad()
def save_samples(
    accelerator,
    model,
    vae,
    diffusion,
    epoch,
    out_dir,
    latent_size=32,
    in_channels=4,
    num_sample=16,
    class_label=0,
    scaling_factor=0.18215,
):
    if not accelerator.is_main_process:
        return

    model = accelerator.unwrap_model(model)
    model.eval()

    device = accelerator.device

    z = torch.randn(
        num_sample,
        in_channels,
        latent_size,
        latent_size,
        device=device,
    )

    y = torch.full(
        (num_sample,),
        class_label,
        dtype=torch.long,
        device=device,
    )

    samples = diffusion.p_sample_loop(
        model.forward,
        z.shape,
        z,
        clip_denoised=False,
        model_kwargs={"y": y},
        progress=True,
        device=device,
    )

    samples = samples / scaling_factor

    imgs = vae.decode(samples).sample
    imgs = (imgs.clamp(-1, 1) + 1) / 2

    sample_dir = os.path.join(out_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    save_path = os.path.join(sample_dir, f"epoch_{epoch:04d}.png")
    save_image(imgs, save_path, nrow=4)

    print(f"Saved samples to {save_path}")

    model.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_path", type=str, default="./data/latents_sdvae_float32.pt")
    parser.add_argument("--out_dir", type=str, default="./checkpoints/dit_l2_celebvhq")
    parser.add_argument("--model", type=str, default="DiT-L/2")

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--start_epoch", type=int, default=None)

    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--class_label", type=int, default=0)

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--save_every", type=int, default=10)

    parser.add_argument("--vae_path", type=str, default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--sample_every", type=int, default=10)
    parser.add_argument("--num_sample", type=int, default=16)
    parser.add_argument("--scaling_factor", type=float, default=0.18215)

    args = parser.parse_args()

    accelerator = Accelerator(mixed_precision="fp16")
    device = accelerator.device

    if accelerator.is_main_process:
        os.makedirs(args.out_dir, exist_ok=True)

    dataset = LatentDataset(args.latent_path)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    model = DiT_models[args.model](
        input_size=args.latent_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    )

    ema = copy.deepcopy(model)
    requires_grad(ema, False)

    diffusion = create_diffusion(timestep_respacing="")

    vae = AutoencoderKL.from_pretrained(args.vae_path).to(device)
    vae.eval()
    vae.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
    )

    start_epoch = 0
    global_step = 0

    if args.resume is not None:
        print(f"Loading checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")

        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])

        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)

        print(f"Resume from checkpoint epoch={start_epoch}, global_step={global_step}")

    if args.start_epoch is not None:
        start_epoch = args.start_epoch
        print(f"Override start_epoch: {start_epoch}")

    model, ema, optimizer, loader = accelerator.prepare(
        model, ema, optimizer, loader
    )

    model.train()
    ema.eval()

    print("cuda is available:", torch.cuda.is_available())

    last_epoch = start_epoch

    for epoch in range(start_epoch, start_epoch + args.epochs):
        pbar = tqdm(
            loader,
            disable=not accelerator.is_main_process,
            desc=f"Epoch {epoch + 1}",
        )

        total_loss = 0.0
        num_steps = 0

        for x in pbar:
            x = x.to(device, non_blocking=True)

            t = torch.randint(
                0,
                diffusion.num_timesteps,
                (x.shape[0],),
                device=device,
            )

            y = torch.full(
                (x.shape[0],),
                args.class_label,
                dtype=torch.long,
                device=device,
            )

            loss_dict = diffusion.training_losses(
                model,
                x,
                t,
                model_kwargs={"y": y},
            )
            loss = loss_dict["loss"].mean()

            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            update_ema(
                accelerator.unwrap_model(ema),
                accelerator.unwrap_model(model),
                decay=args.ema_decay,
            )

            global_step += 1
            num_steps += 1
            total_loss += loss.detach().item()

            if accelerator.is_main_process:
                pbar.set_postfix({
                    "loss": f"{loss.detach().item():.4f}",
                    "step": global_step,
                })

        accelerator.wait_for_everyone()
        last_epoch = epoch + 1

        if accelerator.is_main_process:
            avg_loss = total_loss / max(num_steps, 1)
            print(f"[Epoch {epoch + 1}] loss={avg_loss:.6f}")

            if (epoch + 1) % args.save_every == 0:
                save_path = os.path.join(args.out_dir, f"ckpt_epoch_{epoch + 1}.pt")
                torch.save(
                    {
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "ema": accelerator.unwrap_model(ema).state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "args": vars(args),
                    },
                    save_path,
                )
                print("Saved:", save_path)

            if (epoch + 1) % args.sample_every == 0:
                save_samples(
                    accelerator=accelerator,
                    model=ema,
                    vae=vae,
                    diffusion=diffusion,
                    epoch=epoch + 1,
                    out_dir=args.out_dir,
                    latent_size=args.latent_size,
                    in_channels=args.in_channels,
                    num_sample=args.num_sample,
                    class_label=args.class_label,
                    scaling_factor=args.scaling_factor,
                )

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_path = os.path.join(args.out_dir, "final.pt")
        torch.save(
            {
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": accelerator.unwrap_model(ema).state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": last_epoch,
                "global_step": global_step,
                "args": vars(args),
            },
            save_path,
        )
        print("Saved:", save_path)


if __name__ == "__main__":
    main()