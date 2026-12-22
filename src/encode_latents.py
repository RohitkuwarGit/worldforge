"""Encode MiniGrid (frame, action, next_frame) pairs into VAE latents.

Input : data/pairs.pt from src/generate_dataset.py
        frame, next_frame: uint8 (N, 128, 128, 3); action: (N,)
Output: latents.pt with z, action, z_next  (z: N x 4 x 16 x 16)
"""
import argparse

import torch
from diffusers import AutoencoderKL

SCALE = 0.18215  # standard SD VAE latent scaling factor
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_vae():
    return AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()


@torch.no_grad()
def encode_frames(vae, frames: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    """frames: (N, 128, 128, 3) uint8 -> latents: (N, 4, 16, 16)."""
    out = []
    for i in range(0, len(frames), batch_size):
        x = frames[i:i + batch_size].float().permute(0, 3, 1, 2)
        x = (x / 127.5 - 1.0).to(device)
        z = vae.encode(x).latent_dist.mode() * SCALE  # mode() gives repeatable latents
        out.append(z.cpu())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/pairs.pt")
    p.add_argument("--out", default="latents.pt")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    data = torch.load(args.data)
    vae = load_vae()
    z = encode_frames(vae, data["frame"], args.batch_size)
    z_next = encode_frames(vae, data["next_frame"], args.batch_size)
    action = data["action"].long()

    torch.save({"z": z, "action": action, "z_next": z_next}, args.out)
    print(f"saved {args.out}: z {tuple(z.shape)}, action {tuple(action.shape)}")


if __name__ == "__main__":
    main()
