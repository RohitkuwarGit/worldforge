"""Encode 128x128 MiniGrid frames into 4x16x16 latents with sd-vae-ft-mse."""
import torch
import numpy as np
from diffusers import AutoencoderKL

SCALE = 0.18215  # standard SD VAE latent scaling factor
device = "cuda" if torch.cuda.is_available() else "cpu"

vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()


@torch.no_grad()
def encode_frames(frames: np.ndarray) -> torch.Tensor:
    """frames: (N, 128, 128, 3) uint8 -> latents: (N, 4, 16, 16)."""
    x = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    x = x.to(device)
    latents = vae.encode(x).latent_dist.sample() * SCALE
    return latents.cpu()


if __name__ == "__main__":
    dummy = np.random.randint(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    out = encode_frames(dummy)
    print(out.shape)  # expect torch.Size([2, 4, 16, 16])
