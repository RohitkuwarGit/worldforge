"""Encode MiniGrid (frame, action, next_frame) pairs into VAE latents.

Input : .npz with frames, actions, next_frames (uint8, N x 128 x 128 x 3 / N)
Output: latents.pt with z, action, z_next  (z: N x 4 x 16 x 16)
"""
import argparse
import numpy as np
import torch
from diffusers import AutoencoderKL

SCALE = 0.18215  # standard SD VAE latent scaling factor
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_vae():
    return AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()


@torch.no_grad()
def encode_frames(vae, frames: np.ndarray, batch_size: int = 64) -> torch.Tensor:
    """frames: (N, 128, 128, 3) uint8 -> latents: (N, 4, 16, 16)."""
    out = []
    for i in range(0, len(frames), batch_size):
        x = torch.from_numpy(frames[i:i + batch_size]).float().permute(0, 3, 1, 2)
        x = (x / 127.5 - 1.0).to(device)
        z = vae.encode(x).latent_dist.sample() * SCALE
        out.append(z.cpu())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="minigrid_pairs.npz")
    p.add_argument("--out", default="latents.pt")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    vae = load_vae()
    d = np.load(args.data)
    z = encode_frames(vae, d["frames"], args.batch_size)
    z_next = encode_frames(vae, d["next_frames"], args.batch_size)
    action = torch.from_numpy(d["actions"]).long()

    torch.save({"z": z, "action": action, "z_next": z_next}, args.out)
    print(f"saved {args.out}: z {tuple(z.shape)}, action {tuple(action.shape)}")


if __name__ == "__main__":
    main()
