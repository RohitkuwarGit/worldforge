import numpy as np, torch, lpips
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

_lp = lpips.LPIPS(net="alex")

def evaluate(real, fake):
    """real, fake: uint8 arrays, shape (N, 128, 128, 3).
    Higher PSNR/SSIM is better, lower LPIPS is better."""
    p = np.mean([psnr(r, f, data_range=255) for r, f in zip(real, fake)])
    s = np.mean([ssim(r, f, channel_axis=2, data_range=255) for r, f in zip(real, fake)])
    to_t = lambda x: torch.from_numpy(x).permute(0, 3, 1, 2).float() / 127.5 - 1
    with torch.no_grad():
        l = _lp(to_t(real), to_t(fake)).mean().item()
    return {"PSNR": round(float(p), 2), "SSIM": round(float(s), 4), "LPIPS": round(l, 4)}
