# Week 2 Notes (Member 1)

## What I did
- Built the latent data loader (src/latent_dataset.py): returns the past 4 latents, the action and the next latent, with a train/val split by episode
- Added eval metrics (src/eval_metrics.py): PSNR, SSIM and LPIPS
- Recorded and encoded a larger dataset: 24,000 MiniGrid frames (128x128), latents of shape (24000, 4, 16, 16), saved in Google Drive
- Train examples: 21,259 | Val examples: 1,437

## Next
- 30-frame coherence check for the mid review (needs the first model from Member 2)
- Week 3: noise-augmentation stabilization
