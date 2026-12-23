# Week 1 Notes (Member 1)

## What I did
- Recorded a 5,000-frame MiniGrid dataset (128x128) with 3 actions: 0 = left, 1 = right, 2 = forward
- Encoded the frames to 4x16x16 latents using stabilityai/sd-vae-ft-mse
- Checked quality by comparing original frames with VAE reconstructions
- Saved data in Google Drive: <your link>

## Next (Week 2)
- Latent data loader
- Eval scripts (PSNR, SSIM, LPIPS)
- Record a bigger dataset with a validation split
