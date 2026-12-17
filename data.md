# Data (Member 1)

Drive folder: <paste your Drive share link>

## Files
- latents.pt: latents (N, 4, 16, 16), actions, episodes
- minigrid_data.npz: raw 128x128 frames

## Format
- Environment: MiniGrid, random actions
- Actions: 0 = left, 1 = right, 2 = forward
- Frame size: 128x128, encoded with stabilityai/sd-vae-ft-mse
- Latent shape: 4 x 16 x 16
- Current size: 5000 frames (test set). A bigger v2 set will use the same format.
