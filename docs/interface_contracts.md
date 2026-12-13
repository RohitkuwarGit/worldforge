# Interface Contracts

## Latents (Member 1 -> Member 2)
- Shape: [B, C, H, W] float32, produced by the VAE encoder

## Actions (Gym agent API -> Model)
- Format: discrete action id or one-hot vector, TBD

## Frames (Model -> Streaming)
- Output: decoded RGB frame, uint8, [H, W, 3]
