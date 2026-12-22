# Interface Contracts

## Latents (Member 1 -> Member 2)
- Shape: [B, 4, 16, 16] float32, from sd-vae-ft-mse
- Already multiplied by the scale factor 0.18215
- File: latents.pt with keys z, action, z_next

## Actions (Gym agent API -> Model)
- Format: discrete action id, int64, shape [B]
- 0 = turn left, 1 = turn right, 2 = move forward

## Model (Member 2)
- Input: z [B, 4, 16, 16] and action [B]
- Output: predicted z_next [B, 4, 16, 16]

## Frames (Model -> Streaming)
- Divide latents by 0.18215 before VAE decoding
- Output: decoded RGB frame, uint8, [128, 128, 3]
