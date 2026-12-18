# WorldForge: Week 2 Plan (18 Dec to 24 Dec 2026)

## Goal
Get each module working on its own with dummy data, following docs/interface_contracts.md, so integration can start in Week 3.

## Frame-to-latent decision
Main encoder: sd-vae-ft-mse. Backup: TAESD. Dataset: MiniGrid 128x128 frames, 3 actions, latent shape 4x16x16. See docs/week1_encoder_decision.md.

## Member 1: Data and latents
- Generate MiniGrid (frame, action, next_frame) pairs
- Encode frames to 4x16x16 latents and save to disk
- Write a reconstruction eval script
- Target: first batch of latents shared by 21 Dec

## Member 2: Model core
- Action-conditioned DiT skeleton (latent + action in, next latent out)
- Basic training loop, tested on dummy latents
- Target: model runs a forward and backward pass by 22 Dec

## Member 3: Streaming and UI
- React canvas that displays frames
- aiortc server with a DataChannel for actions
- FPS and latency counters, using dummy frames at first
- Target: canvas receives frames from the server by 22 Dec

## Lead
- Review pull requests within 24 hours
- Keep interface contracts up to date
- Start the Gym agent API stub
- Run a short team check-in on 23 Dec

## Rules
- Work on branches and open pull requests into main
- Update this plan if scope changes
