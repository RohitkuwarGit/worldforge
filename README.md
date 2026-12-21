# WorldForge: Action-Conditioned Generative World Model Simulator

WorldForge is an action-conditioned world model. Given a starting image and real-time actions (MOVE_FORWARD, TURN_LEFT, PICK_OBJECT), a Diffusion Transformer (DiT) generates the next video frames autoregressively, keeping object permanence and spatial geometry. Frames stream to the browser over WebRTC.

Built as Infotact Project 2 (Frontier Generative AI Engineering Vol. III).

## Modules

1. **Latent Video Tokenizer (3D causal VAE):** compresses frames into a spatiotemporal latent space.
2. **Action-Conditioned DiT (PyTorch):** predicts the next denoised latent from the previous N latent frames plus an action embedding.
3. **Consistency Distillation:** cuts a 50-step denoiser to 2-4 steps for real-time generation.
4. **Interactive WebRTC Playground (React, aiortc):** captures keyboard input, sends actions over a DataChannel, and renders the generated stream.

## Project Structure

    worldforge/
    ├── data/           # dataset curation, latent encoding
    ├── models/         # VAE, action-conditioned DiT
    ├── training/       # training loops, configs, logging
    ├── distillation/   # consistency distillation, step reduction
    ├── eval/           # controllability and coherence audits
    ├── backend/        # aiortc server, Gym-compatible agent API
    ├── frontend/       # React + Canvas playground
    ├── configs/        # experiment configs (YAML)
    └── requirements.txt

## Setup

    git clone https://github.com/RohitkuwarGit/worldforge.git
    cd worldforge
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Roadmap

| Stage | World Model | Streaming and UI |
|-------|-------------|------------------|
| Week 1 | Action-labeled dataset, VAE latent encoding | React canvas and aiortc dummy video stream |
| Week 2 | Action-conditioned DiT | W/A/S/D over WebRTC DataChannel (<15 ms) |
| Mid review | Controllability audit (Turn Left vs Turn Right) | Visual coherence over 30+ frames |
| Week 3 | Few-step distillation | Noise-augmentation stabilization |
| Week 4 | Gym-compatible agent API | Side-by-side "Ground Truth vs Imagined World" view, FPS and latency counters |

## Team and Ownership

| Member | Role | Area |
|--------|------|------|
| Rohit Kuwar | Team lead | Integration, coherence audit, distillation, reviews |
| Perugu  Jyoshna | Member 2 | Data, VAE latents, agent API |
| Mohammad Yasir | Member 3 | Action-conditioned DiT, controllability audit |
| Prajwal kumar | Member 4 | WebRTC streaming and React UI |

## Team Rules

- Respect everyone and keep communication open.
- Meet your deadlines and ask for help early.
- Escalate unresolved conflicts to the supervisor or mentor.

## Workflow

1. Pick an issue and assign it to yourself.
2. Branch: `git checkout -b feature/short-description`
3. Make small commits with clear messages.
4. Open a pull request into `main` and get one review before merging.

## License

MIT, see [LICENSE](LICENSE).
## Data pipeline (Week 2)

1. `python src/generate_dataset.py` creates MiniGrid (frame, action, next_frame) pairs at 128x128.
2. `python src/encode_latents.py` reads that .pt file and encodes the frames with sd-vae-ft-mse into 4x16x16 latents.

Run the generator first, because the encoder depends on its output.
