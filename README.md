# WorldForge

WorldForge is an action-conditioned generative world model. Given the current frame or state and an agent's action, it predicts the next frame or state, so it can imagine how the world changes as the agent acts.

Built as Infotact Project 1 (Frontier Generative AI Engineering Vol. III).

## Overview

- **Input:** current observation (frame or state) and an action
- **Output:** predicted next observation
- **Goal:** a model that stays accurate over multi-step rollouts, not just single-step predictions

## Planned Architecture

1. **Encoder:** compresses observations into a latent representation
2. **Dynamics model:** predicts the next latent state from the current latent and the action
3. **Decoder:** reconstructs the predicted observation from the latent

This may change as experiments progress.

## Project Structure

    worldforge/
    ├── data/        # datasets and preprocessing scripts
    ├── models/      # encoder, dynamics model, decoder
    ├── training/    # training loops and experiment tracking
    ├── eval/        # metrics, rollout evaluation, demos
    ├── configs/     # experiment configs (YAML)
    └── requirements.txt

## Setup

    git clone https://github.com/RohitkuwarGit/worldforge.git
    cd worldforge
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Team and Ownership

| Member | Role | Area |
|--------|------|------|
| Rohit Kuwar | Team lead | Integration, code review |
| Perugu  Jyoshna | Member 2 | Data and preprocessing |
| Mohammad Yasir| Member 3 | Model architecture |
|  Prajwal kumar | Member 4| Training and evaluation |

## Workflow

1. Pick an issue and assign it to yourself.
2. Create a branch: `git checkout -b feature/short-description`
3. Commit small, clear changes.
4. Open a pull request into `main`.
5. Get at least one review before merging.

Never push directly to `main`.

## License

MIT, see [LICENSE](LICENSE).
