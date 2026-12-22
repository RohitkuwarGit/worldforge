"""Gymnasium API around the WorldForge world model."""
import gymnasium as gym
import numpy as np
import torch

LATENT_SHAPE = (4, 16, 16)


def placeholder_model(z, action):
    """Stand-in until the DiT is ready: returns the latent unchanged."""
    return z


class WorldForgeEnv(gym.Env):
    def __init__(self, start_latents, model=placeholder_model, max_steps=100):
        self.start_latents = start_latents  # [N, 4, 16, 16]
        self.model = model
        self.max_steps = max_steps
        self.action_space = gym.spaces.Discrete(3)  # left, right, forward
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, LATENT_SHAPE, np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        i = int(self.np_random.integers(len(self.start_latents)))
        self.z = self.start_latents[i:i + 1].float()
        self.steps = 0
        return self.z[0].numpy(), {}

    @torch.no_grad()
    def step(self, action):
        self.z = self.model(self.z, torch.tensor([int(action)]))
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return self.z[0].cpu().numpy(), 0.0, False, truncated, {}


if __name__ == "__main__":
    env = WorldForgeEnv(torch.randn(8, *LATENT_SHAPE), max_steps=5)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
    print("ok", obs.shape, env.steps)
