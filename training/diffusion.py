import torch
import torch.nn as nn


class DiffusionScheduler(nn.Module):
    def __init__(
        self,
        num_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02
    ):
        super().__init__()

        self.num_timesteps = num_timesteps

        betas = torch.linspace(
            beta_start,
            beta_end,
            num_timesteps
        )

        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)

        self.register_buffer(
            "sqrt_alpha_cumprod",
            torch.sqrt(alpha_cumprod)
        )

        self.register_buffer(
            "sqrt_one_minus_alpha_cumprod",
            torch.sqrt(1.0 - alpha_cumprod)
        )

    def extract(self, values, timesteps, shape):
        result = values[timesteps]
        return result.reshape(
            timesteps.shape[0],
            *([1] * (len(shape) - 1))
        )

    def add_noise(self, clean_latents, noise, timesteps):
        sqrt_alpha = self.extract(
            self.sqrt_alpha_cumprod,
            timesteps,
            clean_latents.shape
        )

        sqrt_one_minus_alpha = self.extract(
            self.sqrt_one_minus_alpha_cumprod,
            timesteps,
            clean_latents.shape
        )

        noisy_latents = (
            sqrt_alpha * clean_latents
            + sqrt_one_minus_alpha * noise
        )

        return noisy_latents

    def training_target(self, clean_latents):
        noise = torch.randn_like(clean_latents)

        timesteps = torch.randint(
            0,
            self.num_timesteps,
            (clean_latents.shape[0],),
            device=clean_latents.device
        )

        noisy_latents = self.add_noise(
            clean_latents,
            noise,
            timesteps
        )

        return noisy_latents, noise, timesteps