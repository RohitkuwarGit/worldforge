import torch
import torch.nn as nn

from models.embeddings import TimestepEmbedding, ActionEmbedding


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        # Shift, scale and gate for both the attention and the MLP branch
        self.condition_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6)
        )

        # Start every block as identity so training begins stable
        nn.init.zeros_(self.condition_projection[1].weight)
        nn.init.zeros_(self.condition_projection[1].bias)

    def forward(self, x, condition):
        (
            shift_attn, scale_attn, gate_attn,
            shift_mlp, scale_mlp, gate_mlp
        ) = self.condition_projection(condition).unsqueeze(1).chunk(6, dim=-1)

        normalized = self.norm1(x) * (1 + scale_attn) + shift_attn

        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False
        )

        x = x + gate_attn * attended

        normalized = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(normalized)

        return x


class ActionConditionedDiT(nn.Module):
    def __init__(
        self,
        latent_channels=4,
        latent_size=16,
        num_actions=3,
        context_frames=4,
        patch_size=2,
        dim=256,
        depth=6,
        num_heads=8
    ):
        super().__init__()

        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.context_frames = context_frames
        self.patch_size = patch_size

        input_channels = latent_channels * (context_frames + 1)

        self.patch_embedding = nn.Conv2d(
            input_channels,
            dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Learned position of every patch, so the model knows where it is
        num_patches = (latent_size // patch_size) ** 2
        self.position_embedding = nn.Parameter(
            torch.randn(1, num_patches, dim) * 0.02
        )

        self.timestep_embedding = TimestepEmbedding(dim)
        self.action_embedding = ActionEmbedding(num_actions, dim)

        self.blocks = nn.ModuleList([
            DiTBlock(dim, num_heads)
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(dim)

        self.output_layer = nn.Linear(
            dim,
            latent_channels * patch_size * patch_size
        )

    def forward(self, context_latents, noisy_next_latent, timesteps, actions):

        # Combine previous frames and noisy next frame
        x = torch.cat(
            [context_latents.flatten(1, 2), noisy_next_latent],
            dim=1
        )

        x = self.patch_embedding(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.position_embedding

        condition = (
            self.timestep_embedding(timesteps)
            + self.action_embedding(actions)
        )

        for block in self.blocks:
            x = block(x, condition)

        x = self.final_norm(x)
        x = self.output_layer(x)

        batch_size = x.shape[0]
        grid_size = self.latent_size // self.patch_size

        x = x.reshape(
            batch_size,
            grid_size,
            grid_size,
            self.latent_channels,
            self.patch_size,
            self.patch_size
        )

        x = x.permute(0, 3, 1, 4, 2, 5)

        x = x.reshape(
            batch_size,
            self.latent_channels,
            self.latent_size,
            self.latent_size
        )

        return x