
import torch
import torch.nn as nn
import math


class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.network = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, timesteps):
        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half_dim,
                device=timesteps.device
            ) / max(half_dim - 1, 1)
        )

        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )

        if self.dim % 2:
            embedding = torch.nn.functional.pad(embedding, (0, 1))

        return self.network(embedding)


class ActionEmbedding(nn.Module):
    def __init__(self, num_actions, dim):
        super().__init__()
        self.embedding = nn.Embedding(num_actions, dim)

    def forward(self, actions):
        return self.embedding(actions.long())
