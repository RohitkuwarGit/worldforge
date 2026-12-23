import torch
from torch.utils.data import Dataset

class LatentWorldDataset(Dataset):
    """Returns (past N latents, action, next latent). Split by episode."""
    def __init__(self, path, context=4, split="train"):
        d = torch.load(path)
        self.z, self.a, self.ep = d["latents"], d["actions"], d["episodes"]
        self.N = context
        is_val = (self.ep % 10 == 0)
        self.idx = []
        for i in range(context - 1, len(self.z) - 1):
            same_episode = self.ep[i - context + 1] == self.ep[i + 1]
            right_split = is_val[i + 1] == (split == "val")
            if same_episode and right_split:
                self.idx.append(i)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        return self.z[i - self.N + 1 : i + 1], self.a[i], self.z[i + 1]
