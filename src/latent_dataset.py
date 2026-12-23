"""Training pairs (z, action, z_next) from latents_v2.pt."""
import torch
from torch.utils.data import Dataset


class LatentPairs(Dataset):
    """File keys: latents [N,4,16,16], actions [N], episodes [N], is_val [N].

    Assumes frames are stored in time order and actions[i] is the action
    that leads from frame i to frame i + 1.
    """

    def __init__(self, path, split="train"):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        data = torch.load(path, map_location="cpu")
        self.latents = data["latents"].float()
        self.actions = data["actions"].long()
        episodes = data["episodes"]
        is_val = data["is_val"].bool()

        # never pair frames across an episode boundary
        keep = episodes[:-1] == episodes[1:]
        keep &= is_val[:-1] == (split == "val")
        self.index = keep.nonzero(as_tuple=True)[0]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = int(self.index[i])
        return self.latents[j], self.actions[j], self.latents[j + 1]


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "latents_v2.pt"
    for split in ("train", "val"):
        ds = LatentPairs(path, split)
        z, a, z_next = ds[0]
        print(split, len(ds), tuple(z.shape), int(a), tuple(z_next.shape))