import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from latent_dataset import LatentWorldDataset


def test_context_stays_inside_one_episode(tmp_path):
    # episode 0 goes to val, episode 1 to train; 6 frames each
    ep = torch.tensor([0] * 6 + [1] * 6)
    z = torch.arange(12).float().view(12, 1, 1, 1)
    path = tmp_path / "fake.pt"
    torch.save({"latents": z, "actions": torch.arange(12), "episodes": ep}, path)

    for split, start in (("val", 0), ("train", 6)):
        data = LatentWorldDataset(path, context=4, split=split)
        assert len(data) == 2
        context, action, target = data[0]
        assert context.flatten().tolist() == [start + k for k in range(4)]
        assert action.item() == start + 3
        assert target.item() == start + 4
