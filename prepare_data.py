r"""Build data/training_pairs.pt from Member 1's latents file.

Usage: py prepare_data.py path\to\latents_v2.pt
"""
import os
import sys

import torch

CONTEXT_FRAMES = 4
OUTPUT_PATH = "data/training_pairs.pt"


def build_pairs(latents, actions, episodes, is_val):
    contexts, targets, pair_actions, pair_val = [], [], [], []

    for episode in episodes.unique():
        indices = torch.nonzero(episodes == episode).squeeze(1)

        # Samples need CONTEXT_FRAMES previous frames inside the same episode
        for position in range(CONTEXT_FRAMES, len(indices)):
            target_index = indices[position]
            context_indices = indices[position - CONTEXT_FRAMES:position]

            contexts.append(latents[context_indices])
            targets.append(latents[target_index])
            # actions[i] is taken at frame i and produces frame i + 1
            pair_actions.append(actions[context_indices[-1]])
            pair_val.append(is_val[target_index])

    return {
        "context_latents": torch.stack(contexts),
        "target_latents": torch.stack(targets),
        "actions": torch.stack(pair_actions).long(),
        "is_val": torch.stack(pair_val).bool(),
    }


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    data = torch.load(sys.argv[1], map_location="cpu", weights_only=False)

    pairs = build_pairs(
        data["latents"].float(),
        data["actions"],
        data["episodes"],
        data["is_val"],
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    torch.save(pairs, OUTPUT_PATH)

    val_count = int(pairs["is_val"].sum())
    print("Saved", OUTPUT_PATH)
    print("context_latents:", tuple(pairs["context_latents"].shape))
    print("target_latents:", tuple(pairs["target_latents"].shape))
    print("train / val samples:", len(pairs["actions"]) - val_count, "/", val_count)
    print("action counts:", torch.bincount(pairs["actions"]).tolist())


if __name__ == "__main__":
    main()