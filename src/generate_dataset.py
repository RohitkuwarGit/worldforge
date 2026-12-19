"""Generate (frame, action, next_frame) pairs from MiniGrid for WorldForge."""
import argparse
import numpy as np
import torch
import gymnasium as gym
import minigrid  # noqa: F401  (registers MiniGrid envs)


def collect(env_id: str, n_pairs: int, size: int, seed: int):
    env = gym.make(env_id, render_mode="rgb_array")
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    frames, actions, next_frames = [], [], []

    def render():
        from PIL import Image
        img = Image.fromarray(env.render()).resize((size, size))
        return np.asarray(img, dtype=np.uint8)

    frame = render()
    while len(frames) < n_pairs:
        action = int(rng.integers(0, 3))  # 0=left, 1=right, 2=forward
        _, _, terminated, truncated, _ = env.step(action)
        next_frame = render()
        frames.append(frame)
        actions.append(action)
        next_frames.append(next_frame)
        frame = next_frame
        if terminated or truncated:
            env.reset(seed=int(rng.integers(0, 1_000_000)))
            frame = render()
    return (
        torch.from_numpy(np.stack(frames)),
        torch.tensor(actions),
        torch.from_numpy(np.stack(next_frames)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="MiniGrid-Empty-8x8-v0")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/pairs.pt")
    a = p.parse_args()

    x, act, x_next = collect(a.env, a.n, a.size, a.seed)
    torch.save({"frame": x, "action": act, "next_frame": x_next}, a.out)
    print(f"saved {len(act)} pairs to {a.out}")
