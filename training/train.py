import csv
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.dit import ActionConditionedDiT
from training.diffusion import DiffusionScheduler


# Configuration
DATA_PATH = "data/training_pairs.pt"
CHECKPOINT_DIR = "checkpoints"
LOG_PATH = os.path.join(CHECKPOINT_DIR, "loss_log.csv")
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4


def load_dataset():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Prepare training pairs first."
        )

    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False
    )

    contexts = data["context_latents"].float()
    targets = data["target_latents"].float()
    actions = data["actions"].long()

    if "is_val" in data:
        is_val = data["is_val"].bool()

        train_data = TensorDataset(
            contexts[~is_val],
            targets[~is_val],
            actions[~is_val]
        )

        val_data = TensorDataset(
            contexts[is_val],
            targets[is_val],
            actions[is_val]
        )
    else:
        train_data = TensorDataset(contexts, targets, actions)
        val_data = None

    return train_data, val_data


def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    train_data, val_data = load_dataset()

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = None

    if val_data is not None and len(val_data) > 0:
        val_loader = DataLoader(
            val_data,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

    model = ActionConditionedDiT().to(device)
    diffusion = DiffusionScheduler().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.MSELoss()
    best_val_loss = float("inf")

    with open(LOG_PATH, "w", newline="", encoding="utf-8") as log_file:
        csv.writer(log_file).writerow(["epoch", "train_loss", "val_loss"])

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        average_val_loss = ""

        for contexts, targets, actions in train_loader:
            contexts = contexts.to(device)
            targets = targets.to(device)
            actions = actions.to(device)

            noise = torch.randn_like(targets)

            timesteps = torch.randint(
                0,
                diffusion.num_timesteps,
                (targets.shape[0],),
                device=device
            )

            noisy_targets = diffusion.add_noise(
                targets,
                noise,
                timesteps
            )

            predicted_noise = model(
                contexts,
                noisy_targets,
                timesteps,
                actions
            )

            loss = loss_function(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Training Loss: {average_loss:.6f}"
        )

        if val_loader is not None:
            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for contexts, targets, actions in val_loader:
                    contexts = contexts.to(device)
                    targets = targets.to(device)
                    actions = actions.to(device)

                    noise = torch.randn_like(targets)

                    timesteps = torch.randint(
                        0,
                        diffusion.num_timesteps,
                        (targets.shape[0],),
                        device=device
                    )

                    noisy_targets = diffusion.add_noise(
                        targets,
                        noise,
                        timesteps
                    )

                    predicted_noise = model(
                        contexts,
                        noisy_targets,
                        timesteps,
                        actions
                    )

                    val_loss += loss_function(
                        predicted_noise,
                        noise
                    ).item()

            average_val_loss = val_loss / len(val_loader)

            print(f"Validation Loss: {average_val_loss:.6f}")

            if average_val_loss < best_val_loss:
                best_val_loss = average_val_loss

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch + 1,
                        "val_loss": best_val_loss
                    },
                    os.path.join(
                        CHECKPOINT_DIR,
                        "best_model.pt"
                    )
                )

                print("Best model checkpoint saved.")

        else:
            # Without a validation split, keep the newest model as the "best"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "train_loss": average_loss
                },
                os.path.join(CHECKPOINT_DIR, "best_model.pt")
            )

        with open(LOG_PATH, "a", newline="", encoding="utf-8") as log_file:
            csv.writer(log_file).writerow(
                [epoch + 1, f"{average_loss:.6f}", average_val_loss]
            )

    print("Training completed.")


if __name__ == "__main__":
    train()