import torch
from model.dit import ActionConditionedDiT

model = ActionConditionedDiT()

context = torch.randn(2, 4, 4, 16, 16)
noisy = torch.randn(2, 4, 16, 16)
timesteps = torch.randint(0, 1000, (2,))
actions = torch.tensor([0, 1])

output = model(context, noisy, timesteps, actions)

print("Input context:", context.shape)
print("Output shape:", output.shape)
print("Model parameters:", sum(p.numel() for p in model.parameters()))