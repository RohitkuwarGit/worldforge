# Member 2 Integration
`backend/app/simulator/model_adapter.py` is the intended adapter location.
Confirm with Member 2:
- exact callable signature
- input frame/latent shape and device
- action vocabulary and IDs
- returned frame format, resolution and color order
Do not assume the sample conceptual signature is already implemented by Member 2.
