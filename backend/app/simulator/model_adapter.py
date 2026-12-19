class ModelAdapter:
    # Integration placeholder. Confirm Member 2's exact API and data shapes first.
    def __init__(self, model=None):
        self.model = model

    def generate_next_frame(self, previous_frames, action):
        if self.model is None:
            raise RuntimeError("Member 2 model is not connected; run demo simulator instead.")
        return self.model.step(previous_frames, action)
