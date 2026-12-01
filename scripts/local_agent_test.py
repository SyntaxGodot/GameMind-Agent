import random

class Agent:
    def __init__(self):
        pass

    def step(self, obs, tools):
        # Return a random click in the center of the screen
        if random.random() < 0.5:
            return {"tool": "click", "params": {"x": 320, "y": 240}}
        return {"tool": "skip", "params": {}}