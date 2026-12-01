"""Local test agent for Windows."""
from gga.protocol import Action

class Agent:
    def __init__(self):
        pass

    def step(self, obs, tools):
        # Just press the space key to see if it works
        return Action(tool="press_key", params={"key": "Space"})