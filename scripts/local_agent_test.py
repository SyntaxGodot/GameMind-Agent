"""Local agent wrapper for the gga.game harness."""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset")))

from gga_agent.kaggle.agent_entry import Agent as BaseAgent


class Agent(BaseAgent):
    """Wrapper that inherits from our main Agent implementation."""

    def __init__(self) -> None:
        # Set use_vlm=False if you don't have a GPU locally
        super().__init__(policy="hybrid", policy_kwargs={"use_vlm": False})
