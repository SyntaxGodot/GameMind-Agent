"""Local agent wrapper for the gga.game harness."""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset")))

from gga_agent.kaggle.agent_entry import Agent as BaseAgent


class Agent(BaseAgent):
    """Wrapper that inherits from our main Agent implementation."""

    def __init__(self) -> None:
        # Change this to "explorer" or "image"
        super().__init__(policy="heuristic", policy_kwargs={"mode": "image"})
