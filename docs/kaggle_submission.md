# Kaggle Submission Guide

This guide walks through submitting GameMind-Agent to the
[Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
competition.

## Prerequisites

- A Kaggle account with the competition rules accepted.
- The competition dataset attached to the notebook.
- Any model weights attached as a separate Kaggle dataset.
- The repository installed inside the notebook environment.

## Notebook structure

The submission notebook (`notebooks/kaggle_submission.ipynb`) has three cells:

1. **Markdown header** — explains the notebook.
2. **`%%writefile` cell** — writes the `Agent` shim to `/kaggle/working/agent.py`.
3. **Final cell** — imports `gga_agent.kaggle.notebook_cell` and calls `main()`.

That third cell is what starts the inference server.

## Required code

The competition's data page says the last cell must run:

```python
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
GGAInferenceServer().run()
```
