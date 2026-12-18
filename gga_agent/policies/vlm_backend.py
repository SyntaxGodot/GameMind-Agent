"""Local VLM backend using transformers."""

from __future__ import annotations

import io
import json
import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from gga_agent.utils.logging import get_logger

__all__ = ["LLaVABackend"]

_LOG = get_logger(__name__)


class LLaVABackend:
    """Wraps LLaVA-1.5 for local inference on the competition GPU."""

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        *,
        local_files_only: bool | None = None,
    ) -> None:
        _LOG.info("Loading VLM %s...", model_id)
        if local_files_only is None:
            local_files_only = bool(
                os.environ.get("KAGGLE_IS_COMPETITION_RERUN") or os.environ.get("HF_HUB_OFFLINE")
            )
        processor_cls: Any = AutoProcessor
        model_cls: Any = AutoModelForVision2Seq
        self.processor = processor_cls.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = model_cls.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
        self.model.eval()

    def decide(self, prompt: str, image: bytes | np.ndarray | None = None) -> dict[str, Any]:
        """Generate a JSON action from the visual prompt."""
        if image is None:
            return {"tool": "skip", "params": {}}

        if isinstance(image, (bytes, bytearray, memoryview)):
            pil_image = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            arr = np.asarray(image)
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(arr).convert("RGB")

        full_prompt = (
            f"USER: <image>\n{prompt}\n"
            "Reply ONLY with a valid JSON object containing 'tool' and 'params'. "
            "Do not include any other text.\nASSISTANT:"
        )

        device = next(self.model.parameters()).device
        inputs = self.processor(text=full_prompt, images=pil_image, return_tensors="pt").to(device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
            )

        text = str(self.processor.decode(output[0], skip_special_tokens=True))
        _LOG.debug("VLM Output: %s", text)

        try:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end < start:
                return {"tool": "skip", "params": {}}
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else {"tool": "skip", "params": {}}
        except Exception:
            _LOG.warning("VLM failed to output JSON; falling back to skip")
            return {"tool": "skip", "params": {}}

    def reflect(self, prompt: str) -> list[str]:
        """Ask the VLM for a reflection (no image)."""
        del prompt
        return []
