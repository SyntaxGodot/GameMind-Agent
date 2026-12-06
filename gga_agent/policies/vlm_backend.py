"""Local VLM backend using transformers."""

from __future__ import annotations

import io
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

from gga_agent.utils.logging import get_logger

__all__ = ["LLaVABackend"]

_LOG = get_logger(__name__)


class LLaVABackend:
    """Wraps LLaVA-1.5 for local inference on the competition GPU."""

    def __init__(self, model_id: str = "llava-hf/llava-1.5-7b-hf") -> None:
        _LOG.info("Loading VLM %s...", model_id)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.model.eval()

    def decide(self, prompt: str, image_bytes: bytes | None = None) -> dict:
        """Generate a JSON action from the visual prompt."""
        if image_bytes is None:
            return {"tool": "skip", "params": {}}

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Construct a strict prompt
        full_prompt = (
            f"USER: <image>\n{prompt}\n"
            "Reply ONLY with a valid JSON object containing 'tool' and 'params'. "
            "Do not include any other text.\nASSISTANT:"
        )

        inputs = self.processor(text=full_prompt, images=image, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            output = self.model.generate(
                **inputs, 
                max_new_tokens=64, 
                do_sample=False,
                temperature=0.0
            )
            
        text = self.processor.decode(output[0], skip_special_tokens=True)
        _LOG.debug("VLM Output: %s", text)
        
        # Extract JSON (simple heuristic)
        import json
        try:
            json_str = text[text.find("{"):text.rfind("}")+1]
            return json.loads(json_str)
        except Exception:
            _LOG.warning("VLM failed to output JSON; falling back to skip")
            return {"tool": "skip", "params": {}}

    def reflect(self, prompt: str) -> list[str]:
        """Ask the VLM for a reflection (no image)."""
        # For simplicity, we skip text-only reflection to save GPU time
        return []