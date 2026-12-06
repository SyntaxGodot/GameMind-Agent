"""Local VLM backend using transformers."""
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import io

class LLaVABackend:
    def __init__(self, model_id: str = "llava-hf/llava-1.5-7b-hf"):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id, 
            torch_dtype=torch.float16, 
            device_map="auto"
        )

    def decide(self, prompt: str, image_bytes: bytes) -> dict:
        # Decode the frame
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Format prompt for LLaVA
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to("cuda")
        
        # Generate
        output = self.model.generate(**inputs, max_new_tokens=50)
        text = self.processor.decode(output[0], skip_special_tokens=True)
        
        # Parse the text into a tool call...
        return {"tool": "click", "params": {"x": 320, "y": 240}}