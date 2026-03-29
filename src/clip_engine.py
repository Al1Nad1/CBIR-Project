import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np

class ClipEngine:
    def __init__(self):
        print("Loading Text-Search AI (CLIP)...")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def get_image_embedding(self, image_path: str):
        # 1. Open the real image
        image = Image.open(image_path).convert("RGB")
        
        # 2. Pass the image AND a "dummy text" to force the correct output format
        inputs = self.processor(text=["dummy"], images=image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        # 3. Explicitly extract ONLY the image vector from the output object
            vec = outputs.image_embeds[0].numpy().flatten()
            
        return vec / np.linalg.norm(vec)

    def get_text_embedding(self, text: str):
        # 1. Create a "dummy image" 
        dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # 2. Pass the real text AND the dummy image to force the correct output format
        inputs = self.processor(text=[text], images=dummy_image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        # 3. Explicitly extract ONLY the text vector from the output object
            vec = outputs.text_embeds[0].numpy().flatten()
            
        return vec / np.linalg.norm(vec)