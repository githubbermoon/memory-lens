from fastapi import FastAPI, UploadFile, File
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import io
import torch

# This is the code that would run on the Nebius instance
app = FastAPI()

# Load model and processor
model_id = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_id)
processor = CLIPProcessor.from_pretrained(model_id)

@app.post("/embed")
async def embed_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))
    
    inputs = processor(images=image, return_tensors="pt")
    
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    
    # Normalize the features
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    
    return {"embedding": image_features[0].tolist()}

@app.get("/health")
def health():
    return {"status": "ok"}
