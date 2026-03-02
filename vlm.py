import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F

# Load model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def check_claim(image_path, claim_text, threshold=0.25):
    # Load image
    image = Image.open(image_path)

    # Process inputs
    inputs = processor(text=[claim_text], images=image, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Forward pass
    outputs = model(**inputs)

    # Normalize embeddings
    image_emb = outputs.image_embeds
    text_emb = outputs.text_embeds

    image_emb = F.normalize(image_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)

    # Cosine similarity
    similarity = torch.matmul(image_emb, text_emb.T).item()

    print(f"Similarity Score: {similarity:.4f}")

    if similarity < threshold:
        print("⚠️ Potential inconsistency detected.")
    else:
        print("✓ Image and claim are consistent.")

# Example
check_claim("image.png", "Rear bumper damaged due to collision.")