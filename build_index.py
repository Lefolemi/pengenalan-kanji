import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import faiss

AUG_DIR = "dataset/augmented"
INDEX_DIR = "index"
os.makedirs(INDEX_DIR, exist_ok=True)

# Load pre-trained ResNet34 and remove final classification layer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.ResNet34_Weights.DEFAULT
model = models.resnet34(weights=weights)
model.fc = nn.Identity()  # Outputs a 512-dim feature vector
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_embedding(pil_img: Image.Image) -> np.ndarray:
    tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        vec = model(tensor).cpu().numpy().flatten()
    # L2 Normalize so Inner Product == Cosine Similarity
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-10)

def build_faiss_index():
    files = sorted([f for f in os.listdir(AUG_DIR) if f.endswith(".png")])
    embeddings = []
    metadata = []

    print(f"Extracting features for {len(files)} images on {device}...")
    for idx, filename in enumerate(files):
        path = os.path.join(AUG_DIR, filename)
        img = Image.open(path).convert("RGB")
        vec = extract_embedding(img)
        
        embeddings.append(vec)
        metadata.append({
            "kanji": filename.split("_")[0],
            "filename": filename
        })

        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{len(files)}")

    embeddings_matrix = np.array(embeddings, dtype="float32")
    
    # Build FAISS Inner Product (Cosine Similarity) Index
    dimension = embeddings_matrix.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_matrix)

    faiss.write_index(index, os.path.join(INDEX_DIR, "kanji.index"))
    with open(os.path.join(INDEX_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Index successfully built and saved!")

if __name__ == "__main__":
    build_faiss_index()