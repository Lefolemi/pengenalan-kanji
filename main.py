import os
import json
import faiss
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from preprocessing import preprocess_user_image
from build_index import extract_embedding

app = FastAPI(title="Pengenalan Kanji CBIR API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load FAISS index and metadata on startup
INDEX_PATH = "index/kanji.index"
META_PATH = "index/metadata.json"

if not os.path.exists(INDEX_PATH):
    raise RuntimeError("Index not found! Run augment.py and build_index.py first.")

index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

@app.get("/")
def health_check():
    return {"status": "online", "total_indexed_images": index.ntotal}

@app.post("/search")
async def search_kanji(file: UploadFile = File(...), top_k: int = 5):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    
    # 1. Clean & normalize the real-world camera/gallery photo
    cleaned_pil_img = preprocess_user_image(image_bytes)
    
    # 2. Extract feature vector
    query_vec = extract_embedding(cleaned_pil_img).reshape(1, -1).astype("float32")
    
    # 3. Search top 30 neighbors (so we can deduplicate augmented variants)
    distances, indices = index.search(query_vec, k=30)
    
    results = []
    seen_kanji = set()
    
    for score, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        item = metadata[idx]
        kanji = item["kanji"]
        
        # Keep only the highest-scoring match per unique Kanji character
        if kanji not in seen_kanji:
            seen_kanji.add(kanji)
            results.append({
                "kanji": kanji,
                "similarity_score": round(float(score), 4),
                "matched_reference": item["filename"]
            })
            
        if len(results) >= top_k:
            break

    return {
        "query_filename": file.filename,
        "matches": results
    }