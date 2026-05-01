"""
Rebuild FAISS index and image_paths.npy from necklace dataset images.
Uses the same OpenCLIP model (ViT-B-32 / laion2b_s34b_b79k) as the app.
"""
import os
import glob
import numpy as np
import torch
import faiss
import open_clip
from PIL import Image
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(BASE_DIR)
IMAGE_DIR = os.path.join(WORKSPACE_DIR, "dataset", "_kaggle_cache", "dataset", "necklace")
OUTPUT_INDEX = os.path.join(WORKSPACE_DIR, "jewellery_index.faiss")
OUTPUT_PATHS = os.path.join(WORKSPACE_DIR, "image_paths.npy")

def main():
    # Collect images
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
    image_files = sorted(set(image_files))
    print(f"Found {len(image_files)} images in {IMAGE_DIR}")
    if not image_files:
        print("No images found. Exiting.")
        return

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading OpenCLIP ViT-B-32 on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()

    # Encode all images
    embeddings = []
    valid_paths = []
    batch_size = 32

    for i in tqdm(range(0, len(image_files), batch_size), desc="Encoding"):
        batch_files = image_files[i : i + batch_size]
        batch_tensors = []
        batch_valid = []
        for fpath in batch_files:
            try:
                img = Image.open(fpath).convert("RGB")
                batch_tensors.append(preprocess(img))
                batch_valid.append(fpath)
            except Exception as e:
                print(f"Skipping {fpath}: {e}")
        if not batch_tensors:
            continue
        batch_tensor = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch_tensor).cpu().numpy()
        # Normalize
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / norms
        embeddings.append(emb.astype(np.float32))
        valid_paths.extend(batch_valid)

    all_embeddings = np.vstack(embeddings)
    print(f"Encoded {all_embeddings.shape[0]} images, dim={all_embeddings.shape[1]}")

    # Build FAISS index (Inner Product for cosine similarity on normalized vectors)
    dim = all_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(all_embeddings)
    print(f"FAISS index built with {index.ntotal} vectors")

    # Save
    faiss.write_index(index, OUTPUT_INDEX)
    np.save(OUTPUT_PATHS, np.array(valid_paths))
    print(f"Saved index to {OUTPUT_INDEX}")
    print(f"Saved paths to {OUTPUT_PATHS}")

if __name__ == "__main__":
    main()
