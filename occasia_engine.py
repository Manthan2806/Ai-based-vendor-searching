import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DATABASE_FOLDER = "images"
INDEX_FILE = "vendor_images.index"
MAPPING_FILE = "image_mapping.json"
CATALOG_FILE = "dataset_catalog.json"
MODEL_ID = "openai/clip-vit-base-patch32"
DIMENSION = 512
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_SCORE_THRESHOLD = 0.20


def format_display_title(filename: str) -> str:
    """Create a clean human-readable label solely from the real image filename."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
    spaced = re.sub(r"([a-zA-Z])(\d+)", r"\1 \2", spaced)
    spaced = spaced.replace("_", " ").replace("-", " ")
    cleaned = " ".join(spaced.split())
    return cleaned.title() if cleaned else filename


def infer_category_from_path(rel_path: str) -> Tuple[str, str]:
    """Infer a category slug and readable name from a relative subfolder path."""
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) > 1 and parts[0]:
        slug = parts[0]
        label = slug.replace("-", " ").replace("_", " ").title()
        if slug == "venues-estates":
            label = "Venues & Estates"
        return slug, label
    return "event-decor", "Event & Party Decor"


def load_catalog_data(catalog_file: str = CATALOG_FILE) -> Dict[str, Any]:
    """Load structured category and portfolio metadata from dataset_catalog.json."""
    if not os.path.isfile(catalog_file):
        return {"categories": [], "items": {}}
    with open(catalog_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "categories": data.get("categories", []),
        "items": data.get("items", {}),
    }


def list_database_images(database_folder: str = DATABASE_FOLDER) -> List[str]:
    """Recursively list supported image paths relative to database_folder using POSIX slashes."""
    if not os.path.exists(database_folder):
        return []
    found: List[str] = []
    for root, _, files in os.walk(database_folder):
        for fname in files:
            if fname.lower().endswith(SUPPORTED_EXTENSIONS):
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, database_folder).replace(os.sep, "/")
                found.append(rel_path)
    return sorted(found)


def build_enriched_items(
    image_names: List[str],
    catalog_data: Optional[Dict[str, Any]] = None,
    database_folder: str = DATABASE_FOLDER,
) -> List[Dict[str, Any]]:
    """Build enriched portfolio records using real indexed filenames and catalog metadata."""
    catalog = catalog_data if catalog_data is not None else load_catalog_data()
    items_meta = catalog.get("items", {})

    base_records: List[Dict[str, Any]] = []
    by_category: Dict[str, List[Dict[str, str]]] = {}

    for idx, rel_path in enumerate(image_names):
        disk_path = os.path.join(database_folder, rel_path)
        if not os.path.isfile(disk_path):
            continue

        meta = items_meta.get(rel_path, {})
        inferred_slug, inferred_name = infer_category_from_path(rel_path)
        category_slug = meta.get("category_slug") or inferred_slug
        category_name = meta.get("category") or inferred_name
        title = meta.get("portfolio_title") or format_display_title(rel_path)
        is_sample = bool(meta.get("is_sample", True))

        record = {
            "index": idx,
            "filename": rel_path,
            "display_title": title,
            "portfolio_title": title,
            "category": category_name,
            "category_slug": category_slug,
            "vendor_name": meta.get("vendor_name"),
            "location": meta.get("location"),
            "is_sample": is_sample,
            "style_summary": meta.get("style_summary") or "",
            "image_url": f"/images/{rel_path}",
        }
        base_records.append(record)
        by_category.setdefault(category_slug, []).append(
            {
                "filename": rel_path,
                "portfolio_title": title,
                "image_url": f"/images/{rel_path}",
            }
        )

    for record in base_records:
        record["gallery"] = by_category.get(record["category_slug"], [])

    return base_records


def extract_features(output) -> torch.Tensor:
    """Normalize whichever object type get_*_features() returns into a plain tensor."""
    if torch.is_tensor(output):
        return output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


def load_clip_resources(model_id: str = MODEL_ID) -> Tuple[CLIPModel, CLIPProcessor]:
    """Load CLIP model and processor once, preferring local cache for fast startup."""
    try:
        model = CLIPModel.from_pretrained(model_id, local_files_only=True)
        processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    except OSError:
        model = CLIPModel.from_pretrained(model_id)
        processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def embed_images(model: CLIPModel, processor: CLIPProcessor, images: List[Image.Image]) -> np.ndarray:
    """Compute L2-normalized float32 CLIP embeddings for PIL images."""
    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        out = model.get_image_features(**inputs)
        features = extract_features(out).float()
        features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features.cpu().detach().numpy().astype(np.float32)


def embed_text(model: CLIPModel, processor: CLIPProcessor, text: str) -> np.ndarray:
    """Compute an L2-normalized float32 CLIP embedding for a text query."""
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    with torch.no_grad():
        out = model.get_text_features(**inputs)
        features = extract_features(out).float()
        features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features.cpu().detach().numpy().astype(np.float32)


def fuse_embeddings(
    text_vec: Optional[np.ndarray],
    img_vec: Optional[np.ndarray],
    text_weight: float = 0.5,
) -> np.ndarray:
    """Fuse normalized text and image vectors and re-normalize to unit length."""
    if text_vec is not None and img_vec is not None:
        final_vec = (text_weight * text_vec) + ((1.0 - text_weight) * img_vec)
    elif text_vec is not None:
        final_vec = text_vec
    elif img_vec is not None:
        final_vec = img_vec
    else:
        raise ValueError("At least one of text_vec or img_vec must be provided.")

    norm = np.linalg.norm(final_vec, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (final_vec / norm).astype(np.float32)


def sync_new_images(
    index: faiss.Index,
    image_names: List[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    database_folder: str = DATABASE_FOLDER,
    index_file: str = INDEX_FILE,
    mapping_file: str = MAPPING_FILE,
) -> int:
    """Incrementally embed and index any new images found recursively on disk."""
    if not os.path.exists(database_folder):
        os.makedirs(database_folder, exist_ok=True)
        return 0

    on_disk = list_database_images(database_folder)
    existing = set(image_names)
    new_files = [f for f in on_disk if f not in existing]
    if not new_files:
        return 0

    new_images = []
    indexed_files = []
    for fname in new_files:
        path = os.path.join(database_folder, fname)
        with Image.open(path) as img:
            new_images.append(img.convert("RGB"))
            indexed_files.append(fname)

    if not new_images:
        return 0

    new_vectors = embed_images(model, processor, new_images)
    index.add(new_vectors)
    image_names.extend(indexed_files)

    faiss.write_index(index, index_file)
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(image_names, f, indent=2)

    return len(indexed_files)


def load_or_build_index(
    model: CLIPModel,
    processor: CLIPProcessor,
    database_folder: str = DATABASE_FOLDER,
    index_file: str = INDEX_FILE,
    mapping_file: str = MAPPING_FILE,
) -> Tuple[faiss.Index, List[str]]:
    """Load the persisted FAISS index and filename mapping, syncing any new files."""
    if os.path.exists(index_file) and os.path.exists(mapping_file):
        index = faiss.read_index(index_file)
        with open(mapping_file, "r", encoding="utf-8") as f:
            image_names = json.load(f)
    else:
        index = faiss.IndexFlatIP(DIMENSION)
        image_names = []

    sync_new_images(
        index=index,
        image_names=image_names,
        model=model,
        processor=processor,
        database_folder=database_folder,
        index_file=index_file,
        mapping_file=mapping_file,
    )
    return index, image_names


def search_faiss(
    index: faiss.Index,
    image_names: List[str],
    query_vector: np.ndarray,
    top_k: int = 9,
    min_score: float = DEFAULT_SCORE_THRESHOLD,
    category_slug: Optional[str] = None,
    catalog_data: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], List[float], List[dict]]:
    """
    Search FAISS and return:
    - raw_indices: list of top FAISS indices (for backward compatibility)
    - raw_scores: list of top similarity scores (for backward compatibility)
    - results: enriched matches filtered by min_score (and optional category_slug)
    """
    if index.ntotal == 0 or not image_names:
        return [], [], []

    enriched_by_index = {
        item["index"]: item
        for item in build_enriched_items(image_names, catalog_data=catalog_data)
    }

    search_k = index.ntotal if category_slug else min(top_k, index.ntotal)
    distances, indices = index.search(query_vector, search_k)

    raw_indices = [int(i) for i in indices[0] if i != -1][:top_k]
    raw_scores = [float(s) for i, s in zip(indices[0], distances[0]) if i != -1][:top_k]

    results = []
    for idx, score in zip(indices[0], distances[0]):
        idx_int = int(idx)
        score_flt = float(score)
        if idx_int == -1 or score_flt <= min_score:
            continue
        item = enriched_by_index.get(idx_int)
        if not item:
            continue
        if category_slug and item["category_slug"] != category_slug:
            continue

        result_entry = dict(item)
        result_entry["rank"] = len(results) + 1
        result_entry["score"] = round(score_flt, 4)
        results.append(result_entry)

        if len(results) >= top_k:
            break

    return raw_indices, raw_scores, results
