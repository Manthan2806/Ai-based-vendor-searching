import io
import os
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from occasia_engine import (
    DATABASE_FOLDER,
    DEFAULT_SCORE_THRESHOLD,
    MODEL_ID,
    SUPPORTED_EXTENSIONS,
    build_enriched_items,
    embed_images,
    embed_text,
    fuse_embeddings,
    load_catalog_data,
    load_clip_resources,
    load_or_build_index,
    search_faiss,
    sync_new_images,
)

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB upload guard
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initializing Occasia backend resources...")
    clip_model, clip_processor = load_clip_resources(MODEL_ID)
    faiss_index, image_names = load_or_build_index(clip_model, clip_processor)
    catalog_data = load_catalog_data()

    app.state.clip_model = clip_model
    app.state.clip_processor = clip_processor
    app.state.faiss_index = faiss_index
    app.state.image_names = image_names
    app.state.catalog_data = catalog_data
    print(f"Occasia ready ({faiss_index.ntotal} indexed portfolio images).")

    yield

    print("Shutting down and cleaning up memory...")
    del app.state.clip_model
    del app.state.clip_processor
    del app.state.faiss_index
    del app.state.image_names
    del app.state.catalog_data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Occasia AI Vendor Discovery API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(DATABASE_FOLDER):
    app.mount("/images", StaticFiles(directory=DATABASE_FOLDER), name="images")

if os.path.isdir("frontend"):
    app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


@app.get("/", include_in_schema=False)
async def serve_homepage():
    index_path = os.path.join("frontend", "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"status": "ok", "message": "Occasia API is running."}


@app.get("/registration", include_in_schema=False)
@app.get("/registration.html", include_in_schema=False)
@app.get("/register", include_in_schema=False)
async def serve_registration():
    reg_path = os.path.join("frontend", "registration.html")
    if os.path.isfile(reg_path):
        return FileResponse(reg_path)
    return JSONResponse(status_code=404, content={"status": "error", "message": "Page not found."})


@app.get("/api/health")
async def health_check(request: Request):
    index = getattr(request.app.state, "faiss_index", None)
    image_names = getattr(request.app.state, "image_names", [])
    catalog_data = getattr(request.app.state, "catalog_data", {})
    return {
        "status": "ok",
        "model": MODEL_ID,
        "indexed_images": int(index.ntotal) if index is not None else len(image_names),
        "categories_count": len(catalog_data.get("categories", [])),
    }


@app.get("/api/catalog")
async def get_catalog(
    request: Request,
    category: Optional[str] = Query(None, description="Optional category slug filter"),
):
    model = request.app.state.clip_model
    processor = request.app.state.clip_processor
    index = request.app.state.faiss_index
    image_names = request.app.state.image_names
    catalog_data = load_catalog_data()
    request.app.state.catalog_data = catalog_data

    sync_new_images(index, image_names, model, processor)

    all_items = build_enriched_items(image_names, catalog_data=catalog_data)
    counts_by_slug = {}
    for item in all_items:
        slug = item["category_slug"]
        counts_by_slug[slug] = counts_by_slug.get(slug, 0) + 1

    categories = []
    for cat in catalog_data.get("categories", []):
        cat_entry = dict(cat)
        cat_entry["item_count"] = counts_by_slug.get(cat["slug"], 0)
        categories.append(cat_entry)

    clean_category = (category or "").strip().lower()
    if clean_category and clean_category != "all":
        filtered_items = [item for item in all_items if item["category_slug"] == clean_category]
    else:
        filtered_items = all_items

    return {
        "status": "success",
        "total_indexed": len(all_items),
        "filtered_count": len(filtered_items),
        "active_category": clean_category or "all",
        "categories": categories,
        "items": filtered_items,
    }


@app.post("/api/search")
async def search_vendors(
    request: Request,
    query: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    category: Optional[str] = Form(None),
):
    model = request.app.state.clip_model
    processor = request.app.state.clip_processor
    index = request.app.state.faiss_index
    image_names = request.app.state.image_names
    catalog_data = getattr(request.app.state, "catalog_data", None) or load_catalog_data()

    clean_query = query.strip() if query else ""
    clean_category = (category or "").strip().lower()
    if clean_category == "all":
        clean_category = ""
    has_image = image is not None and bool(image.filename)

    if not clean_query and not has_image:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "code": "empty_query",
                "message": "Please enter a style description, upload an inspiration photo, or both.",
            },
        )

    sync_new_images(index, image_names, model, processor)

    text_vec = None
    img_vec = None

    if clean_query:
        text_vec = embed_text(model, processor, clean_query)

    if has_image and image is not None:
        filename = image.filename or ""
        ext = os.path.splitext(filename)[1].lower()
        content_type = (image.content_type or "").lower()

        if content_type and content_type not in ALLOWED_MIME_TYPES and ext not in SUPPORTED_EXTENSIONS:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "code": "invalid_file_type",
                    "message": "Unsupported file type. Please upload a PNG, JPG, JPEG, or WebP image.",
                },
            )

        try:
            image_bytes = await image.read()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "code": "upload_error",
                    "message": "Could not read the uploaded image. Please try uploading again.",
                },
            )

        if not image_bytes:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "code": "empty_file",
                    "message": "The uploaded image file appears to be empty.",
                },
            )

        if len(image_bytes) > MAX_IMAGE_BYTES:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "code": "file_too_large",
                    "message": "Image exceeds the 15 MB size limit. Please choose a smaller photo.",
                },
            )

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                pil_image = opened.convert("RGB")
        except (UnidentifiedImageError, OSError):
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "code": "invalid_image",
                    "message": "That file could not be opened as an image. Please upload a valid PNG, JPG, or WebP photo.",
                },
            )

        img_vec = embed_images(model, processor, [pil_image])

    # Preserve original 50/50 vector fusion in /api/search
    search_vector = fuse_embeddings(text_vec, img_vec, text_weight=0.5)

    if text_vec is not None and img_vec is not None:
        query_mode = "hybrid"
    elif text_vec is not None:
        query_mode = "text"
    else:
        query_mode = "image"

    raw_indices, raw_scores, results = search_faiss(
        index=index,
        image_names=image_names,
        query_vector=search_vector,
        top_k=9,
        min_score=DEFAULT_SCORE_THRESHOLD,
        category_slug=clean_category or None,
        catalog_data=catalog_data,
    )

    return {
        "status": "success",
        "query_mode": query_mode,
        "active_category": clean_category or "all",
        "matches": raw_indices,
        "distances": raw_scores,
        "threshold": DEFAULT_SCORE_THRESHOLD,
        "results": results,
        "total_indexed": len(image_names),
    }
