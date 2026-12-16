import os
from typing import List, Optional, Tuple

import gradio as gr
from PIL import Image

from occasia_engine import (
    DATABASE_FOLDER,
    DEFAULT_SCORE_THRESHOLD,
    MODEL_ID,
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

# ── 1. Load CLIP model & FAISS index once at startup ──────────────────────────
print("Loading Occasia CLIP model and FAISS index...")
model, processor = load_clip_resources(MODEL_ID)
index, image_names = load_or_build_index(model=model, processor=processor)
catalog_data = load_catalog_data()
print(f"-> Ready ({index.ntotal} indexed portfolio images).")


def format_gallery_items(items: List[dict]) -> List[Tuple[str, str]]:
    """Convert portfolio dicts into (image_path, caption) pairs for gr.Gallery."""
    gallery_items: List[Tuple[str, str]] = []
    for item in items:
        img_path = os.path.join(DATABASE_FOLDER, item["filename"])
        cat = item.get("category", "Event Portfolio")
        tag = "Sample" if item.get("is_sample", True) else "Onboarded"
        title = item.get("portfolio_title") or item["display_title"]
        if "score" in item:
            caption = f"#{item.get('rank', '')} {title} · {cat} [{tag}] · CLIP Score: {item['score']:.3f}"
        else:
            caption = f"{title} · {cat} [{tag}]"
        gallery_items.append((img_path, caption))
    return gallery_items


def initial_gallery() -> List[Tuple[str, str]]:
    """Return all indexed portfolio visuals for initial display."""
    items = build_enriched_items(image_names, catalog_data=catalog_data)
    return format_gallery_items(items)


def run_search(
    text_query: str, uploaded_image: Optional[Image.Image]
) -> Tuple[str, List[Tuple[str, str]]]:
    """Execute text, image, or hybrid multimodal CLIP + FAISS search."""
    clean_query = (text_query or "").strip()

    if not clean_query and uploaded_image is None:
        return (
            "Please enter a style description, upload a reference image, or use both.",
            initial_gallery(),
        )

    sync_new_images(index=index, image_names=image_names, model=model, processor=processor)

    text_vec = embed_text(model, processor, clean_query) if clean_query else None
    img_vec = (
        embed_images(model, processor, [uploaded_image.convert("RGB")])
        if uploaded_image is not None
        else None
    )

    # Preserve app.py's 60% text / 40% image weighting when both are supplied
    final_vec = fuse_embeddings(text_vec, img_vec, text_weight=0.6)
    _, _, results = search_faiss(
        index=index,
        image_names=image_names,
        query_vector=final_vec,
        top_k=9,
        min_score=DEFAULT_SCORE_THRESHOLD,
        catalog_data=catalog_data,
    )

    if text_vec is not None and img_vec is not None:
        mode_label = "Hybrid Text + Image Search"
    elif text_vec is not None:
        mode_label = "Text Search"
    else:
        mode_label = "Image Search"

    if not results:
        return (
            f"**{mode_label}:** No indexed portfolio visuals exceeded the {DEFAULT_SCORE_THRESHOLD:.2f} CLIP similarity threshold.",
            [],
        )

    status_msg = (
        f"**{mode_label}:** Showing {len(results)} matching portfolio visual(s) "
        f"out of {index.ntotal} indexed items."
    )
    return status_msg, format_gallery_items(results)


def reset_view() -> Tuple[str, None, str, List[Tuple[str, str]]]:
    """Clear inputs and restore the full indexed portfolio grid."""
    return (
        "",
        None,
        f"Showing all {index.ntotal} indexed portfolio visuals.",
        initial_gallery(),
    )


OCCASIA_CSS = """
body, .gradio-container {
    background-color: #FAF7F2 !important;
    color: #29252A !important;
    font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.occasia-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #F3E5E2 100%);
    border: 1px solid rgba(53, 33, 63, 0.12);
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 18px;
}
.occasia-hero h1 {
    font-family: "Cormorant Garamond", Georgia, serif !important;
    color: #35213F !important;
    font-size: 2.4rem !important;
    margin: 6px 0 8px 0 !important;
}
.occasia-eyebrow {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #C6A36A;
}
.occasia-panel {
    background: #FFFFFF;
    border: 1px solid rgba(53, 33, 63, 0.12);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 12px 32px rgba(53, 33, 63, 0.06);
}
button.primary {
    background: #35213F !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
}
"""

OCCASIA_THEME = gr.themes.Soft(
    primary_hue=gr.themes.Color(
        c50="#f6f2f7",
        c100="#ebe3ee",
        c200="#d5c4dc",
        c300="#b89bc4",
        c400="#8d669e",
        c500="#5d3b6d",
        c600="#35213F",
        c700="#2b1a33",
        c800="#211328",
        c900="#170d1c",
        c950="#0f0813",
    ),
    neutral_hue="stone",
).set(
    body_background_fill="#FAF7F2",
    block_background_fill="#FFFFFF",
    block_border_color="rgba(53, 33, 63, 0.12)",
)


# ── 2. Build the Redesigned Gradio UI ─────────────────────────────────────────
with gr.Blocks(title="Occasia — AI Event Vendor Discovery") as demo:
    gr.HTML(
        """
        <div class="occasia-hero">
            <div class="occasia-eyebrow">Occasia · AI-Powered Style Discovery</div>
            <h1>Find the Perfect Vendors for Your Perfect Moments.</h1>
            <p style="color:#777078; margin:0;">
                Discover event professionals through the styles you love. Search with a photo, a description, or both.
            </p>
        </div>
        """
    )

    with gr.Group(elem_classes=["occasia-panel"]):
        with gr.Row():
            text_input = gr.Textbox(
                label="Describe your ideal style, palette, or mood",
                placeholder="Elegant outdoor wedding with pastel pink flowers, warm lighting and minimal decoration.",
                lines=4,
                scale=3,
            )
            image_input = gr.Image(
                label="Upload a reference photo (optional)",
                type="pil",
                sources=["upload", "clipboard"],
                height=210,
                scale=2,
            )

        with gr.Row():
            search_btn = gr.Button("Search Styles", variant="primary", scale=2)
            clear_btn = gr.Button("Show All Indexed", variant="secondary", scale=1)

        gr.Examples(
            examples=[
                ["Elegant outdoor wedding with pastel pink flowers, warm lighting and minimal decoration.", None],
                ["Warm chandelier and fairy light wedding ceiling drapery", None],
                ["Safari animal theme birthday backdrop with sage green balloons", None],
                ["Modern corporate dinner gala with blue stage lighting", None],
            ],
            inputs=[text_input, image_input],
            label="Quick Inspiration Prompts",
        )

    status_markdown = gr.Markdown(
        value=f"Showing all {index.ntotal} indexed portfolio visuals."
    )

    results_gallery = gr.Gallery(
        value=initial_gallery(),
        label="Matching Vendor Portfolios",
        columns=3,
        rows=2,
        height="auto",
        object_fit="cover",
        allow_preview=True,
    )

    search_btn.click(
        fn=run_search,
        inputs=[text_input, image_input],
        outputs=[status_markdown, results_gallery],
    )
    text_input.submit(
        fn=run_search,
        inputs=[text_input, image_input],
        outputs=[status_markdown, results_gallery],
    )
    clear_btn.click(
        fn=reset_view,
        inputs=[],
        outputs=[text_input, image_input, status_markdown, results_gallery],
    )

if __name__ == "__main__":
    demo.launch(theme=OCCASIA_THEME, css=OCCASIA_CSS, allowed_paths=[DATABASE_FOLDER])
