import os
from occasia_engine import (
    DATABASE_FOLDER,
    INDEX_FILE,
    MAPPING_FILE,
    MODEL_ID,
    list_database_images,
    load_clip_resources,
    load_or_build_index,
)


def main():
    if not os.path.exists(DATABASE_FOLDER):
        print(f"ERROR: '{DATABASE_FOLDER}' folder not found!")
        return

    on_disk = list_database_images(DATABASE_FOLDER)
    print(f"-> Found {len(on_disk)} total supported image(s) in '{DATABASE_FOLDER}'.")

    print(f"-> Loading CLIP model ({MODEL_ID})...")
    model, processor = load_clip_resources(MODEL_ID)

    index, image_names = load_or_build_index(
        model=model,
        processor=processor,
        database_folder=DATABASE_FOLDER,
        index_file=INDEX_FILE,
        mapping_file=MAPPING_FILE,
    )
    print(f"\nSUCCESS: '{INDEX_FILE}' and '{MAPPING_FILE}' are synced with {index.ntotal} total indexed images.")


if __name__ == "__main__":
    main()
