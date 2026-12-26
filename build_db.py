"""Build face_database.json on your PC or Google Colab.
Set WC_CONSUMER_KEY and WC_CONSUMER_SECRET first, then: python build_db.py
"""
import os
import facecore

facecore.build(
    "face_database.json",
    os.getenv("WP_BASE_URL", "https://modelsaler.com"),
    os.environ["WC_CONSUMER_KEY"],
    os.environ["WC_CONSUMER_SECRET"],
)
models = facecore.load_models("face_database.json")
print(f"Done: {len(models)} models with faces.")
