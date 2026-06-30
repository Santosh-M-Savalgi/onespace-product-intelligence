"""Central configuration: paths, model, sample size, seeds.

All paths are anchored to the project root (the parent of this package) so the
code runs the same regardless of the current working directory.
"""
from pathlib import Path

# --- paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

# Local dataset (only ~19.7k of the 44k images are present locally; we filter
# styles.csv down to rows whose image actually exists — see data.load_styles).
IMAGES_DIR = BASE_DIR / "kaggle" / "input" / "images" / "images"
STYLES_CSV = BASE_DIR / "data" / "raw" / "styles.csv"

# Cache (regenerable). Embeddings + metadata stay row-aligned by construction.
DATA_DIR = BASE_DIR / "data"
META_PATH = DATA_DIR / "metadata.parquet"          # the sampled rows (source of truth)
IMG_EMB_PATH = DATA_DIR / "embeddings.npy"          # image embeddings, row-aligned to META
TEXT_EMB_PATH = DATA_DIR / "text_embeddings.npy"    # productDisplayName embeddings, row-aligned
INDEX_PATH = DATA_DIR / "faiss.index"               # FAISS index over image embeddings

REPORT_ASSETS = BASE_DIR / "report_assets"

# --- model / compute -------------------------------------------------------
MODEL_NAME = "openai/clip-vit-base-patch32"   # 512-d joint image/text space
EMBED_DIM = 512
BATCH_SIZE = 32        # conservative for a 4GB laptop GPU; bump up on bigger cards
SAMPLE_SIZE = 4000     # §12 default; raise once the pipeline is verified end-to-end
SEED = 42

# Categorical columns whose missing values are filled with "Unknown" rather than
# dropped, because Task 1's metadata filters key off them (§2).
FILL_UNKNOWN_COLS = [
    "gender", "masterCategory", "subCategory", "articleType",
    "baseColour", "season", "usage",
]
