"""Cached resource loaders + engine wiring shared by every page.

Everything heavy (the FAISS index, the cached embeddings, the CLIP model, the
near-duplicate catalog) is built once and memoised with Streamlit's cache so
page switches are instant. The CLIP model is loaded *lazily* — only the Reverse
Search page needs it, so the other pages never pay for it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make the sibling ``product_intel`` package importable no matter where Streamlit
# is launched from.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from product_intel import config, data  # noqa: E402
from product_intel.dedup import CatalogBuilder, fuse_embeddings  # noqa: E402
from product_intel.index import VectorIndex  # noqa: E402
from product_intel.recommend import RecommendationEngine  # noqa: E402

# Default threshold for Task 2, mirrored from scripts/step5_dedup.py.
DEFAULT_THRESHOLD = 0.975


# --------------------------------------------------------------------------- #
# Cached resources (built once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading vector index…")
def get_index() -> VectorIndex:
    """The shared FAISS index (image embeddings + metadata) used by all tasks."""
    return VectorIndex().load(config.INDEX_PATH)


@st.cache_resource(show_spinner="Wiring recommendation engine…")
def get_recommender() -> RecommendationEngine:
    return RecommendationEngine(get_index())


@st.cache_resource(show_spinner="Preparing catalog builder…")
def get_catalog_builder() -> CatalogBuilder:
    """Catalog builder over the fused (0.7·image + 0.3·title) embeddings.

    Loaded from the row-aligned caches directly so it is independent of the
    FAISS index ordering.
    """
    meta = data.load_metadata()
    img = np.load(config.IMG_EMB_PATH)
    txt = np.load(config.TEXT_EMB_PATH)
    fused = fuse_embeddings(img, txt, image_weight=0.7)
    return CatalogBuilder(fused, meta, by="articleType")


@st.cache_resource(show_spinner="Loading CLIP text encoder (first run only)…")
def get_reverse_search():
    """Lazily build the text→image search engine (loads the CLIP model)."""
    from product_intel.embedder import CLIPEmbedder
    from product_intel.search import ReverseSearch

    return ReverseSearch(get_index(), embedder=CLIPEmbedder())


# --------------------------------------------------------------------------- #
# Cached data derivations
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_metadata() -> pd.DataFrame:
    """The sampled catalog metadata (one row per indexed product)."""
    return get_index().metadata.copy()


@st.cache_data(show_spinner=False)
def dataset_summary() -> dict:
    meta = get_metadata()
    return {
        "n_products": len(meta),
        "n_article_types": meta["articleType"].nunique(),
        "n_sub_categories": meta["subCategory"].nunique(),
        "n_master_categories": meta["masterCategory"].nunique(),
        "n_colours": meta["baseColour"].nunique(),
        "genders": sorted(meta["gender"].unique().tolist()),
    }


@st.cache_data(show_spinner="Clustering near-duplicates…")
def build_catalog(threshold: float):
    """Return (catalog_df, clusters, stats) for a given similarity threshold."""
    return get_catalog_builder().build_catalog(threshold)


@st.cache_data(show_spinner=False)
def similarity_scores() -> np.ndarray:
    return get_catalog_builder().similarity_scores()


@st.cache_data(show_spinner="Computing threshold sweep…")
def threshold_sweep(thresholds: tuple) -> pd.DataFrame:
    return get_catalog_builder().threshold_sweep(list(thresholds))


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def product_by_id(pid: int) -> pd.Series | None:
    meta = get_metadata()
    hit = meta[meta["id"] == int(pid)]
    return None if hit.empty else hit.iloc[0]


def image_for(row) -> str:
    """Absolute image path for a metadata row/dict."""
    return row["image_path"]
