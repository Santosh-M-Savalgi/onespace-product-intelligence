"""Product Intelligence — Streamlit entry point.

Run from the project root:  streamlit run app/Home.py
"""
from __future__ import annotations

import streamlit as st

from app import core, ui

st.set_page_config(
    page_title="Product Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

ui.hero(
    "Product Intelligence",
    "One CLIP embedding space, three query patterns — search products by text, "
    "find complementary items, and collapse near-duplicate listings into a clean "
    "catalog. All powered by a single shared FAISS index.",
    eyebrow="Fashion catalog · CLIP + FAISS",
)

summary = core.dataset_summary()
ui.metric_row([
    ("Products indexed", f"{summary['n_products']:,}"),
    ("Article types", str(summary["n_article_types"])),
    ("Sub-categories", str(summary["n_sub_categories"])),
    ("Colours", str(summary["n_colours"])),
])

st.write("")

# --- navigation cards ------------------------------------------------------ #
NAV = [
    ("🔎", "Reverse Search", "Type a description like *“red floral summer dress”* "
     "and retrieve matching product photos via CLIP text→image search.",
     "pages/1_Reverse_Search.py"),
    ("🧩", "Recommendations", "Pick a product and get complementary items "
     "(shoes → socks, watch, bag) from a rules + metadata + CLIP re-rank engine.",
     "pages/2_Recommendations.py"),
    ("🗂️", "Unique Catalog", "Collapse near-duplicate listings into one row each "
     "with a tunable similarity threshold and a purity self-check.",
     "pages/3_Unique_Catalog.py"),
    ("📊", "Dataset Browser", "Filter and page through the indexed catalog by "
     "category, colour, gender and usage.",
     "pages/4_Dataset_Browser.py"),
]

cols = st.columns(2, gap="medium")
for i, (icon, title, desc, page) in enumerate(NAV):
    with cols[i % 2]:
        st.markdown(
            f'<div class="pi-nav"><div class="ic">{icon}</div>'
            f'<div class="t">{title}</div><div class="d">{desc}</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link(page, label=f"Open {title} →")
        st.write("")

# --- architecture note ----------------------------------------------------- #
with st.expander("How it works — one embedding space, three tasks"):
    st.markdown(
        """
**CLIP (`openai/clip-vit-base-patch32`)** maps both product *images* and free
*text* into the same 512-dimensional vector space. Every image is L2-normalised
and stored in a FAISS `IndexFlatIP`, so an inner-product lookup **is** exact
cosine similarity.

That single index answers all three tasks:

| Task | Query pattern |
|------|---------------|
| **Reverse Search** | a *text* vector searched against the *image* vectors |
| **Recommendations** | an *image* vector + a category/metadata filter, then CLIP re-rank |
| **Unique Catalog** | the raw vectors pulled back out, fused with title embeddings, clustered by similarity |

Build the embedding + index layer once, reuse it everywhere.
        """
    )

st.caption("Tip: pages are also available from the sidebar. The CLIP model loads "
           "lazily the first time you open Reverse Search.")
