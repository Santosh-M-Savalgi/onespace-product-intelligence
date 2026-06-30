"""Task 1 — Smart Recommendation Engine (complementary products)."""
from __future__ import annotations

import streamlit as st

from app import core, ui
from product_intel.recommend import COMPATIBILITY_GRAPH

st.set_page_config(page_title="Recommendations · Product Intelligence",
                   page_icon="🧩", layout="wide")
ui.inject_css()

ui.hero(
    "Smart Recommendations",
    "Pick a product and get items that complete the look. A curated "
    "compatibility graph proposes categories, metadata filters keep them in "
    "context, and CLIP re-ranks for the most visually coordinated pieces.",
    eyebrow="Task 1 · rules + metadata + CLIP",
)

meta = core.get_metadata()
# Only products whose subCategory has compatibility rules can be recommended for.
eligible = meta[meta["subCategory"].isin(COMPATIBILITY_GRAPH.keys())]

# --- product picker -------------------------------------------------------- #
left, right = st.columns([2, 1])
sub_options = sorted(eligible["subCategory"].unique().tolist())
sub = left.selectbox("Product category", sub_options,
                     index=sub_options.index("Shoes") if "Shoes" in sub_options else 0)

pool = eligible[eligible["subCategory"] == sub].reset_index(drop=True)

if right.button("🎲 Surprise me", width='stretch'):
    st.session_state.rec_pid = int(pool.sample(1).iloc[0]["id"])

labels = {int(r.id): f"{r.productDisplayName[:55]}  ·  #{int(r.id)}"
          for r in pool.itertuples()}
ids = list(labels.keys())
default_pid = st.session_state.get("rec_pid")
default_idx = ids.index(default_pid) if default_pid in ids else 0
pid = left.selectbox("Product", ids, index=default_idx,
                     format_func=lambda i: labels[i])
st.session_state.rec_pid = pid

k = right.slider("Items per category", 1, 4, 2)

st.divider()

# --- run + render ---------------------------------------------------------- #
query = core.product_by_id(pid)
if query is None:
    st.error("Product not found.")
    st.stop()

qcol, info = st.columns([1, 2])
with qcol:
    st.markdown(ui.product_card_html(query.to_dict()), unsafe_allow_html=True)
with info:
    st.markdown(f"### {query['productDisplayName']}")
    st.markdown(
        f'<span class="pi-chip">{query["articleType"]}</span>'
        f'<span class="pi-chip">{query["baseColour"]}</span>'
        f'<span class="pi-chip">{query["gender"]}</span>'
        f'<span class="pi-chip">{query["usage"]}</span>'
        f'<span class="pi-chip">{query["season"]}</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"Product #{int(query['id'])} · subCategory “{query['subCategory']}” → "
               f"complementary slots: {', '.join(COMPATIBILITY_GRAPH.get(query['subCategory'], []))}")

with st.spinner("Generating complementary recommendations…"):
    result = core.get_recommender().recommend(int(pid), k_per_category=k)

recs = result["recommendations"]
if not recs:
    st.warning("No complementary items found for this product in the sample.")
    st.stop()

st.markdown(f"## Complete the look — {len(recs)} categories")
for rec in recs:
    st.markdown(
        f'<span class="pi-cat">{rec["category"]}</span> '
        f'<span class="pi-chip">{rec["slot"]}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="pi-reason">{rec["reason"]}</div>',
                unsafe_allow_html=True)
    items = rec["items"]
    badges = [f"{it['score']:.2f}" for it in items]
    captions = [f"{it['gender']} · {it['usage']}" for it in items]
    ui.product_grid(items, ncols=4, badges=badges, captions=captions)
    st.write("")
