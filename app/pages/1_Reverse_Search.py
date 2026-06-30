"""Task 3 — Reverse (text→image) Search."""
from __future__ import annotations

import streamlit as st

from app import core, ui

st.set_page_config(page_title="Reverse Search · Product Intelligence",
                   page_icon="🔎", layout="wide")
ui.inject_css()

ui.hero(
    "Reverse Search",
    "Describe a product in plain language. The query is embedded with the CLIP "
    "text encoder and matched against the image index — no tags or keywords "
    "required.",
    eyebrow="Task 3 · text → image",
)

EXAMPLES = [
    "blue casual shirt", "red floral summer dress",
    "black leather formal shoes", "women's running shoes",
    "yellow polka dot dress", "brown analog watch",
]

meta = core.get_metadata()

# --- controls -------------------------------------------------------------- #
if "rs_query" not in st.session_state:
    st.session_state.rs_query = "blue casual shirt"

st.markdown("**Try an example:**")
ex_cols = st.columns(len(EXAMPLES))
for col, ex in zip(ex_cols, EXAMPLES):
    if col.button(ex, key=f"ex_{ex}", width='stretch'):
        st.session_state.rs_query = ex

query = st.text_input("Search query", key="rs_query",
                      placeholder="e.g. 'red floral summer dress'")

c1, c2, c3 = st.columns([1, 1, 2])
k = c1.slider("Results", 4, 24, 12, step=4)
gender_filter = c2.selectbox(
    "Gender filter", ["Any"] + sorted(meta["gender"].unique().tolist()))
run = c3.button("🔎 Search", type="primary", width='stretch')

st.divider()

# --- run search ------------------------------------------------------------ #
if query.strip():
    filter_fn = None
    if gender_filter != "Any":
        filter_fn = lambda r: r["gender"] == gender_filter  # noqa: E731

    with st.spinner("Embedding query and searching the index…"):
        engine = core.get_reverse_search()
        results = engine.search(query.strip(), k=k, filter_fn=filter_fn)

    if results.empty:
        st.warning("No results — try relaxing the gender filter or rephrasing.")
    else:
        st.markdown(f"#### Top {len(results)} matches for *“{query.strip()}”*")
        rows = results.to_dict("records")
        badges = [f"{r['score']:.2f}" for r in rows]
        captions = [f"{r['gender']} · {r['usage']}" for r in rows]
        ui.product_grid(rows, ncols=4, badges=badges, captions=captions)
        st.caption("Badge = cosine similarity between the text query and the "
                   "product image (1.00 = identical direction in CLIP space).")
else:
    st.info("Type a query or pick an example above to search.")
