"""Dataset Browser — filter and page through the indexed catalog."""
from __future__ import annotations

import streamlit as st

from app import core, ui

st.set_page_config(page_title="Dataset Browser · Product Intelligence",
                   page_icon="📊", layout="wide")
ui.inject_css()

ui.hero(
    "Dataset Browser",
    "The stratified sample that backs the index — explore it by category, "
    "colour, gender and usage.",
    eyebrow="Catalog · explore",
)

meta = core.get_metadata()

# --- filters --------------------------------------------------------------- #
def opts(col):
    return ["All"] + sorted(meta[col].unique().tolist())

f1, f2, f3, f4 = st.columns(4)
master = f1.selectbox("Master category", opts("masterCategory"))
gender = f2.selectbox("Gender", opts("gender"))
usage = f3.selectbox("Usage", opts("usage"))
colour = f4.selectbox("Colour", opts("baseColour"))

text = st.text_input("Filter by name contains", placeholder="e.g. 'nike', 'shirt'")

view = meta
if master != "All":
    view = view[view["masterCategory"] == master]
if gender != "All":
    view = view[view["gender"] == gender]
if usage != "All":
    view = view[view["usage"] == usage]
if colour != "All":
    view = view[view["baseColour"] == colour]
if text.strip():
    view = view[view["productDisplayName"].str.contains(text.strip(), case=False, na=False)]

st.caption(f"**{len(view):,}** of {len(meta):,} products match.")
st.divider()

if view.empty:
    st.info("No products match these filters.")
    st.stop()

# --- pagination ------------------------------------------------------------ #
PER_PAGE = 24
n_pages = (len(view) - 1) // PER_PAGE + 1
pcol, _ = st.columns([1, 3])
page = pcol.number_input("Page", 1, n_pages, 1, step=1) if n_pages > 1 else 1
start = (page - 1) * PER_PAGE
chunk = view.iloc[start:start + PER_PAGE]

rows = chunk.to_dict("records")
captions = [f"#{r['id']} · {r['gender']}" for r in rows]
ui.product_grid(rows, ncols=6, captions=captions)

if n_pages > 1:
    st.caption(f"Page {page} of {n_pages} · showing {len(chunk)} products.")
