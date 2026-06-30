"""Task 2 — Unique Product Catalog (near-duplicate collapsing)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import streamlit as st

from app import core, ui
from product_intel import viz

st.set_page_config(page_title="Unique Catalog · Product Intelligence",
                   page_icon="🗂️", layout="wide")
ui.inject_css()

ui.hero(
    "Unique Catalog Builder",
    "Catalogs accumulate duplicate listings of the same item. This collapses "
    "near-duplicates (within each article type) into one canonical row each, "
    "using a similarity threshold you can tune live.",
    eyebrow="Task 2 · dedup + canonicalize",
)

# --- threshold control ----------------------------------------------------- #
c1, c2 = st.columns([3, 1])
threshold = c1.slider(
    "Similarity threshold", min_value=0.90, max_value=0.99,
    value=core.DEFAULT_THRESHOLD, step=0.005,
    help="Higher = stricter (fewer, tighter duplicate groups). 0.975 is the "
         "default chosen from the similarity histogram.")
c2.metric("Threshold", f"{threshold:.3f}")

catalog, clusters, stats = core.build_catalog(threshold)

# --- headline stats -------------------------------------------------------- #
ui.metric_row([
    ("Raw listings", f"{stats['n_raw']:,}"),
    ("Unique products", f"{stats['n_unique']:,}"),
    ("Reduction", f"{stats['reduction_pct']:.1f}%"),
    ("Purity", f"{stats['purity']*100:.1f}%"),
])
st.caption(
    f"{stats['n_dup_groups']} duplicate groups (size > 1) · largest group has "
    f"{stats['largest_group']} members · purity = mean share of each group "
    "matching its (articleType, baseColour) mode — should sit near 100%.")

st.divider()

tab_dupes, tab_charts, tab_table = st.tabs(
    ["🔁 Duplicate groups", "📈 Threshold & distribution", "📄 Catalog table"])

# --- duplicate groups ------------------------------------------------------ #
with tab_dupes:
    dup = catalog[catalog["duplicate_count"] > 1].head(8)
    if dup.empty:
        st.info("No multi-item duplicate groups at this threshold — lower it to "
                "merge more aggressively.")
    for _, row in dup.iterrows():
        st.markdown(
            f'**Group #{int(row["cluster_id"])}** · '
            f'<span class="pi-chip">×{int(row["duplicate_count"])} listings</span>'
            f'<span class="pi-chip">{row["articleType"]}</span>'
            f'<span class="pi-chip">{row["baseColour"]}</span>',
            unsafe_allow_html=True)
        st.markdown(f'<div class="pi-reason">Canonical name: '
                    f'<b>{row["canonical_name"]}</b> '
                    f'(representative #{int(row["representative_id"])}, '
                    f'closest to the group centroid)</div>',
                    unsafe_allow_html=True)
        members = core.get_metadata()
        members = members[members["id"].isin(row["member_ids"])]
        rows = members.to_dict("records")
        badges = ["★ canonical" if r["id"] == row["representative_id"] else None
                  for r in rows]
        ui.product_grid(rows, ncols=5, badges=badges)
        st.write("")

# --- charts ---------------------------------------------------------------- #
with tab_charts:
    st.markdown("#### Where does the threshold sit?")
    sims = core.similarity_scores()
    fig = viz.plot_similarity_histogram(sims, threshold)
    st.pyplot(fig, width='stretch')
    st.caption("Within-articleType pairwise cosine similarities (log scale). The "
               "threshold is the dashed line; near-duplicates live in the thin "
               "high-similarity tail to its right.")

    st.markdown("#### Cluster-size distribution")
    st.pyplot(viz.plot_cluster_size_bar(clusters), width='stretch')

    st.markdown("#### Threshold sweep")
    sweep = core.threshold_sweep((0.92, 0.94, 0.96, 0.97, 0.975, 0.98, 0.99))
    st.dataframe(sweep, width='stretch', hide_index=True)

# --- table ----------------------------------------------------------------- #
with tab_table:
    show = catalog[["cluster_id", "canonical_name", "articleType", "baseColour",
                    "gender", "usage", "duplicate_count", "representative_id"]]
    st.dataframe(show, width='stretch', hide_index=True)
    st.download_button(
        "⬇️ Download catalog CSV",
        catalog.to_csv(index=False).encode("utf-8"),
        file_name=f"unique_catalog_{threshold:.3f}.csv",
        mime="text/csv")
