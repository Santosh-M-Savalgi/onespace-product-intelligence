"""Shared visualization helpers (§7).

One ``show_image_grid`` reused by all three tasks, plus the two Task-1-specific
figures (recommendation layout + compatibility graph). All functions return the
matplotlib Figure and optionally save a PNG for the report.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Slot -> colour for the compatibility graph.
SLOT_COLORS = {
    "Footwear": "#e15759", "Topwear": "#4e79a7", "Bottomwear": "#76b7b2",
    "Bags": "#f28e2b", "Accessories": "#59a14f", "Other": "#bab0ac",
}


def _imshow(ax, path, label=None):
    try:
        ax.imshow(Image.open(path).convert("RGB"))
    except Exception:
        ax.text(0.5, 0.5, "[missing]", ha="center", va="center")
    ax.set_xticks([]); ax.set_yticks([])
    if label:
        ax.set_title(label, fontsize=8)


def show_image_grid(items: list[dict], title: str, labels: list[str] | None = None,
                    ncols: int = 5, tile: float = 2.2, save_path=None):
    """Generic grid of product images. ``items`` are rows/dicts with image_path."""
    n = len(items)
    if n == 0:
        fig, ax = plt.subplots(figsize=(4, 1)); ax.axis("off")
        ax.text(0.5, 0.5, f"{title}\n(no items)", ha="center"); return fig
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(tile * ncols, tile * nrows))
    axes = [axes] if n == 1 else list(axes.flat)
    for j, ax in enumerate(axes):
        if j < n:
            it = items[j]
            lbl = labels[j] if labels is not None else it.get("productDisplayName", "")[:24]
            _imshow(ax, it["image_path"], lbl)
        else:
            ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig


def plot_recommendations(result: dict, save_path=None, max_items: int = 3):
    """Task-1 deliverable: big query image on the left, recommendations grouped by
    category on the right, each tile labelled with category + similarity score."""
    from matplotlib.gridspec import GridSpec

    q = result["query_product"]
    recs = result["recommendations"]
    R = max(1, len(recs))
    K = min(max_items, max((len(r["items"]) for r in recs), default=1))

    fig = plt.figure(figsize=(2.3 * (K + 1.4), 2.3 * R))
    gs = GridSpec(R, K + 1, figure=fig, width_ratios=[1.4] + [1] * K)

    ax_q = fig.add_subplot(gs[:, 0])
    _imshow(ax_q, q["image_path"])
    ax_q.set_title(f"QUERY\n{q['productDisplayName'][:28]}\n"
                   f"({q['articleType']}, {q['gender']}/{q['usage']})", fontsize=9)

    for r, rec in enumerate(recs):
        for j in range(K):
            ax = fig.add_subplot(gs[r, j + 1])
            if j < len(rec["items"]):
                it = rec["items"][j]
                _imshow(ax, it["image_path"], f"{rec['category']}  {it['score']:.2f}")
            else:
                ax.axis("off")
    fig.suptitle(f"Recommendations for #{q['id']} — {q['productDisplayName'][:40]}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig


def plot_similarity_histogram(sims, threshold: float, save_path=None):
    """Task-2 deliverable: distribution of within-articleType pairwise cosines.
    Near-duplicates show up as a high-similarity bump separate from the bulk;
    the chosen threshold is drawn as a vertical line (the justification)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(sims, bins=120, color="#4e79a7", alpha=0.85)
    ax.axvline(threshold, color="#e15759", linestyle="--", linewidth=2,
               label=f"threshold = {threshold:.2f}")
    ax.set_yscale("log")  # the dup bump is tiny vs the bulk; log makes it visible
    ax.set_xlabel("cosine similarity (within articleType)")
    ax.set_ylabel("pair count (log)")
    ax.set_title("Task 2 — pairwise similarity distribution & threshold choice",
                 fontsize=12, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig


def plot_cluster_size_bar(clusters, save_path=None):
    """Task-2 deliverable: how many groups have size 1, 2, 3, ..."""
    from collections import Counter
    sizes = Counter(len(c) for c in clusters)
    xs = sorted(sizes)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(x) for x in xs], [sizes[x] for x in xs], color="#59a14f")
    ax.set_xlabel("cluster size (members)")
    ax.set_ylabel("number of clusters")
    ax.set_yscale("log")
    for x in xs:
        ax.text(str(x), sizes[x], str(sizes[x]), ha="center", va="bottom", fontsize=8)
    ax.set_title("Task 2 — cluster-size distribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig


def plot_duplicate_cluster(rows, representative_id, title, save_path=None, ncols=5):
    """Task-2 deliverable: one near-duplicate group; the canonical representative
    is highlighted with a green border + label."""
    rows = list(rows.to_dict("records")) if hasattr(rows, "to_dict") else list(rows)
    n = len(rows)
    ncols = min(ncols, n); nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.4 * nrows))
    axes = [axes] if n == 1 else list(axes.flat)
    for j, ax in enumerate(axes):
        if j >= n:
            ax.axis("off"); continue
        it = rows[j]
        is_rep = it["id"] == representative_id
        _imshow(ax, it["image_path"],
                ("CANONICAL  " if is_rep else "") + f"{it['id']}  {it['baseColour']}")
        if is_rep:
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#59a14f"); s.set_linewidth(4)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig


def plot_compatibility_graph(graph: dict, slots: dict, save_path=None, highlight=None):
    """Layer-A deliverable: the curated category compatibility graph, nodes
    coloured by outfit slot; optionally highlight one query category's edges."""
    import networkx as nx

    G = nx.DiGraph()
    for src, dsts in graph.items():
        for d in dsts:
            G.add_edge(src, d)

    pos = nx.spring_layout(G, seed=42, k=0.9)
    node_colors = [SLOT_COLORS.get(slots.get(n, "Other"), "#bab0ac") for n in G.nodes]

    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500,
                           edgecolors="white", linewidths=1.5, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", ax=ax)
    if highlight and highlight in G:
        hl = [(highlight, d) for d in G.successors(highlight)]
        nx.draw_networkx_edges(G, pos, edgelist=list(G.edges), edge_color="#dddddd",
                               arrows=True, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=hl, edge_color="#e15759", width=2.2,
                               arrows=True, arrowsize=18, ax=ax)
    else:
        nx.draw_networkx_edges(G, pos, edge_color="#cccccc", arrows=True,
                               alpha=0.6, ax=ax)

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                          markersize=11, label=s) for s, c in SLOT_COLORS.items() if s != "Other"]
    ax.legend(handles=handles, loc="upper left", fontsize=9, title="Outfit slot")
    ax.set_title("Layer A — Category Compatibility Graph"
                 + (f"  (highlighting: {highlight})" if highlight else ""),
                 fontsize=13, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight"); print(f"[viz] saved {save_path}")
    return fig
