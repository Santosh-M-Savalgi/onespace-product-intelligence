"""Task 1 — Smart Recommendation Engine (complementary products), §4.

No purchase logs exist, so "bought together" is *derived* by a 3-layer hybrid:

  Layer A  Category Compatibility Graph (curated, explainable) — a small hand
           graph at subCategory granularity: shoes <-> socks/watches/bags ...
  Layer B  Metadata-constrained candidate filtering — keep only candidates whose
           gender / usage fit the query (no Formal tie for a Sports shoe), with a
           relaxation cascade so a category never comes back empty by accident.
  Layer C  CLIP re-ranking — among the already-correct-category-and-context pool,
           rank by image-embedding cosine similarity (the shared VectorIndex from
           §3) to pick the *visually coordinated* socks/watch/bag, not a random one.

Layer D (GenAI graph expansion) is intentionally out of scope for this pass; the
system runs fully on A–C.
"""
from __future__ import annotations

import pandas as pd

from .index import VectorIndex

# --- Layer A: compatibility graph (subCategory -> complementary subCategories) ---
# Grounded in this dataset's actual subCategory vocabulary.
COMPATIBILITY_GRAPH: dict[str, list[str]] = {
    "Shoes":      ["Socks", "Watches", "Bags", "Belts", "Eyewear"],
    "Sandal":     ["Watches", "Bags", "Eyewear", "Belts"],
    "Flip Flops": ["Watches", "Bags", "Eyewear"],
    "Topwear":    ["Bottomwear", "Belts", "Watches", "Bags", "Shoes", "Eyewear"],
    "Bottomwear": ["Topwear", "Belts", "Shoes", "Socks", "Watches"],
    "Dress":      ["Shoes", "Bags", "Jewellery", "Watches"],
    "Saree":      ["Jewellery", "Bags", "Sandal"],
    "Watches":    ["Bags", "Belts", "Eyewear", "Wallets"],
    "Bags":       ["Watches", "Eyewear", "Wallets", "Belts"],
    "Belts":      ["Watches", "Wallets", "Bags", "Shoes"],
    "Wallets":    ["Belts", "Watches", "Bags"],
    "Socks":      ["Shoes", "Bottomwear"],
    "Eyewear":    ["Watches", "Bags", "Headwear"],
    "Jewellery":  ["Watches", "Bags", "Dress"],
    "Headwear":   ["Eyewear", "Topwear", "Bags"],
    "Ties":       ["Topwear", "Belts", "Watches", "Cufflinks"],
    "Cufflinks":  ["Ties", "Watches", "Belts"],
    "Scarves":    ["Topwear", "Bags"],
    "Stoles":     ["Topwear", "Bags"],
    "Innerwear":  ["Topwear", "Bottomwear"],
}

# Outfit "slots" — used to colour the compatibility-graph diagram (Layer A viz).
SLOTS: dict[str, str] = {
    "Shoes": "Footwear", "Sandal": "Footwear", "Flip Flops": "Footwear",
    "Topwear": "Topwear", "Innerwear": "Topwear", "Dress": "Topwear",
    "Saree": "Topwear", "Apparel Set": "Topwear", "Loungewear and Nightwear": "Topwear",
    "Bottomwear": "Bottomwear",
    "Bags": "Bags",
    "Watches": "Accessories", "Belts": "Accessories", "Eyewear": "Accessories",
    "Wallets": "Accessories", "Jewellery": "Accessories", "Headwear": "Accessories",
    "Ties": "Accessories", "Scarves": "Accessories", "Stoles": "Accessories",
    "Mufflers": "Accessories", "Gloves": "Accessories", "Cufflinks": "Accessories",
    "Socks": "Accessories",
}


def gender_allowed(query_gender: str) -> set[str]:
    """Genders compatible with the query's. Unisex is always allowed; a Unisex
    query accepts anything (watches/bags are frequently labelled Unisex)."""
    if query_gender == "Unisex":
        return {"Men", "Women", "Unisex", "Boys", "Girls"}
    return {query_gender, "Unisex"}


class RecommendationEngine:
    """Layer A+B+C over a shared VectorIndex."""

    def __init__(self, index: VectorIndex,
                 graph: dict[str, list[str]] = COMPATIBILITY_GRAPH,
                 slots: dict[str, str] = SLOTS):
        self.index = index
        self.meta = index.metadata
        self.graph = graph
        self.slots = slots

    # --- Layer B: build a candidate filter for one target category ----------
    def _candidate_filter(self, query_row, target_subcat, match_gender, match_usage):
        allowed_g = gender_allowed(query_row["gender"])
        q_usage = query_row["usage"]

        def fn(r) -> bool:
            if r["subCategory"] != target_subcat:
                return False
            if match_gender and r["gender"] not in allowed_g:
                return False
            if match_usage and not (r["usage"] == q_usage or r["usage"] == "Unknown"):
                return False
            return True
        return fn

    def _recommend_category(self, query_row, target_subcat, k):
        """Layer B (filter) + Layer C (CLIP re-rank) with a relaxation cascade."""
        qid = query_row["id"]
        cascade = [
            (True, True, "gender+usage"),
            (True, False, "gender only"),
            (False, False, "category only"),
        ]
        for match_gender, match_usage, applied in cascade:
            fn = self._candidate_filter(query_row, target_subcat, match_gender, match_usage)
            res = self.index.search_by_id(qid, k=k, filter_fn=fn)
            if len(res):
                return res, applied
        return res, "category only"  # empty

    # --- output contract (§4) ----------------------------------------------
    def recommend(self, product_id, k_per_category: int = 2, categories=None) -> dict:
        match = self.meta[self.meta["id"] == product_id]
        if match.empty:
            raise KeyError(f"product id {product_id} not in index")
        query_row = match.iloc[0]
        q_sub = query_row["subCategory"]
        complementary = categories or self.graph.get(q_sub, [])

        recommendations = []
        for cat in complementary:
            res, applied = self._recommend_category(query_row, cat, k_per_category)
            if not len(res):
                continue
            top = float(res.iloc[0]["score"])
            ctx = "category only" if applied == "category only" else f"matched {applied}"
            reason = (f"{cat} complements {q_sub} (compatibility rule); {ctx} "
                      f"vs {query_row['gender']}/{query_row['usage']}; "
                      f"CLIP-reranked (top visual sim {top:.2f}).")
            recommendations.append({
                "category": cat,
                "slot": self.slots.get(cat, "Other"),
                "items": res.to_dict("records"),
                "reason": reason,
                "applied_filter": applied,
            })

        return {"query_product": query_row.to_dict(),
                "recommendations": recommendations}
