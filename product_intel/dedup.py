"""Task 2 — Unique Product Catalog Creation (near-duplicate collapsing), §5.

Pipeline:
  1. (optional) fuse image + title embeddings: 0.7*img + 0.3*text, re-normalized,
     to catch dupes that are visually similar AND confirmed by title.
  2. pairwise cosine *within each articleType* only (cross-category pairs are
     never compared — saves compute, avoids false positives).
  3. choose a similarity threshold from the histogram (not a guessed constant).
  4. edge if sim > threshold -> connected components = duplicate groups.
  5. canonicalize each group: representative = closest to centroid; canonical
     name = longest productDisplayName; merged metadata = per-field mode.
  6. emit one row per group -> "N raw -> M unique (X% reduction)".

Validation: intra-cluster purity (% of members matching the group's
articleType+baseColour mode); ~100% means the threshold is well tuned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fuse_embeddings(img_emb: np.ndarray, txt_emb: np.ndarray,
                    image_weight: float = 0.7) -> np.ndarray:
    """alpha*image + (1-alpha)*text, re-L2-normalized (stays in cosine space)."""
    fused = image_weight * img_emb + (1.0 - image_weight) * txt_emb
    fused /= np.linalg.norm(fused, axis=1, keepdims=True).clip(min=1e-12)
    return fused.astype("float32")


def intra_group_pairs(vectors: np.ndarray, labels: pd.Series):
    """All within-group pairwise cosines, returned as global-index arrays.

    Returns (i_idx, j_idx, sims) over every pair (i<j) that shares a ``labels``
    value. Computed once; the histogram and any threshold reuse these.
    """
    ii, jj, ss = [], [], []
    labels = labels.reset_index(drop=True)
    for _, pos in labels.groupby(labels).groups.items():
        idx = np.asarray(pos)
        if len(idx) < 2:
            continue
        Vg = vectors[idx]
        S = Vg @ Vg.T
        a, b = np.triu_indices(len(idx), k=1)
        ii.append(idx[a]); jj.append(idx[b]); ss.append(S[a, b])
    if not ss:
        return (np.array([], int), np.array([], int), np.array([], "float32"))
    return (np.concatenate(ii), np.concatenate(jj),
            np.concatenate(ss).astype("float32"))


def connected_components(n: int, edges) -> list[list[int]]:
    """Duplicate groups = connected components (every node, singletons included)."""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    return [sorted(c) for c in nx.connected_components(G)]


class CatalogBuilder:
    def __init__(self, vectors: np.ndarray, metadata: pd.DataFrame,
                 by: str = "articleType"):
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.meta = metadata.reset_index(drop=True)
        self.by = by
        self._pairs = None  # (i, j, sims) cache

    @property
    def pairs(self):
        if self._pairs is None:
            self._pairs = intra_group_pairs(self.vectors, self.meta[self.by])
        return self._pairs

    def similarity_scores(self) -> np.ndarray:
        return self.pairs[2]

    def edges_at(self, threshold: float):
        i, j, s = self.pairs
        mask = s > threshold
        return list(zip(i[mask].tolist(), j[mask].tolist()))

    def cluster(self, threshold: float) -> list[list[int]]:
        return connected_components(len(self.meta), self.edges_at(threshold))

    # --- Step 4: canonicalize one cluster ----------------------------------
    def _canonicalize(self, members: list[int], cluster_id: int) -> dict:
        rows = self.meta.iloc[members]
        # representative = closest to the cluster centroid
        centroid = self.vectors[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
        rep_local = int(np.argmax(self.vectors[members] @ centroid))
        rep = rows.iloc[rep_local]
        # canonical name = longest / most complete productDisplayName
        canonical_name = max(rows["productDisplayName"], key=len)

        def mode(col):
            m = rows[col].mode()
            return m.iloc[0] if len(m) else rep[col]

        return {
            "cluster_id": cluster_id,
            "canonical_name": canonical_name,
            "representative_id": int(rep["id"]),
            "articleType": mode("articleType"),
            "baseColour": mode("baseColour"),
            "gender": mode("gender"),
            "usage": mode("usage"),
            "season": mode("season"),
            "duplicate_count": len(members),
            "member_ids": [int(x) for x in rows["id"].tolist()],
            "image_path": rep["image_path"],
        }

    # --- Step 5: emit catalog ----------------------------------------------
    def build_catalog(self, threshold: float):
        clusters = self.cluster(threshold)
        catalog = pd.DataFrame(
            [self._canonicalize(c, cid) for cid, c in enumerate(clusters)]
        ).sort_values("duplicate_count", ascending=False).reset_index(drop=True)
        stats = {
            "threshold": threshold,
            "n_raw": len(self.meta),
            "n_unique": len(clusters),
            "reduction_pct": 100.0 * (1 - len(clusters) / len(self.meta)),
            "n_dup_groups": int((catalog["duplicate_count"] > 1).sum()),
            "largest_group": int(catalog["duplicate_count"].max()),
            "purity": self.purity(clusters),
        }
        return catalog, clusters, stats

    # --- Validation: intra-cluster purity ----------------------------------
    def purity(self, clusters: list[list[int]]) -> float:
        """Mean over multi-member clusters of the fraction sharing the cluster's
        (articleType, baseColour) mode. ~1.0 == well-tuned threshold."""
        fracs = []
        for c in clusters:
            if len(c) < 2:
                continue
            rows = self.meta.iloc[c]
            key = rows["articleType"].astype(str) + "|" + rows["baseColour"].astype(str)
            fracs.append((key == key.mode().iloc[0]).mean())
        return float(np.mean(fracs)) if fracs else 1.0

    def threshold_sweep(self, thresholds) -> pd.DataFrame:
        """Justification table: how clusters / reduction / purity move with t."""
        out = []
        for t in thresholds:
            clusters = self.cluster(t)
            n_dup = sum(1 for c in clusters if len(c) > 1)
            out.append({
                "threshold": t,
                "n_unique": len(clusters),
                "reduction_pct": round(100.0 * (1 - len(clusters) / len(self.meta)), 1),
                "n_dup_groups": n_dup,
                "largest_group": max(len(c) for c in clusters),
                "purity": round(self.purity(clusters), 3),
            })
        return pd.DataFrame(out)
