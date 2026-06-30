"""VectorIndex — one FAISS index over the image embeddings, shared by all tasks (§3).

Because every vector is L2-normalized (see CLIPEmbedder), an inner-product index
(``IndexFlatIP``) is exact cosine similarity. The same index answers:
  * Task 1 — image query + metadata ``filter_fn`` (recommend)
  * Task 2 — pulls the raw vectors back out for clustering (dedup)
  * Task 3 — *text* query vector against the *image* vectors (reverse search)

FAISS cannot filter by metadata, so ``filter_fn`` is implemented as the spec
prescribes: over-fetch, post-filter the candidate rows, keep the top-k by score
(results come back already sorted by score, so filtering preserves the ranking).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import faiss
import numpy as np
import pandas as pd

from . import config


class VectorIndex:
    def __init__(self, dim: int = config.EMBED_DIM):
        self.dim = dim
        self.index: faiss.Index | None = None
        self.metadata: pd.DataFrame | None = None
        self.vectors: np.ndarray | None = None   # row-aligned to metadata

    # --- build -------------------------------------------------------------
    def build(self, vectors: np.ndarray, metadata_df: pd.DataFrame) -> "VectorIndex":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.shape[0] != len(metadata_df):
            raise ValueError(
                f"vectors ({vectors.shape[0]}) and metadata ({len(metadata_df)}) "
                "must be row-aligned")
        index = faiss.IndexFlatIP(self.dim)
        index.add(vectors)
        self.index = index
        self.metadata = metadata_df.reset_index(drop=True)
        self.vectors = vectors
        return self

    @property
    def ntotal(self) -> int:
        return 0 if self.index is None else self.index.ntotal

    def _row_for_id(self, product_id) -> int:
        """Positional row index for a product id (for self-queries / re-rank)."""
        hits = self.metadata.index[self.metadata["id"] == product_id]
        if len(hits) == 0:
            raise KeyError(f"product id {product_id} not in index")
        return int(hits[0])

    # --- search ------------------------------------------------------------
    def search(self,
               query_vec: np.ndarray,
               k: int = 10,
               filter_fn: Callable[[pd.Series], bool] | None = None,
               exclude_ids: set | list | None = None) -> pd.DataFrame:
        """Top-k metadata rows for a single query vector, with a ``score`` column.

        ``filter_fn(row)`` -> bool keeps candidate rows; ``exclude_ids`` drops
        specific product ids (e.g. the query product itself).
        """
        if self.index is None:
            raise RuntimeError("index not built")
        q = np.ascontiguousarray(np.atleast_2d(query_vec), dtype="float32")  # (1, dim)

        # Over-fetch when filtering. At this scale (a few thousand) scanning the
        # whole index for a filtered query is cheap and exact.
        need_all = filter_fn is not None or exclude_ids
        fetch = self.ntotal if need_all else min(k, self.ntotal)
        scores, idx = self.index.search(q, fetch)
        scores, idx = scores[0], idx[0]

        exclude = set(exclude_ids) if exclude_ids else set()
        rows, keep_scores = [], []
        for score, i in zip(scores, idx):
            if i < 0:
                continue
            row = self.metadata.iloc[i]
            if row["id"] in exclude:
                continue
            if filter_fn is not None and not filter_fn(row):
                continue
            rows.append(row)
            keep_scores.append(float(score))
            if len(rows) >= k:
                break

        if not rows:
            out = self.metadata.iloc[0:0].copy()
            out["score"] = []
            return out
        out = pd.DataFrame(rows).reset_index(drop=True)
        out["score"] = keep_scores
        return out

    def search_by_id(self, product_id, k: int = 10, **kw) -> pd.DataFrame:
        """Image-to-image search using a product already in the index."""
        row = self._row_for_id(product_id)
        exclude = set(kw.pop("exclude_ids", set())) | {product_id}
        return self.search(self.vectors[row], k=k, exclude_ids=exclude, **kw)

    # --- persistence -------------------------------------------------------
    def save(self, path: str | Path = config.INDEX_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        self.metadata.to_parquet(str(path) + ".meta.parquet", index=False)

    def load(self, path: str | Path = config.INDEX_PATH) -> "VectorIndex":
        path = Path(path)
        self.index = faiss.read_index(str(path))
        self.metadata = pd.read_parquet(str(path) + ".meta.parquet")
        # IndexFlatIP stores the raw vectors; recover them for Task 2 / re-rank.
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal)
        self.dim = self.index.d
        return self
