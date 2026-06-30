"""Smoke test for build-order step 3 (§10.3): VectorIndex (FAISS).

Run:  python scripts/step3_index.py
Verifies the shared core (CLIPEmbedder + VectorIndex) end-to-end:
  * build IndexFlatIP from cached image embeddings
  * save -> load round-trip is identical
  * self-search returns the item itself at rank-0 with score ~1.0
  * image->image neighbours of a shoe are visually similar items
  * filter_fn does category-constrained retrieval (post-filter + re-rank)
  * TEXT query -> IMAGE index works (the shared-space property all 3 tasks rely on)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from product_intel import config, data
from product_intel.index import VectorIndex


def show(df, cols=("id", "score", "articleType", "baseColour", "productDisplayName")):
    for _, r in df.iterrows():
        print(f"    {r['id']:>6}  {r['score']:.3f}  {r['articleType']:<14} "
              f"{r['baseColour']:<10} {r['productDisplayName'][:46]}")


def main():
    print("=" * 64)
    print("STEP 3 - VectorIndex (FAISS) : shared-core validation")
    print("=" * 64)

    meta = data.load_metadata()
    img_emb = np.load(config.IMG_EMB_PATH)
    print(f"[step3] embeddings {img_emb.shape}, metadata {meta.shape}")

    idx = VectorIndex().build(img_emb, meta)
    print(f"[step3] built IndexFlatIP: ntotal={idx.ntotal}, dim={idx.dim}")

    # --- save / load round-trip -------------------------------------------
    idx.save(config.INDEX_PATH)
    idx2 = VectorIndex().load(config.INDEX_PATH)
    same_vecs = np.allclose(idx.vectors, idx2.vectors, atol=1e-6)
    same_meta = idx.metadata["id"].equals(idx2.metadata["id"])
    print(f"\n--- save/load round-trip ---")
    print(f"  vectors identical: {same_vecs} | metadata identical: {same_meta}")
    print(f"  reloaded from: {config.INDEX_PATH}")

    # --- self-search: rank-0 must be the item itself, score ~1.0 ----------
    rng = np.random.default_rng(config.SEED)
    probe = rng.choice(len(meta), size=5, replace=False)
    ok = True
    for i in probe:
        res = idx2.search(idx2.vectors[i], k=1)
        hit_id, hit_score = res.iloc[0]["id"], res.iloc[0]["score"]
        if hit_id != meta.iloc[i]["id"] or hit_score < 0.999:
            ok = False
    print(f"\n--- self-search sanity (rank-0 == self, score ~1.0) ---")
    print(f"  all 5 probes returned themselves at score ~1.0: {ok}")

    # --- image->image neighbours of a shoe --------------------------------
    shoes = meta[meta["articleType"].isin(["Sports Shoes", "Casual Shoes"])]
    qid = int(shoes.iloc[0]["id"])
    print(f"\n--- image->image neighbours of shoe id={qid} "
          f"(\"{shoes.iloc[0]['productDisplayName'][:40]}\") ---")
    show(idx2.search_by_id(qid, k=5))

    # --- filter_fn: same query, constrained to Watches --------------------
    print(f"\n--- filter_fn: nearest WATCHES to that shoe (cross-category) ---")
    watch_res = idx2.search_by_id(qid, k=5, filter_fn=lambda r: r["articleType"] == "Watches")
    show(watch_res)
    print(f"  all results are Watches: {(watch_res['articleType'] == 'Watches').all()}")

    # --- TEXT -> IMAGE: the shared-space property --------------------------
    from product_intel.embedder import CLIPEmbedder
    embedder = CLIPEmbedder()
    for query in ["a pair of running shoes", "a red handbag"]:
        qv = embedder.embed_texts([query])
        print(f"\n--- TEXT query -> IMAGE index: \"{query}\" ---")
        show(idx2.search(qv, k=5))

    print("\n[done] shared core (CLIPEmbedder + VectorIndex) verified.")


if __name__ == "__main__":
    main()
