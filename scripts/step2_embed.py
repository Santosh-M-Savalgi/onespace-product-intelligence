"""Smoke test for build-order step 2 (§10.2): embed sample + cache to disk.

Run:  python scripts/step2_embed.py
Embeds the sampled images and productDisplayName texts with the shared
CLIPEmbedder, caches embeddings.npy / text_embeddings.npy, and verifies:
  * shapes are (N, 512) and row-aligned to metadata
  * vectors are L2-normalized (norm == 1) and finite
  * the joint space works: an image is closer to its OWN title than a random one
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from product_intel import config, data
from product_intel.embedder import CLIPEmbedder


def main():
    print("=" * 64)
    print("STEP 2 - CLIPEmbedder: embed sample + cache")
    print("=" * 64)

    meta = data.load_metadata()
    n = len(meta)
    print(f"[step2] metadata rows: {n}")

    embedder = CLIPEmbedder()

    t0 = time.time()
    img_emb = embedder.embed_image_paths(meta["image_path"].tolist())
    t1 = time.time()
    txt_emb = embedder.embed_texts(meta["productDisplayName"].tolist())
    t2 = time.time()

    np.save(config.IMG_EMB_PATH, img_emb)
    np.save(config.TEXT_EMB_PATH, txt_emb)

    # --- verifications -----------------------------------------------------
    print("\n--- shapes / dtype ---")
    print(f"  image emb: {img_emb.shape} {img_emb.dtype}")
    print(f"  text  emb: {txt_emb.shape} {txt_emb.dtype}")
    assert img_emb.shape == (n, config.EMBED_DIM), "image emb not row-aligned"
    assert txt_emb.shape == (n, config.EMBED_DIM), "text emb not row-aligned"

    print("\n--- L2 normalization (should be ~1.0) ---")
    inorm = np.linalg.norm(img_emb, axis=1)
    tnorm = np.linalg.norm(txt_emb, axis=1)
    print(f"  image norm  min/mean/max: {inorm.min():.4f} / {inorm.mean():.4f} / {inorm.max():.4f}")
    print(f"  text  norm  min/mean/max: {tnorm.min():.4f} / {tnorm.mean():.4f} / {tnorm.max():.4f}")
    print(f"  all finite: image={np.isfinite(img_emb).all()}  text={np.isfinite(txt_emb).all()}")

    # --- joint-space sanity: diagonal vs off-diagonal cosine ---------------
    k = min(300, n)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(n, size=k, replace=False)
    ie, te = img_emb[idx], txt_emb[idx]
    same = np.sum(ie * te, axis=1)                       # img[i] . title[i]
    perm = rng.permutation(k)
    rand = np.sum(ie * te[perm], axis=1)                 # img[i] . title[random]
    print("\n--- joint-space sanity (CLIP aligns image with its own title) ---")
    print(f"  mean cosine(image, OWN title)   : {same.mean():.4f}")
    print(f"  mean cosine(image, RANDOM title): {rand.mean():.4f}")
    print(f"  separation (should be positive) : {same.mean() - rand.mean():+.4f}")

    print("\n--- timing ---")
    print(f"  images: {t1 - t0:6.1f}s  ({n / (t1 - t0):.1f} img/s)")
    print(f"  texts : {t2 - t1:6.1f}s  ({n / (t2 - t1):.1f} txt/s)")
    print(f"\n[done] cached:\n  {config.IMG_EMB_PATH}\n  {config.TEXT_EMB_PATH}")


if __name__ == "__main__":
    main()
