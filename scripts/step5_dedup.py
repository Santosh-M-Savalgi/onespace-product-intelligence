"""Smoke test for build-order step 5 (§10.5): Task 2 Unique Catalog Creation.

Run:  python scripts/step5_dedup.py
Fuses image+title embeddings, shows the within-articleType similarity histogram
and a threshold sweep, clusters near-duplicates, canonicalizes, exports the
catalog CSV, and reports the headline reduction + purity self-check.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from product_intel import config, data, viz
from product_intel.dedup import CatalogBuilder, fuse_embeddings

pd.set_option("display.width", 120)

# Picked from the sweep below: 0.975 sits just past the "chaining knee" — the
# largest connected component collapses from ~75 (at 0.96) to 6, so groups are
# genuine near-duplicates rather than whole-category blobs. Catalog photography
# of one articleType is intrinsically similar (histogram is one broad mode with a
# thin tail, no separated dup bump), so the threshold must sit out in that tail.
CHOSEN_THRESHOLD = 0.975


def main():
    print("=" * 64)
    print("STEP 5 - Task 2: Unique Product Catalog (dedup)")
    print("=" * 64)

    meta = data.load_metadata()
    img = np.load(config.IMG_EMB_PATH)
    txt = np.load(config.TEXT_EMB_PATH)
    fused = fuse_embeddings(img, txt, image_weight=0.7)
    print(f"[step5] fused embeddings {fused.shape} (0.7*image + 0.3*title)")

    builder = CatalogBuilder(fused, meta, by="articleType")
    sims = builder.similarity_scores()
    print(f"[step5] within-articleType pairs: {len(sims):,}")
    qs = np.quantile(sims, [0.5, 0.9, 0.99, 0.999])
    print(f"        cosine quantiles  p50={qs[0]:.3f} p90={qs[1]:.3f} "
          f"p99={qs[2]:.3f} p99.9={qs[3]:.3f}  max={sims.max():.3f}")

    print("\n--- threshold sweep (justification, not a guess) ---")
    sweep = builder.threshold_sweep([0.92, 0.94, 0.96, 0.97, 0.975, 0.98, 0.99])
    print(sweep.to_string(index=False))

    print(f"\n--- chosen threshold = {CHOSEN_THRESHOLD} ---")
    catalog, clusters, stats = builder.build_catalog(CHOSEN_THRESHOLD)

    print(f"\n  HEADLINE: {stats['n_raw']:,} raw listings -> "
          f"{stats['n_unique']:,} unique products "
          f"({stats['reduction_pct']:.1f}% reduction)")
    print(f"  duplicate groups (size>1): {stats['n_dup_groups']}")
    print(f"  largest group size:        {stats['largest_group']}")
    print(f"  intra-cluster purity (articleType+baseColour mode): "
          f"{stats['purity']*100:.1f}%  (should be ~100%)")

    out_csv = config.DATA_DIR / "unique_catalog.csv"
    catalog.to_csv(out_csv, index=False)
    print(f"\n  catalog exported -> {out_csv}  ({len(catalog)} rows)")

    print("\n--- example duplicate groups (canonical name = longest title) ---")
    dup = catalog[catalog["duplicate_count"] > 1].head(3)
    for _, row in dup.iterrows():
        print(f"\n  group #{row['cluster_id']}  x{row['duplicate_count']}  "
              f"[{row['articleType']}/{row['baseColour']}]")
        print(f"    canonical: \"{row['canonical_name']}\"  (rep id={row['representative_id']})")
        members = meta[meta["id"].isin(row["member_ids"])]
        for _, m in members.iterrows():
            mark = "*" if m["id"] == row["representative_id"] else " "
            print(f"    {mark} {m['id']:>6}  {m['productDisplayName'][:50]}")

    # --- visualization deliverables ---------------------------------------
    print("\n--- saving figures ---")
    viz.plot_similarity_histogram(
        sims, CHOSEN_THRESHOLD,
        save_path=config.REPORT_ASSETS / "task2_similarity_histogram.png")
    viz.plot_cluster_size_bar(
        clusters, save_path=config.REPORT_ASSETS / "task2_cluster_sizes.png")
    for n, (_, row) in enumerate(dup.iterrows(), 1):
        members = meta[meta["id"].isin(row["member_ids"])]
        viz.plot_duplicate_cluster(
            members, row["representative_id"],
            title=f"Duplicate group x{row['duplicate_count']}: {row['canonical_name'][:40]}",
            save_path=config.REPORT_ASSETS / f"task2_cluster_{n}.png")

    print("\n[done] Task 2 smoke test complete.")


if __name__ == "__main__":
    main()
