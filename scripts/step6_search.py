"""Smoke test for build-order step 6 (§10.6): Task 3 Reverse Product Search.

Run:  python scripts/step6_search.py
Embeds a free-text query with the CLIP *text* tower and searches the *same*
image FAISS index built in step 3 — no extra model, no separate index. Runs the
assignment's literal example ("blue casual shirt" -> top hits should be blue
shirts), prints the ranked results, and saves a result grid to report_assets/.

This doubles as the end-to-end sanity check of the embedding pipeline that
Tasks 1 and 2 also depend on: if text->image retrieval is sensible here, the
shared 512-d space is wired up correctly everywhere.

The interactive ipywidgets UI (§6) lives in product_intel.search.build_search_ui
and is exercised inside the notebook; this headless script renders PNGs instead.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")  # headless: save PNGs, no display

from product_intel import config, viz
from product_intel.index import VectorIndex
from product_intel.search import ReverseSearch

# The assignment's literal example plus a few more to show the text tower
# generalizes across colour / category / usage / pattern.
QUERIES = [
    "blue casual shirt",
    "red floral summer dress",
    "black leather formal shoes",
    "women's running shoes",
]

# A query "passes" if its intended colour + category words actually dominate the
# top results. (No ground-truth labels exist, so this is a self-check, same
# spirit as Task 2's purity number.)
EXPECT = {
    "blue casual shirt": {"colour": "Blue", "types": ("Shirts", "Tshirts", "Tops")},
}


def _self_check(query: str, res) -> None:
    spec = EXPECT.get(query)
    if spec is None or res.empty:
        return
    top = res.head(5)
    colour_hits = (top["baseColour"].str.contains(spec["colour"], case=False)).sum()
    type_hits = top["articleType"].isin(spec["types"]).sum()
    print(f"\n  self-check for \"{query}\" (top 5):")
    print(f"    {'OK ' if colour_hits >= 3 else '!! '}"
          f"{colour_hits}/5 are {spec['colour']}")
    print(f"    {'OK ' if type_hits  >= 3 else '!! '}"
          f"{type_hits}/5 are shirt-like {spec['types']}")


def main():
    print("=" * 64)
    print("STEP 6 - Task 3: Reverse Product Search (CLIP text->image)")
    print("=" * 64)

    config.REPORT_ASSETS.mkdir(parents=True, exist_ok=True)
    index = VectorIndex().load(config.INDEX_PATH)
    print(f"[step6] loaded index with {index.ntotal:,} image vectors")

    # Reuse the shared CLIP backbone + the one image index from step 3.
    rs = ReverseSearch(index)

    for query in QUERIES:
        res = rs.search(query, k=8)
        print(f"\n--- query: \"{query}\"  (top {len(res)}) ---")
        for _, r in res.iterrows():
            print(f"    sim={r['score']:.3f}  {r['articleType']:<14} "
                  f"{r['baseColour']:<9} {r['gender']:<6} "
                  f"{r['productDisplayName'][:42]}")
        _self_check(query, res)

        # Visualization deliverable: the text query + its top-K image grid.
        slug = query.replace(" ", "_").replace("'", "")
        labels = [f"{r['articleType']} · {r['baseColour']}\n{r['score']:.2f}"
                  for _, r in res.iterrows()]
        viz.show_image_grid(
            res.to_dict("records"), f'Reverse search: "{query}"',
            labels=labels, ncols=4,
            save_path=config.REPORT_ASSETS / f"task3_search_{slug}.png")

    print("\n[done] Task 3 smoke test complete.")


if __name__ == "__main__":
    main()
