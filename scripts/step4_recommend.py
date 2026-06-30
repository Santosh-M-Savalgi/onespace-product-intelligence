"""Smoke test for build-order step 4 (§10.4): Task 1 Recommendation Engine.

Run:  python scripts/step4_recommend.py
Runs the assignment's literal example (Running/Sports Shoe -> Socks / Watch /
Bag), prints the output contract, and saves the compatibility-graph diagram and
the recommendation grid to report_assets/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")  # headless: save PNGs, no display

from product_intel import config
from product_intel.index import VectorIndex
from product_intel.recommend import RecommendationEngine, COMPATIBILITY_GRAPH, SLOTS
from product_intel import viz


def main():
    print("=" * 64)
    print("STEP 4 - Task 1: Recommendation Engine (Layers A-C)")
    print("=" * 64)

    config.REPORT_ASSETS.mkdir(parents=True, exist_ok=True)
    index = VectorIndex().load(config.INDEX_PATH)
    engine = RecommendationEngine(index)

    # The assignment's example: a running/sports shoe.
    shoes = index.metadata[index.metadata["articleType"] == "Sports Shoes"]
    qid = int(shoes.iloc[0]["id"])

    result = engine.recommend(qid, k_per_category=2)
    q = result["query_product"]

    print(f"\nQUERY  #{q['id']}  \"{q['productDisplayName']}\"")
    print(f"       subCategory={q['subCategory']}  articleType={q['articleType']}  "
          f"gender={q['gender']}  usage={q['usage']}")
    print(f"\nCompatibility-graph complements for '{q['subCategory']}': "
          f"{COMPATIBILITY_GRAPH.get(q['subCategory'])}")

    print("\n--- RECOMMENDATIONS (output contract) ---")
    got_categories = []
    for rec in result["recommendations"]:
        got_categories.append(rec["category"])
        print(f"\n  [{rec['category']}]  ({rec['slot']})")
        print(f"    reason: {rec['reason']}")
        for it in rec["items"]:
            print(f"      - {it['id']:>6}  sim={it['score']:.3f}  "
                  f"{it['articleType']:<12} {it['baseColour']:<9} "
                  f"{it['productDisplayName'][:42]}")

    # Validation: the spec's three target categories must be present.
    print("\n--- validation (spec example: Shoes -> Socks / Watches / Bags) ---")
    for target in ["Socks", "Watches", "Bags"]:
        present = target in got_categories
        print(f"  {'OK ' if present else '!! '}{target} recommended: {present}")

    # Visualization deliverables.
    print("\n--- saving figures ---")
    viz.plot_compatibility_graph(
        COMPATIBILITY_GRAPH, SLOTS, highlight=q["subCategory"],
        save_path=config.REPORT_ASSETS / "task1_compatibility_graph.png")
    viz.plot_recommendations(
        result, save_path=config.REPORT_ASSETS / "task1_recommendation_grid.png")

    print("\n[done] Task 1 smoke test complete.")


if __name__ == "__main__":
    main()
