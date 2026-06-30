"""Smoke test for build-order step 1 (§10.1): load, clean, sample styles.csv.

Run:  python scripts/step1_data.py
Shows raw->filtered->sampled counts, category distributions, and confirms the
demo categories (shoes / socks / watches / bags / shirts) are represented.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from product_intel import config, data

pd.set_option("display.width", 120)


def main():
    print("=" * 64)
    print("STEP 1 — dataset load / clean / stratified sample")
    print("=" * 64)

    sample = data.build_sample(sample_size=config.SAMPLE_SIZE, seed=config.SEED)

    print("\n--- masterCategory distribution (sample) ---")
    print(sample["masterCategory"].value_counts())

    print("\n--- subCategory: top 12 (sample) ---")
    print(sample["subCategory"].value_counts().head(12))

    print("\n--- usage distribution (sample) ---")
    print(sample["usage"].value_counts())

    print("\n--- gender distribution (sample) ---")
    print(sample["gender"].value_counts())

    # Sanity: demo categories for the Task 1 / Task 3 smoke tests must be present.
    print("\n--- demo-category coverage (for later smoke tests) ---")
    at = sample["articleType"].str.lower()
    checks = {
        "Shoes (articleType ~ shoe)": at.str.contains("shoe").sum(),
        "Socks": (sample["articleType"] == "Socks").sum(),
        "Watches": (sample["articleType"] == "Watches").sum(),
        "Bags (Handbags/Backpacks/Laptop Bag)":
            sample["articleType"].isin(["Handbags", "Backpacks", "Laptop Bag", "Clutches", "Duffel Bag"]).sum(),
        "Shirts": (sample["articleType"] == "Shirts").sum(),
        "Belts": (sample["articleType"] == "Belts").sum(),
    }
    for name, cnt in checks.items():
        flag = "OK " if cnt > 0 else "!! "
        print(f"  {flag}{name:42s}: {cnt}")

    # A concrete running/sports shoe to drive the Task 1 example later.
    shoes = sample[sample["articleType"].isin(["Sports Shoes", "Casual Shoes"])]
    if len(shoes):
        ex = shoes.iloc[0]
        print(f"\n[ok] example shoe for Task 1 smoke test -> id={ex['id']}  "
              f"\"{ex['productDisplayName']}\"  ({ex['articleType']}, {ex['usage']}, {ex['gender']})")
    else:
        print("\n[warn] no Sports/Casual shoe in sample — raise SAMPLE_SIZE")

    print(f"\n[done] metadata cached at: {config.META_PATH}")
    print(f"[done] sample shape: {sample.shape}")


if __name__ == "__main__":
    main()
