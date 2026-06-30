"""Dataset loading, cleaning, and stratified sampling (build-order step 1, §2).

Defensive handling required by the spec:
  * read with on_bad_lines='skip' (a few rows have stray commas in the title)
  * styles.csv references ids with no local image (and we only have ~19.7k of
    the 44k images) -> keep only rows whose image file actually exists
  * usage / season / baseColour (and other filter columns) have missing values
    -> fill with "Unknown" instead of dropping, since Task 1 filters key off them
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from . import config


def image_path_for(pid) -> Path:
    """Absolute path to the local image for a product id."""
    return config.IMAGES_DIR / f"{pid}.jpg"


def _available_image_ids(images_dir: Path) -> set[str]:
    """Set of product ids (as strings) that have a local .jpg — one dir scan."""
    return {p.stem for p in images_dir.glob("*.jpg")}


def load_styles(styles_csv: Path | None = None,
                images_dir: Path | None = None,
                verbose: bool = True) -> pd.DataFrame:
    """Load + clean styles.csv, filtered to rows whose local image exists.

    Returns a dataframe with all original columns plus an absolute ``image_path``.
    """
    styles_csv = Path(styles_csv or config.STYLES_CSV)
    images_dir = Path(images_dir or config.IMAGES_DIR)

    df = pd.read_csv(styles_csv, on_bad_lines="skip")
    n_raw = len(df)

    # Fill missing categoricals rather than dropping (Task 1 filters need them).
    for col in config.FILL_UNKNOWN_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
    if "productDisplayName" in df.columns:
        df["productDisplayName"] = df["productDisplayName"].fillna("").astype(str)

    # Keep only rows whose image is actually on disk.
    available = _available_image_ids(images_dir)
    n_available = len(available)
    df = df[df["id"].astype(str).isin(available)].copy()
    df["image_path"] = df["id"].map(lambda i: str(image_path_for(i)))
    df = df.reset_index(drop=True)

    if verbose:
        print(f"[data] styles.csv rows (after on_bad_lines=skip): {n_raw:,}")
        print(f"[data] local images on disk:                      {n_available:,}")
        print(f"[data] rows kept (image exists):                  {len(df):,}")

    return df


def stratified_sample(df: pd.DataFrame,
                      n: int = config.SAMPLE_SIZE,
                      by: str = "masterCategory",
                      seed: int = config.SEED,
                      verbose: bool = True) -> pd.DataFrame:
    """Proportional stratified sample by ``by`` (default masterCategory).

    Every category gets at least one row so the demo queries (shoes, socks,
    watches, bags, shirts ...) are all represented. Result is sorted by id for a
    deterministic, cache-stable row order.
    """
    n = min(n, len(df))
    frac = n / len(df)

    parts = []
    for _, group in df.groupby(by):
        k = max(1, round(len(group) * frac))
        parts.append(group.sample(min(k, len(group)), random_state=seed))
    out = pd.concat(parts)

    # Proportional rounding can overshoot n; trim back down deterministically.
    if len(out) > n:
        out = out.sample(n, random_state=seed)

    out = out.sort_values("id").reset_index(drop=True)

    if verbose:
        print(f"[data] stratified sample by '{by}': {len(out):,} rows "
              f"(~{frac:.1%} of {len(df):,})")
    return out


def build_sample(sample_size: int = config.SAMPLE_SIZE,
                 seed: int = config.SEED,
                 save: bool = True,
                 verbose: bool = True) -> pd.DataFrame:
    """End-to-end step 1: load + clean + stratified-sample, optionally cache.

    The saved ``metadata.parquet`` is the source of truth that image/text
    embeddings (step 2) and the FAISS index (step 3) are kept row-aligned to.
    """
    df = load_styles(verbose=verbose)
    sample = stratified_sample(df, n=sample_size, seed=seed, verbose=verbose)
    if save:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(config.META_PATH, index=False)
        if verbose:
            print(f"[data] cached metadata -> {config.META_PATH}")
    return sample


def load_metadata() -> pd.DataFrame:
    """Load the cached sampled metadata (row-aligned to the embeddings)."""
    return pd.read_parquet(config.META_PATH)
