# 🛍️ Product Intelligence

A fashion-catalog intelligence system built on a **single shared CLIP embedding space**, exposed through a polished Streamlit web app. One FAISS index, built once, powers three distinct query patterns:

| Task | What it does | Module |
|---|---|---|
| 🔎 **Reverse Search** | Free-text query → matching product photos (CLIP text→image) | `product_intel/search.py` |
| 🧩 **Recommendations** | Complementary products — rules + metadata filter + CLIP re-rank | `product_intel/recommend.py` |
| 🗂️ **Unique Catalog** | Collapses near-duplicate listings into one canonical row each | `product_intel/dedup.py` |

Plus a **Dataset Browser** to filter and explore the indexed catalog.

**Dataset:** [Fashion Product Images (Small)](https://www.kaggle.com/code/sahandakramipour/fashion-product-images-small) — `styles.csv` + product photos.
**Backbone:** `openai/clip-vit-base-patch32` (512-d joint image/text space).

---

## Table of contents

- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Quick start (use the bundled cache)](#quick-start-use-the-bundled-cache)
- [⚠️ Known gotcha: image paths in the bundled cache](#️-known-gotcha-image-paths-in-the-bundled-cache)
- [Full setup (rebuild from the real dataset)](#full-setup-rebuild-from-the-real-dataset)
- [Running the pipeline scripts](#running-the-pipeline-scripts)
- [The Streamlit app](#the-streamlit-app)
- [How each task works](#how-each-task-works)
- [Results from the reference run](#results-from-the-reference-run)
- [Configuration](#configuration)
- [Requirements](#requirements)
- [Reports & assets](#reports--assets)
- [Assumptions, tradeoffs, and what's intentionally out of scope](#assumptions-tradeoffs-and-whats-intentionally-out-of-scope)

---

## Architecture

The three tasks are not three separate ML pipelines. They are **three different query patterns against one shared CLIP embedding space**:

```
                    styles.csv + product images
                              │
                    CLIPEmbedder (shared, product_intel/embedder.py)
                    image_tower / text_tower → 512-d joint space
                    every vector L2-normalized on output
                              │
                    VectorIndex (FAISS IndexFlatIP, product_intel/index.py)
                    inner product on L2-normalized vectors = exact cosine similarity
          ┌───────────────────┼───────────────────┐
          │                   │                   │
   Task 1 Recommend    Task 2 Dedup         Task 3 Reverse Search
   "near, but           "near, same         "text vector vs
    different category,  category,           image vectors"
    same context"         cluster"
```

Because CLIP's image and text encoders are trained to land in the *same* vector space, this single index supports category-aware similarity (Task 1), pure visual duplicate detection (Task 2), and free-text retrieval (Task 3) — with no extra models. `CLIPEmbedder` and `VectorIndex` are built once in `product_intel/` and reused everywhere; no task re-implements its own embedding logic. The Streamlit app in `app/` is a thin presentation layer on top — all the actual intelligence lives in `product_intel/`, so the same code backs the notebook, the standalone scripts, and the web UI.

---

## Project structure

```
onespace-product-intelligence/
├── app/                          # Streamlit web app (UI layer only)
│   ├── Home.py                   #   entry point — overview + navigation cards
│   ├── core.py                   #   cached resource loaders: index, engines, CLIP model (lazy)
│   ├── ui.py                     #   reusable components (hero, product grid, metric row, CSS)
│   └── pages/                    #   one file per task (Streamlit multipage app)
│       ├── 1_Reverse_Search.py
│       ├── 2_Recommendations.py
│       ├── 3_Unique_Catalog.py
│       └── 4_Dataset_Browser.py
│
├── product_intel/                # core ML package — UI-agnostic, reused everywhere
│   ├── config.py                 #   paths, model name, sample size, seed
│   ├── data.py                   #   load / clean / stratified-sample styles.csv
│   ├── embedder.py               #   CLIPEmbedder — image & text → 512-d space
│   ├── index.py                  #   VectorIndex — FAISS IndexFlatIP (cosine)
│   ├── recommend.py               #   Task 1 — recommendation engine
│   ├── dedup.py                  #   Task 2 — near-duplicate catalog builder
│   ├── search.py                 #   Task 3 — reverse (text→image) search + ipywidgets UI
│   └── viz.py                    #   matplotlib charts shared by scripts/notebook/report
│
├── scripts/                      # step1…step6 — build the cache, double as smoke tests
│   ├── step1_data.py             #   load/clean/sample → metadata.parquet
│   ├── step2_embed.py            #   CLIP-embed images + titles → .npy caches
│   ├── step3_index.py            #   build + save the FAISS index, validate shared core
│   ├── step4_recommend.py        #   Task 1 smoke test (Shoe → Socks/Watch/Bag)
│   ├── step5_dedup.py            #   Task 2 smoke test (histogram, sweep, catalog export)
│   └── step6_search.py           #   Task 3 smoke test ("blue casual shirt")
│
├── data/                         # cache (regenerable, but pre-built copy is committed)
│   ├── metadata.parquet          #   the sampled rows — source of truth, row-aligned to embeddings
│   ├── embeddings.npy            #   image embeddings (N × 512)
│   ├── text_embeddings.npy       #   productDisplayName embeddings (N × 512)
│   ├── faiss.index               #   FAISS IndexFlatIP over embeddings.npy
│   ├── faiss.index.meta.parquet  #   metadata snapshot paired with the saved index
│   └── unique_catalog.csv        #   Task 2 output — exported deduplicated catalog
│
├── sample_dataset(rename it as kaggle)/   # small bundled demo subset — see setup section below
│   ├── images/                   #   199 sample product photos
│   └── styles.csv                #   matching metadata rows
│
├── report_assets/                # PNGs referenced by docs/report.md
├── docs/
│   ├── report.md                 # short write-up of all three tasks with real results
│   ├── product_intelligence_build_spec.md   # original build spec used to drive this implementation
│   └── Product_Intelligence_Report(1).docx  # exported Word version of the report
├── notebooks/
│   └── fashion-product-images-small.ipynb   # original exploration notebook
│
├── .streamlit/config.toml        # app theme (dark, indigo accent)
├── run_app.sh / run_app.bat      # one-line launchers (mac/linux / windows)
└── requirements.txt
```

---

## Quick start (use the bundled cache)

The fastest way to see the app running is to use the **pre-computed cache already committed in `data/`** (FAISS index, embeddings, sampled metadata) — this skips CLIP entirely until you open Reverse Search.

```bash
git clone https://github.com/Santosh-M-Savalgi/onespace-product-intelligence.git
cd onespace-product-intelligence
pip install -r requirements.txt

# Windows
run_app.bat
# macOS / Linux
./run_app.sh
# or, any platform:
python -m streamlit run app/Home.py
```

The app opens at **http://localhost:8501**. Reverse Search, Unique Catalog, and the Dataset Browser will work immediately. **Read the next section before you celebrate**, though — Recommendations and any page that displays product *images* needs one fix first.

---

## ⚠️ Known gotcha: image paths in the bundled cache

The committed `data/metadata.parquet` stores each product's image location as an **absolute filesystem path**, baked in at the moment the cache was built on the original development machine:

```
C:\Users\smsav\OneDrive\Desktop\genai boot camp\kaggle\input\images\images\1530.jpg
```

That path will not exist on a fresh clone — not on a different Windows machine, and definitely not on macOS/Linux. FAISS search, similarity scores, and recommendation logic all still work correctly (none of that touches the filesystem), but **every product image in the UI will fail to render** until this is fixed, because `app/core.py:image_for()` returns that stored path as-is and hands it straight to `st.image(...)`.

You have two ways to fix it — pick whichever matches what you want to do:

**Option A — fast demo, 199 images.** Use the small bundled sample so the app has *something* to show without downloading the full dataset:

```bash
# the folder name is a hint — restructure it into the layout config.py expects
mkdir -p kaggle/input/images/images data/raw
mv "sample_dataset(rename it as kaggle)/images/"*.jpg kaggle/input/images/images/
mv "sample_dataset(rename it as kaggle)/styles.csv"   data/raw/styles.csv

# rebuild the cache against this small set (fast, a minute or two on CPU)
python scripts/step1_data.py
python scripts/step2_embed.py
python scripts/step3_index.py
```

Note this 199-image subset is much smaller than the 3,999-product sample the committed cache and `docs/report.md` numbers were built from — recommendations/dedup coverage will be sparser, but the app will run end-to-end with correctly rendering images.

**Option B — full reproduction, ~3,999 products.** Follow [Full setup](#full-setup-rebuild-from-the-real-dataset) below to fetch the real Kaggle dataset and rebuild the cache at full scale — this matches the numbers reported in `docs/report.md`.

Either way, the fix is the same shape: get `styles.csv` to `data/raw/styles.csv` and the image files to `kaggle/input/images/images/*.jpg` (paths defined in `product_intel/config.py`), then rerun `scripts/step1_data.py` → `step2_embed.py` → `step3_index.py` so a fresh `metadata.parquet` with paths that actually exist on your machine gets written.

---

## Full setup (rebuild from the real dataset)

1. **Get a Kaggle API token** (Kaggle account → Settings → Create New Token → downloads `kaggle.json`). Place it at `~/.kaggle/kaggle.json` (Linux/macOS) or `%USERPROFILE%\.kaggle\kaggle.json` (Windows).

2. **Download the dataset:**
   ```bash
   pip install kaggle
   kaggle datasets download -d sahandakramipour/fashion-product-images-small
   unzip fashion-product-images-small.zip -d kaggle_raw
   ```

3. **Place files where `product_intel/config.py` expects them:**
   ```bash
   mkdir -p data/raw kaggle/input/images/images
   cp kaggle_raw/.../styles.csv      data/raw/styles.csv
   cp kaggle_raw/.../images/*.jpg    kaggle/input/images/images/
   ```
   *(`data.py` is defensive about this dataset's known quirks — it loads `styles.csv` with `on_bad_lines="skip"` for a handful of malformed rows, and automatically filters to only the rows whose image file actually exists on disk, so a partial image set is fine.)*

4. **Install dependencies and build the cache:**
   ```bash
   pip install -r requirements.txt
   python scripts/step1_data.py
   python scripts/step2_embed.py    # this is the slow step — see timing notes below
   python scripts/step3_index.py
   ```

5. **Launch the app:**
   ```bash
   python -m streamlit run app/Home.py
   ```

**Timing note:** `step2_embed.py` embeds every sampled image through CLIP — a few minutes on a CPU-only machine for the default 4,000-product sample, much faster with a GPU (`torch` auto-detects CUDA). If you only have a handful of images locally (Option A above), this step finishes in seconds.

---

## Running the pipeline scripts

Each script is both a build step and a self-contained smoke test — it prints verification output as it runs, not just a final result.

```bash
python scripts/step1_data.py        # load, clean, stratified-sample → metadata.parquet
                                     # verifies: demo categories (shoes/socks/watches/bags/shirts) present

python scripts/step2_embed.py       # CLIP image + title embeddings (cached .npy)
                                     # verifies: shapes (N,512), L2 norm ≈ 1.0, all finite,
                                     #           image embeds closer to OWN title than a random one

python scripts/step3_index.py       # build + save FAISS index
                                     # verifies: save/load round-trip identical, self-search
                                     #           returns the item itself at rank-0 (score ≈ 1.0),
                                     #           filter_fn category-constrained retrieval works,
                                     #           TEXT query → IMAGE index returns sensible results

python scripts/step4_recommend.py   # Task 1 smoke test — Running/Sports Shoe → Socks/Watch/Bag

python scripts/step5_dedup.py       # Task 2 smoke test — similarity histogram, threshold sweep,
                                     #           catalog export, purity self-check

python scripts/step6_search.py      # Task 3 smoke test — "blue casual shirt" and other example queries
```

Run them in order on first setup; after that, only re-run from whichever step's inputs actually changed (e.g. just `step3_index.py` if you only touched `VectorIndex` code, not the embeddings).

---

## The Streamlit app

```
app/Home.py                  → overview, dataset stats, navigation cards, architecture explainer
app/pages/1_Reverse_Search.py   → text box + example-query chips → CLIP text→image search,
                                   optional gender filter, adjustable result count
app/pages/2_Recommendations.py  → pick a product (by subCategory, or "🎲 Surprise me") →
                                   complementary items grouped by category with visual-sim scores
app/pages/3_Unique_Catalog.py   → live similarity-threshold slider → re-clusters in real time,
                                   shows reduction %, purity %, and example duplicate groups
app/pages/4_Dataset_Browser.py  → filter the indexed catalog by category / gender / usage / colour /
                                   name search
```

Everything heavy — the FAISS index, the near-duplicate catalog builder, the CLIP model itself — is wired up in `app/core.py` behind Streamlit's `@st.cache_resource`, so it's built once per server process and page switches are instant. The CLIP model specifically is loaded **lazily**: only opening Reverse Search triggers it, so the other three pages never pay that cost.

---

## How each task works

### Task 1 — Smart Recommendation Engine (`product_intel/recommend.py`)

This dataset has no purchase/transaction logs, so "frequently bought together" is *derived*, not mined, via a 3-layer hybrid:

1. **Layer A — Category Compatibility Graph.** A small, hand-curated graph at `subCategory` granularity (`Shoes → Socks, Watches, Bags, Belts, Eyewear`, etc.), grounded in this dataset's real category vocabulary. Categories are also grouped into outfit "slots" (Footwear, Topwear, Bottomwear, Bags, Accessories) for the graph visualization.
2. **Layer B — Metadata-constrained filtering.** Within each complementary category, candidates are filtered by matching `gender` and `usage` to the query product — with a relaxation cascade (`gender+usage` → `gender only` → `category only`) so a category never comes back empty just because the filter was too strict.
3. **Layer C — CLIP re-ranking.** Within the already-correct-category-and-context pool, candidates are ranked by image-embedding cosine similarity to the query (reusing the shared `VectorIndex`) — this is what picks the *specific*, visually coordinated sock/watch/bag rather than a random item from the category.

*Layer D (optional GenAI-assisted graph expansion via an LLM, matched back to the real category vocabulary with CLIP text-embedding similarity) is specified but intentionally left disabled for this pass — the system runs fully on Layers A–C with no API key required.*

### Task 2 — Unique Product Catalog Creation (`product_intel/dedup.py`)

1. Image embeddings are optionally **fused** with CLIP text embeddings of the product title (`0.7 · image + 0.3 · text`, re-normalized) so duplicates confirmed by either modality are caught.
2. Pairwise cosine similarity is computed **within each `articleType` group only** — never across unrelated categories, which keeps compute down and avoids false positives.
3. The similarity **threshold is chosen from a histogram and a sweep table**, not guessed — see the real numbers below for why 0.975 was selected over the spec's initial 0.92–0.97 starting range.
4. Products with similarity above the threshold are connected in a graph; **connected components** (`networkx`) become duplicate groups.
5. Each group is **canonicalized**: the representative image is the one closest to the cluster centroid; the canonical name is the longest/most complete `productDisplayName`; other metadata fields are merged by mode.
6. Validation has no ground-truth labels to check against, so the pipeline self-validates with **intra-cluster purity** — the fraction of each cluster's members sharing the cluster's most common `articleType` + `baseColour`.

### Task 3 — Reverse Product Search (`product_intel/search.py`)

The most directly CLIP-native task — no extra model or index needed. A free-text query is embedded with CLIP's **text** tower and searched against the **same** FAISS index of image embeddings built for Tasks 1 and 2, because both towers share one 512-d space. A correct result here also functions as an end-to-end sanity check of the whole embedding pipeline the other two tasks depend on.

---

## Results from the reference run

These numbers come from the actual reference run documented in `docs/report.md` (3,999 products, stratified by `masterCategory`; full breakdown there).

**Task 1** — query: *"Puma Men's Ballistic Rubber Shoe"* (Sports Shoes, Men/Sports):

| Category | Top pick | Visual similarity |
|---|---|---|
| Socks | Nike Unisex Sports Black Socks | 0.77 |
| Watches | ADIDAS Unisex Analogue Black Watch | 0.74 |
| Bags | Newfeel Marine Blue Backpack | 0.73 |
| Belts | Bulchee Men Brown Leather Belt | 0.74 |
| Eyewear | Park Avenue Men Sunglasses | 0.80 |

The assignment's literal target categories (Socks / Watches / Bags) are all recommended correctly.

**Task 2** — threshold sweep that justified the chosen value:

| threshold | unique products | reduction | dup groups | largest group | purity |
|---|---|---|---|---|---|
| 0.920 | 1,583 | 60.4% | 223 | 228 | 0.75 |
| 0.960 | 3,502 | 12.4% | 176 | 75 | 0.89 |
| **0.975** | **3,872** | **3.2%** | **89** | **6** | **0.89** |
| 0.990 | 3,983 | 0.4% | 14 | 3 | 1.00 |

0.975 was chosen because it sits just past the "chaining knee" — the largest connected component collapses from ~75 members (at 0.96) down to 6, meaning groups above this threshold are genuine near-duplicates rather than whole-category blobs chained together. Headline result: **3,999 raw listings → 3,872 unique products (3.2% reduction)**, 89 duplicate groups, **88.9% intra-cluster purity**.

**Task 3** — query: *"blue casual shirt"*, top result every one of the top 5 is correctly a blue shirt:

| similarity | type | colour | product |
|---|---|---|---|
| 0.292 | Shirts | Blue | ADIDAS Men Blue & White Check Shirt |
| 0.288 | Shirts | Blue | Highlander Men Check Blue Shirt |
| 0.287 | Shirts | Blue | United Colors of Benetton Men Solid Blue |
| 0.286 | Shirts | Blue | Peter England Men Blue Casual Shirt |

See `docs/report.md` for the full write-up, additional example queries, and the architecture diagram; see `report_assets/` for the underlying PNGs (compatibility graph, recommendation grid, similarity histogram, duplicate clusters, search results).

---

## Configuration

All tunable values live in `product_intel/config.py`:

| Setting | Default | Notes |
|---|---|---|
| `MODEL_NAME` | `openai/clip-vit-base-patch32` | 512-d joint image/text space |
| `EMBED_DIM` | `512` | |
| `BATCH_SIZE` | `32` | conservative for a 4GB laptop GPU; raise it on bigger cards |
| `SAMPLE_SIZE` | `4000` | stratified by `masterCategory`; raise once the pipeline is verified end-to-end |
| `SEED` | `42` | for deterministic sampling |
| `IMAGES_DIR` | `kaggle/input/images/images/` | see the [known gotcha](#️-known-gotcha-image-paths-in-the-bundled-cache) above |
| `STYLES_CSV` | `data/raw/styles.csv` | |

The Task 2 default similarity threshold (`0.975`) is set separately in `app/core.py` as `DEFAULT_THRESHOLD`, but is adjustable live in the Unique Catalog page's slider.

---

## Requirements

```
transformers
torch            # install the CUDA build from https://download.pytorch.org/whl/cuXXX for GPU
faiss-cpu
pandas
numpy
scikit-learn
networkx
matplotlib
ipywidgets
tqdm
pillow
pyarrow          # parquet cache for metadata
streamlit        # web UI over the product_intel package
```

Optional, only needed if the GenAI-assisted layers (Task 1 graph expansion, Task 2 LLM canonical naming) are enabled — both are disabled by default and have rule-based fallbacks:
```
google-generativeai
hdbscan
```

---

## Reports & assets

- **`docs/report.md`** — the full write-up: architecture, methodology, and real results for all three tasks.
- **`docs/Product_Intelligence_Report(1).docx`** — the same report exported as a Word document.
- **`docs/product_intelligence_build_spec.md`** — the original build specification this implementation was driven from.
- **`report_assets/`** — the underlying PNGs: compatibility graph, recommendation grid, similarity histogram, duplicate-cluster grids, cluster-size chart, and four reverse-search result screenshots.
- **`notebooks/fashion-product-images-small.ipynb`** — the original exploration notebook.
- **`data/unique_catalog.csv`** — the exported Task 2 deduplicated catalog (one row per unique product, with `duplicate_count` and merged metadata).

---

## Assumptions, tradeoffs, and what's intentionally out of scope

- **Sample size:** 3,999 products, stratified by `masterCategory`, out of the ~19.7k local images available (the full Kaggle dataset has ~44k). A deliberate compute/coverage tradeoff — every category needed for the demo queries is represented; raise `SAMPLE_SIZE` once verified end-to-end if you have the compute.
- **Dedup threshold (0.975)** and **fusion weight (0.7 image / 0.3 title)** were chosen from real sweep/histogram evidence in `docs/report.md`, not guessed constants.
- **GenAI-assisted layers** (Task 1 Layer D category-graph expansion via LLM; Task 2 LLM-merged canonical titles) are specified as optional/toggleable and are **disabled** in this implementation — the core system never depends on an API key being present, and both layers have rule-based fallbacks that are what actually runs.
- **Index choice:** FAISS `IndexFlatIP` (exact search) on L2-normalized vectors. Exact search is fast enough at this scale (a few thousand products) and trivially persisted with `faiss.write_index`; an approximate index (e.g. HNSW) would only be worth the added complexity at a much larger catalog size.
- **No purchase/transaction data exists** in this dataset, which is precisely why Task 1 is a derived rules+metadata+CLIP hybrid rather than a co-purchase model trained on real behavioral logs.
