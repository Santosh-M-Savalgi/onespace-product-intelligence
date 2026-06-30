# Product Intelligence System — Advanced Features

**Dataset:** Fashion Product Images (Small) — `styles.csv` + `images/`
**Backbone:** `openai/clip-vit-base-patch32` (single 512-d joint image/text space)
**Sample:** 3,999 products, stratified by `masterCategory`

---

## 1. Architecture Overview — one embedding space, three query patterns

The three features are **not** three separate ML pipelines. They are three
different query patterns against **one shared CLIP embedding space**, indexed once
with FAISS:

```
        styles.csv + images/
                │
        CLIPEmbedder (shared)          image_tower / text_tower → 512-d joint space
                │
        VectorIndex (FAISS, IndexFlatIP on L2-normalized vecs = cosine)
          │           │            │
   Task 1 Recommend   Task 2 Dedup   Task 3 Reverse Search
   "near, different   "near, same    "text vector vs
    category,          category        image vectors"
    same context"      cluster"
```

Because CLIP's image and text encoders are trained to land in the *same* vector
space, a single index built from image embeddings supports category-aware
similarity (Task 1), pure visual duplicate detection (Task 2), and free-text
retrieval (Task 3) with **no extra models**. Every embedding is L2-normalized on
output, so inner-product search (`IndexFlatIP`) *is* exact cosine similarity
everywhere downstream — that one convention is what lets a single index serve all
three tasks.

The core is built once and reused: `CLIPEmbedder` and `VectorIndex` live in
`product_intel/`; embeddings + the index are cached to `data/` so re-runs never
recompute. No task re-implements embedding logic.

---

## 2. Task 1 — Smart Recommendation Engine (complementary products)

The dataset has **no purchase logs**, so "frequently bought together" is *derived*
through a 3-layer hybrid (the layering is the design point):

- **Layer A — Category Compatibility Graph** (curated, explainable): a small
  hand-built graph at `subCategory` granularity, e.g. `Shoes → Socks, Watches,
  Bags, Belts, Eyewear`. Nodes are grouped into outfit slots (Footwear, Topwear,
  Bottomwear, Accessories, Bags). See `report_assets/task1_compatibility_graph.png`.
- **Layer B — Metadata-constrained filtering**: within each complementary
  category, keep only candidates matching the query's `gender` and `usage`, with a
  relaxation cascade (`gender+usage → gender only → category only`) so a category
  never returns empty by accident. This prevents nonsense like a Formal tie for a
  Sports shoe.
- **Layer C — CLIP re-ranking**: among the already-correct-category-and-context
  pool, rank by image-embedding cosine similarity to the query — this picks the
  *visually coordinated* sock/watch/bag rather than a random one. This step uses
  the shared `VectorIndex` from §1.

*(Layer D, GenAI graph expansion, is specified as optional/toggleable and is left
disabled in this pass; the system runs fully on A–C.)*

**Validation — the assignment's literal example.** Query `#1542` *"Puma Men's
Ballistic Rubber Shoe"* (Sports Shoes, Men/Sports):

| Category | Top pick | Visual sim |
|---|---|---|
| Socks | Nike Unisex Sports Black Socks | 0.77 |
| Watches | ADIDAS Unisex Analogue Black Watch | 0.74 |
| Bags | Newfeel Marine Blue Backpack | 0.73 |
| Belts | Bulchee Men Brown Leather Belt | 0.74 |
| Eyewear | Park Avenue Men Sunglasses | 0.80 |

The spec's three target categories (Socks / Watches / Bags) are all recommended ✓.
See `report_assets/task1_recommendation_grid.png`.

---

## 3. Task 2 — Unique Product Catalog Creation

**Embeddings.** Image + title fused as `0.7·image_vec + 0.3·title_vec`, re-normalized,
so duplicates confirmed by either modality are caught. Pairwise cosine similarity
is computed **within each `articleType` group** (385,327 pairs) — never across
unrelated categories, which saves compute and avoids false positives.

**Threshold chosen deliberately, not guessed.** Catalog photography of a single
`articleType` is intrinsically similar, so the distribution is one broad mode with
a thin high-similarity tail (no cleanly separated "duplicate bump") — see
`report_assets/task2_similarity_histogram.png`. A threshold sweep makes the choice
explicit:

| threshold | unique | reduction | dup groups | largest group | purity |
|---|---|---|---|---|---|
| 0.920 | 1,583 | 60.4% | 223 | 228 | 0.75 |
| 0.960 | 3,502 | 12.4% | 176 | 75 | 0.89 |
| **0.975** | **3,872** | **3.2%** | **89** | **6** | **0.89** |
| 0.990 | 3,983 | 0.4% | 14 | 3 | 1.00 |

**0.975** sits just past the chaining knee: the largest connected component
collapses from ~75 (at 0.96) to 6, so groups are genuine near-duplicates rather
than whole-category blobs. Below ~0.96 the graph chains entire categories together
(228-member "group" at 0.92).

**Clustering & canonicalization.** Edges where similarity > threshold →
`networkx` connected components = duplicate groups. Per cluster: representative =
item closest to the centroid; canonical name = longest `productDisplayName`;
metadata merged by mode.

**Headline result:** **3,999 raw listings → 3,872 unique products (3.2% reduction)**,
89 duplicate groups. Example groups (`report_assets/task2_cluster_*.png`): 6×
*Locomotive Men Washed Blue Jeans*, 5× *Ray-Ban Aviator Sunglasses*, 5× *Park
Avenue Men Blue Tie*.

**Self-check (no ground truth exists):** intra-cluster purity — % of members
sharing the cluster's mode `articleType`+`baseColour` — is **88.9%**. The residual
is genuine: e.g. the Ray-Ban group merges near-identical aviators across a couple
of colourways, which is arguably correct deduplication.

---

## 4. Task 3 — Reverse Product Search (CLIP zero-shot text → image)

The most CLIP-native task: no extra logic beyond the shared index. The query is
embedded with the CLIP **text** tower and searched against the **same** image
FAISS index from §1 — both towers share one space, so the text vector retrieves
visually matching products directly.

**Validation — the assignment's literal example.** Query *"blue casual shirt"*,
top-8 — every one of the top 5 is a **Blue Shirt** ✓ (self-check: 5/5 blue, 5/5
shirt-like). See `report_assets/task3_search_blue_casual_shirt.png`.

| sim | type | colour | product |
|---|---|---|---|
| 0.292 | Shirts | Blue | ADIDAS Men Blue & White Check Shirt |
| 0.288 | Shirts | Blue | Highlander Men Check Blue Shirt |
| 0.287 | Shirts | Blue | United Colors of Benetton Men Solid Blue |
| 0.286 | Shirts | Blue | Peter England Men Blue Casual Shirt |

Other queries confirm the text tower generalizes across colour / category / usage:
*"black leather formal shoes"* → black Formal Shoes (sim 0.35); *"women's running
shoes"* → women's Sports Shoes; *"red floral summer dress"* → red/printed Dresses.
This run also functions as an **end-to-end sanity check** of the embedding
pipeline that Tasks 1 and 2 share — sensible text→image retrieval means the joint
space is wired up correctly everywhere.

An inline `ipywidgets` search UI (text box + Search button → matplotlib grid) is
provided in `product_intel.search.build_search_ui` for interactive use in the
notebook; the headless smoke test renders the PNGs above.

---

## 5. Assumptions & Tradeoffs

- **Sample size: 3,999** products, stratified by `masterCategory` so every category
  needed for the demo queries is represented. A deliberate compute/coverage
  tradeoff — the pipeline embeds and indexes the full local image set (~19.7k of
  the 44k images are present locally), and the sample can be raised once verified.
- **Dedup threshold: 0.975**, chosen from the sweep above, not guessed.
- **Fusion weight: 0.7 image / 0.3 title** for Task 2.
- **GenAI-assisted layers** (Task 1 Layer D graph expansion, Task 2 LLM canonical
  naming) are specified as optional/toggleable and are **disabled** here — the core
  system never depends on an API key. Both have rule-based fallbacks that are what
  actually run.
- **Index:** FAISS `IndexFlatIP` (exact) on L2-normalized vectors. Exact search is
  fast at this scale and trivially persisted with `faiss.write_index`.

---

## Reproducing

```bash
pip install -r requirements.txt
python scripts/step1_data.py        # load, clean, stratified-sample → metadata.parquet
python scripts/step2_embed.py       # CLIP image + title embeddings (cached .npy)
python scripts/step3_index.py       # build + save FAISS index
python scripts/step4_recommend.py   # Task 1 smoke test  (Shoe → Socks/Watch/Bag)
python scripts/step5_dedup.py       # Task 2 smoke test  (catalog dedup + purity)
python scripts/step6_search.py      # Task 3 smoke test  ("blue casual shirt")
```
