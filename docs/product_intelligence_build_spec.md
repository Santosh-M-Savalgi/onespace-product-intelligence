# Product Intelligence System — Advanced Features Build Spec
**For:** Claude Code (autonomous implementation)
**Dataset:** [Fashion Product Images (Small)](https://www.kaggle.com/code/sahandakramipour/fashion-product-images-small) — `images/` + `styles.csv`
**Goal:** Extend an existing image-understanding + metadata + vector-search system with three new capabilities — Recommendation Engine, Unique Catalog Builder, Reverse (text→image) Search — using **CLIP as the single multimodal backbone** for all of them.

---

## 0. Architecture Philosophy — Read This First

The three tasks are not three separate ML pipelines. They are **three different query patterns against one shared CLIP embedding space**:

```
                         ┌──────────────────────────┐
                         │   styles.csv + images/    │
                         └────────────┬──────────────┘
                                      │
                         ┌────────────▼──────────────┐
                         │   CLIPEmbedder (shared)   │
                         │  image_tower / text_tower │
                         │   → 512-d joint space     │
                         └────────────┬──────────────┘
                                      │
                         ┌────────────▼──────────────┐
                         │   VectorIndex (FAISS)      │
                         │  image_vecs + metadata df  │
                         └──┬───────┬───────┬─────────┘
                            │       │       │
              ┌─────────────▼┐ ┌────▼────┐ ┌▼─────────────┐
              │ Task 1        │ │ Task 2  │ │ Task 3        │
              │ Recommend     │ │ Dedup   │ │ Reverse       │
              │ "near, but    │ │ "near,  │ │ Search        │
              │ different     │ │ same    │ │ "text vec vs  │
              │ category,     │ │ category│ │ image vecs"   │
              │ same context" │ │ cluster"│ │               │
              └───────────────┘ └─────────┘ └───────────────┘
```

Why this matters for the build: **build the embedding + index layer once, correctly, and reuse it everywhere.** Don't let any task re-implement its own embedding logic — that's the architectural mistake to avoid, and it's also the main "technical implementation" scoring lever.

Because CLIP image and text encoders are trained to land in the *same* vector space, this single index supports category-aware similarity (Task 1), pure visual duplicate detection (Task 2), and free-text retrieval (Task 3) with no extra models. That shared-space property is the core design idea to call out explicitly in the report.

---

## 1. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Embedding model | `openai/clip-vit-base-patch32` via `transformers` | Fast on a single Kaggle GPU/CPU, well documented, 512-d joint space. Swap to `open_clip` `ViT-B-32` (LAION-2B weights) if higher recall is needed later — same interface. |
| Vector index | FAISS (`IndexFlatIP` on L2-normalized vectors = cosine similarity) | In-memory, zero infra, fast enough for a few thousand items, trivial to persist with `faiss.write_index`. |
| Optional vector store swap | ChromaDB | Drop-in alternative behind the same `VectorIndex` interface — useful if you want parity with the ChromaDB setup already used in the AAA project. Not required for this notebook. |
| Clustering (Task 2) | `networkx` connected components over a similarity-threshold graph (primary, explainable) + optional `HDBSCAN` (no fixed k, auto-flags true singletons as noise) | Threshold graph is the easiest to defend in the report; HDBSCAN is the "technical depth" upgrade. |
| Optional GenAI assist | Gemini (e.g. `gemini-2.5-flash-lite`, consistent with the AAA project's model choices) | Two narrow, optional uses — see Task 1 §4 and Task 2 §4. Everything must still work with these disabled; they're enhancements, not dependencies. |
| UI | `ipywidgets` inside the notebook (default) | Self-contained, renders inline, works offline in Kaggle/Jupyter without a public URL. |
| Viz | `matplotlib` for image grids, `networkx`+`matplotlib` for the compatibility graph | Keep it dependency-light. |

Install list: `transformers torch faiss-cpu pandas numpy scikit-learn networkx matplotlib ipywidgets tqdm pillow` (+ `hdbscan` if used, + `google-generativeai` only if the optional GenAI steps are enabled).

---

## 2. Dataset Handling

Columns in `styles.csv`: `id, gender, masterCategory, subCategory, articleType, baseColour, season, year, usage, productDisplayName`.

Known gotchas to handle defensively:
- A few rows have malformed columns (stray commas in `productDisplayName`) → load with `pd.read_csv(path, on_bad_lines='skip')`.
- `styles.csv` references some `id`s with no matching file in `images/`, and vice versa → after loading, filter to rows where `images/{id}.jpg` actually exists.
- `usage`/`season`/`baseColour` have missing values → fill with `"Unknown"` rather than dropping rows, since Task 1's metadata filters key off these.

**Sampling:** Don't embed all ~44k images on first pass. Take a **stratified sample by `masterCategory`** (e.g. 3,000–5,000 rows) so every category/usage combination needed for the demo queries is represented, embed that subset, and cache embeddings to disk (`embeddings.npy` + `metadata.parquet`) so later notebook runs don't recompute. Document the sample size and rationale in the report — this is a deliberate compute/coverage tradeoff, not a shortcut to hide.

---

## 3. Shared Core Module (build this first, used by all three tasks)

### `CLIPEmbedder`
```
class CLIPEmbedder:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=...): ...
    def embed_images(self, pil_images: list[Image]) -> np.ndarray:  # (N, 512), L2-normalized
    def embed_texts(self, texts: list[str]) -> np.ndarray:          # (N, 512), L2-normalized
```
- Load model + processor once, keep on GPU if available.
- Batch (e.g. batch_size=64), wrap forward pass in `torch.no_grad()`.
- **Always L2-normalize** embeddings on output, so cosine similarity = dot product everywhere downstream — this single convention is what lets FAISS `IndexFlatIP` double as cosine search.

### `VectorIndex`
```
class VectorIndex:
    def __init__(self, dim=512): ...
    def build(self, vectors: np.ndarray, metadata_df: pd.DataFrame): ...
    def search(self, query_vec: np.ndarray, k=10, filter_fn=None) -> pd.DataFrame:
    def save(self, path) / load(self, path): ...
```
- `filter_fn` is important for Task 1 (filtering by category/usage/gender *before or after* the vector search — implement as post-filter + re-rank by score, since FAISS itself won't filter).

Build the index once from the sampled image embeddings; both Task 1 and Task 2 query it directly, Task 3 queries it with text vectors instead of image vectors.

---

## 4. Task 1 — Smart Recommendation Engine (complementary products)

**This dataset has no purchase/transaction logs**, so "frequently bought together" must be derived, not mined. Build it as a 3-layer hybrid system (this layering is the main creativity point — call it out explicitly in the report):

### Layer A — Category Compatibility Graph (curated, explainable)
Don't build this at the 143-value `articleType` granularity — too sparse. Build it at the `subCategory` level (~45 unique values), grouped first into outfit "slots": Topwear, Bottomwear, Footwear, Accessories, Bags, Watches, Personal Care, etc.

Define a small hand-curated dict of slot/category → complementary categories, e.g.:
```python
COMPATIBILITY_GRAPH = {
    "Shoes":      ["Socks", "Watches", "Bags", "Sports Equipment"],
    "Topwear":    ["Bottomwear", "Belts", "Watches", "Bags"],
    "Bottomwear": ["Topwear", "Belts", "Shoes"],
    ...
}
```
This is a small graph (nodes = categories, edges = "commonly used together"). Visualizing this graph with `networkx` *is* the "explanation of how recommendations are generated" deliverable for the rule layer.

### Layer B — Metadata-constrained candidate filtering
Within the complementary categories from Layer A, filter candidates by matching the input product's `gender`, `usage` (Casual/Sports/Formal/...), and roughly `season` — this prevents nonsense like recommending a Formal tie for a Sports shoe.

### Layer C — CLIP re-ranking within the filtered pool
Among the filtered candidates (already correct *category* and *context*), rank by CLIP image-embedding cosine similarity to the query product. This is what selects *which* specific Socks/Watch/Bag to show — visually/stylistically coordinated ones — rather than a random item from the category. This is the step that actually uses the shared embedding index from §3.

### Layer D (optional, GenAI-assisted graph expansion)
For an `articleType`/`subCategory` not covered in the hand-curated graph, prompt an LLM: *"List 3–5 product categories typically purchased together with {category}."* Map the LLM's free-text suggestions back onto the dataset's actual category vocabulary using CLIP **text-tower** similarity (embed the LLM's suggested terms and the dataset's category names, match by nearest cosine similarity) — this keeps the matching grounded in the same embedding space rather than trusting free text directly. Make this layer optional/toggleable; the system must degrade gracefully to Layers A–C if disabled.

### Output contract
```python
recommend(product_id, k_per_category=2) -> {
    "query_product": {...},
    "recommendations": [
        {"category": "Socks", "items": [{...}, {...}], "reason": "..."},
        ...
    ]
}
```

### Visualization deliverable
Image grid: query product on the left, recommended products grouped by category on the right, each tile labeled with category + similarity score. Plus the compatibility graph diagram from Layer A.

### Validation
Run the exact example from the prompt (Running Shoe → Socks / Watch / Bag-type item) as a built-in smoke test cell.

---

## 5. Task 2 — Unique Product Catalog Creation

### Step 1 — Similarity graph
Using the cached image embeddings (optionally fused with CLIP text embeddings of `productDisplayName` — e.g. `0.7*image_vec + 0.3*text_vec`, then re-normalize — to catch duplicates that are visually similar but only confirmed by title, or vice versa), compute pairwise cosine similarity within each `articleType` group (don't compare across unrelated categories — saves compute and avoids false positives).

### Step 2 — Pick a threshold deliberately, don't guess
Plot a histogram of pairwise similarity scores first. Near-duplicate pairs should show up as a distinct high-similarity bump separate from the bulk distribution. Pick the threshold (commonly 0.92–0.97 for this kind of catalog photography) from that histogram, and show the histogram in the report as justification — this is a concrete technical-rigor point worth making explicit.

### Step 3 — Cluster
Build a graph: edge between products i,j if similarity > threshold. Connected components (`networkx.connected_components` or `scipy.sparse.csgraph.connected_components`) = duplicate groups. *(Optional upgrade: HDBSCAN on the embedding space directly — naturally separates true one-off products as "noise" instead of forcing every point into a cluster.)*

### Step 4 — Canonicalize each cluster
- **Representative image:** the item closest to the cluster's centroid embedding.
- **Canonical name:** default = longest/most complete `productDisplayName` in the cluster. *(Optional GenAI assist: feed all duplicate titles in a cluster to an LLM and ask for one clean merged name — directly mirrors the "Blue Shirt A/B/C → Blue Shirt" example. Must fall back to the default rule if the LLM step is disabled.)*
- Merge metadata (most common `baseColour`, `usage`, etc. across the cluster).

### Step 5 — Emit the catalog
Output a deduplicated dataframe/CSV: one row per cluster, with representative image path, canonical name, merged metadata, and `duplicate_count`. Headline stat for the report: *"N raw listings → M unique products (X% reduction)."*

### Validation (no ground-truth labels exist, so self-check)
For each cluster, compute **intra-cluster category purity**: % of members sharing the same `articleType` + `baseColour` as the cluster's mode. Should be ~100% for a correctly-tuned threshold — report this number.

### Visualization deliverable
3–5 example clusters shown as image grids (all near-duplicates in the cluster + the chosen canonical representative highlighted), plus a bar chart of cluster-size distribution, plus the histogram from Step 2.

---

## 6. Task 3 — Reverse Product Search (CLIP zero-shot text→image)

This is the most directly CLIP-native task — no extra logic needed beyond the shared index from §3:

1. `query_vec = CLIPEmbedder.embed_texts([user_query])`
2. `results = VectorIndex.search(query_vec, k=10)` — same FAISS index built from image embeddings in §3, no separate index needed.
3. Sort by cosine similarity, return top-K with product image + metadata + score.

### UI
`ipywidgets.Text()` for query input + `ipywidgets.Button()` "Search" + an `Output()` widget that renders a matplotlib image grid of results on click. Keep it inline/offline-friendly for Kaggle. *(Optional: a `gradio.Interface` cell as a bonus polished alternative — works in Kaggle via the public share link, but isn't required.)*

### Validation
Run the example from the prompt ("blue casual shirt" → top results should be blue shirts) as a built-in smoke test. This also functions as an end-to-end sanity check of the whole embedding pipeline used by Tasks 1 and 2 — note that connection explicitly in the report.

---

## 7. Visualization Requirements (consolidated)

All three tasks need a visualization deliverable per the assignment. Use one shared helper:
```python
def show_image_grid(items: list[dict], title: str, labels: list[str] = None): ...
```
reused by:
- Task 1: query + recommendations grid, compatibility graph diagram
- Task 2: duplicate cluster grids, similarity histogram, cluster-size bar chart, reduction-stat summary
- Task 3: query text + top-K result grid

---

## 8. Notebook / File Structure

```
product-intelligence-advanced/
├── notebook.ipynb              # primary deliverable — all 3 tasks
│   ├── 0. Setup & installs
│   ├── 1. Dataset loading & cleaning
│   ├── 2. Shared core: CLIPEmbedder + VectorIndex (build once, cache)
│   ├── 3. Task 1 — Recommendation Engine
│   ├── 4. Task 2 — Unique Catalog Creation
│   ├── 5. Task 3 — Reverse Product Search
│   └── 6. Smoke tests against the assignment's example queries
├── report.md                   # short writeup, see §9
├── report_assets/              # PNGs saved from notebook cells, referenced in report.md
├── data/                       # embeddings.npy, metadata.parquet, faiss.index (cache, can be regenerated)
└── requirements.txt
```

---

## 9. Report (`report.md`) Outline

Keep this short per the assignment ("short explanation + screenshots"), one section per task:

1. **Architecture overview** — the shared-embedding-space diagram from §0, one paragraph on why one CLIP index serves all three tasks.
2. **Task 1** — the 3(-4) layer approach, the compatibility graph image, the recommendation grid for the Running Shoe example, similarity scores shown.
3. **Task 2** — the threshold-selection histogram, 2–3 example duplicate clusters with images, the final reduction statistic, the purity self-check number.
4. **Task 3** — the search UI screenshot for "blue casual shirt," the returned results.
5. **Assumptions & tradeoffs** — sample size used, threshold chosen, which optional GenAI layers were enabled/disabled.

---

## 10. Build Order (do these in sequence)

1. Install deps; load and clean `styles.csv`; verify image files exist; take the stratified sample.
2. Implement `CLIPEmbedder`; embed the sampled images, embed `productDisplayName`s; cache both to disk.
3. Implement `VectorIndex` (FAISS); build it from the cached image embeddings; save/load it.
4. Implement Task 1: compatibility graph dict → metadata filter → CLIP re-rank → output contract → visualization. Run the Running Shoe smoke test.
5. Implement Task 2: per-category pairwise similarity → histogram → threshold → connected components → canonicalization → catalog export → purity check → visualization.
6. Implement Task 3: text embed → FAISS search → ipywidgets UI → visualization. Run the "blue casual shirt" smoke test.
7. (Optional) wire in the two GenAI-assisted layers (Task 1 §4, Task 2 Step 4) behind a feature flag, with graceful fallback when disabled.
8. Save all figures to `report_assets/`; write `report.md` from the outline in §9.
9. Zip `notebook.ipynb` + `report.md` (or exported PDF) + `report_assets/` into the final submission archive.

---

## 11. Judging Criteria Alignment

| Criterion | Where it's earned |
|---|---|
| Correctness (40%) | Smoke tests in §4/§6 passing against the assignment's literal examples; purity check in §5 step 5; end-to-end run with no errors on a clean kernel restart. |
| Creativity (10%) | The layered hybrid recommender (rules + metadata filter + CLIP rerank + optional GenAI graph expansion); LLM-assisted canonical naming; the explicit "one embedding space, three query patterns" architecture. |
| Technical Implementation (20%) | Shared, cached, reusable `CLIPEmbedder`/`VectorIndex` instead of per-task reimplementation; deliberate (histogrammed) threshold choice instead of a guessed constant; defensive dataset handling; FAISS persistence. |

---

## 12. Defaults to Adjust If Needed

- Sample size: start at 4,000 products; raise it once the pipeline is verified end-to-end if compute allows.
- Similarity threshold for Task 2: start the histogram-based tuning around 0.93, adjust per the actual observed distribution on this dataset.
- GenAI-assisted layers (Task 1 §4, Task 2 Step 4): treat as optional/toggleable from the start so the core system never depends on an API key being present.
