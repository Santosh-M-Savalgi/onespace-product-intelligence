# 🛍️ Product Intelligence

A fashion-catalog intelligence system built on a **single CLIP embedding space**,
exposed through a polished **Streamlit web app**. One shared FAISS index powers
three query patterns:

| Task | What it does |
|------|--------------|
| 🔎 **Reverse Search** | Free-text → product images (CLIP text→image) |
| 🧩 **Recommendations** | Complementary products (rules + metadata filter + CLIP re-rank) |
| 🗂️ **Unique Catalog** | Collapse near-duplicate listings into one canonical row each |

Plus a **Dataset Browser** to explore the indexed catalog.

---

## Quick start

```bash
pip install -r requirements.txt

# Windows
run_app.bat
#  or, any platform:
python -m streamlit run app/Home.py
```

The app opens at <http://localhost:8501>. It reads the **pre-computed cache** in
`data/` (FAISS index + embeddings + metadata), so it starts in seconds. The CLIP
model only loads the first time you open **Reverse Search**.

> Need to regenerate the cache? Run the pipeline scripts in order:
> `python scripts/step1_data.py` … `step6_search.py`.

---

## Project structure

```
genai boot camp/
├── app/                       # Streamlit web app (the UI layer)
│   ├── Home.py                #   entry point — overview + navigation
│   ├── core.py                #   cached loaders: index, embedder, engines
│   ├── ui.py                  #   reusable components + stylesheet
│   └── pages/                 #   one file per task (multipage app)
│       ├── 1_Reverse_Search.py
│       ├── 2_Recommendations.py
│       ├── 3_Unique_Catalog.py
│       └── 4_Dataset_Browser.py
│
├── product_intel/             # core ML package (UI-agnostic, reused everywhere)
│   ├── config.py              #   paths, model name, sample size
│   ├── data.py                #   load / clean / stratified-sample styles.csv
│   ├── embedder.py            #   CLIPEmbedder — image & text → 512-d space
│   ├── index.py               #   VectorIndex — FAISS IndexFlatIP (cosine)
│   ├── recommend.py           #   Task 1 — recommendation engine
│   ├── dedup.py               #   Task 2 — near-duplicate catalog builder
│   ├── search.py              #   Task 3 — reverse (text→image) search
│   └── viz.py                 #   matplotlib charts (shared)
│
├── scripts/                   # step1…step6 — build the cache / smoke tests
├── data/                      # cache: embeddings.npy, faiss.index, metadata.parquet
├── kaggle/                    # raw Fashion Product Images (small)
├── report_assets/             # PNGs referenced by report.md
├── report.md                  # write-up of the three tasks
├── docs/                      # build spec, exported report, package backup
├── notebooks/                 # original exploration notebook
├── .streamlit/config.toml     # app theme
├── run_app.bat / run_app.sh   # launchers
└── requirements.txt
```

---

## How it works

CLIP (`openai/clip-vit-base-patch32`) maps both product **images** and free
**text** into the same 512-d vector space. Every vector is L2-normalised and
stored in a FAISS `IndexFlatIP`, so an inner-product lookup **is** exact cosine
similarity. Build that index once — every task is just a different query against
it:

- **Reverse Search** — a *text* vector searched against the *image* vectors.
- **Recommendations** — an *image* vector + a metadata/category filter, then CLIP re-rank.
- **Unique Catalog** — the raw vectors pulled back out, fused with title
  embeddings (`0.7·image + 0.3·text`), and clustered by a similarity threshold.

The Streamlit app in `app/` is a thin presentation layer — all intelligence
lives in `product_intel/`, so the same code backs the notebook, the scripts and
the web UI.
