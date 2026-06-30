"""Task 3 — Reverse Product Search (CLIP zero-shot text -> image), §6.

The most CLIP-native task: there is no extra model or index. A free-text query
is embedded with the CLIP *text* tower and searched against the *same* image
VectorIndex built in §3 — because both towers share one 512-d space, the text
vector retrieves visually matching products directly. This doubles as the
end-to-end sanity check of the embedding pipeline that Tasks 1 and 2 also use.
"""
from __future__ import annotations

import pandas as pd

from .embedder import CLIPEmbedder
from .index import VectorIndex


class ReverseSearch:
    def __init__(self, index: VectorIndex, embedder: CLIPEmbedder | None = None):
        self.index = index
        self.embedder = embedder or CLIPEmbedder()

    def search(self, query: str, k: int = 10, filter_fn=None) -> pd.DataFrame:
        """Top-k image products for a free-text query, with cosine ``score``."""
        query_vec = self.embedder.embed_texts([query])
        return self.index.search(query_vec, k=k, filter_fn=filter_fn)


def build_search_ui(reverse_search: ReverseSearch, k: int = 8):
    """Inline, offline-friendly Kaggle/Jupyter UI: a text box + Search button that
    renders a matplotlib result grid into an Output widget (§6)."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import clear_output

    from . import viz

    query_box = widgets.Text(
        value="blue casual shirt",
        placeholder="describe a product, e.g. 'red floral summer dress'",
        description="Query:", layout=widgets.Layout(width="60%"))
    search_btn = widgets.Button(description="Search", button_style="primary",
                                icon="search")
    out = widgets.Output()

    def run(_=None):
        with out:
            clear_output(wait=True)
            q = query_box.value.strip()
            if not q:
                print("Type a query first."); return
            res = reverse_search.search(q, k=k)
            labels = [f"{r['articleType']} · {r['baseColour']}\n{r['score']:.2f}"
                      for _, r in res.iterrows()]
            viz.show_image_grid(res.to_dict("records"), f'Reverse search: "{q}"',
                                labels=labels, ncols=4)
            plt.show()

    search_btn.on_click(run)
    query_box.on_submit(run)  # Enter key
    run()  # render once on load
    return widgets.VBox([widgets.HBox([query_box, search_btn]), out])
