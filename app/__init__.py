"""Streamlit front-end for the Product Intelligence System.

A thin UI layer over the ``product_intel`` package — it loads the cached FAISS
index, image/text embeddings and metadata, and exposes the three tasks
(Reverse Search, Recommendations, Unique Catalog) plus a dataset browser.
"""
