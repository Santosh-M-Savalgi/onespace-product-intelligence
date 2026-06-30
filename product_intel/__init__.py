"""Product Intelligence System — shared CLIP-backed core + three query patterns.

One CLIP embedding space, one FAISS index, three tasks:
  Task 1 (recommend)  — "near, but different category, same context"
  Task 2 (dedup)      — "near, same category cluster"
  Task 3 (search)     — "text vector vs image vectors"
"""

__version__ = "0.1.0"
