"""CLIPEmbedder — the single multimodal backbone shared by all three tasks (§3).

Loads ``openai/clip-vit-base-patch32`` once and exposes two methods that land
image and text in the *same* 512-d space. Both always return L2-normalized
vectors, so cosine similarity == dot product everywhere downstream (this is the
single convention that lets FAISS ``IndexFlatIP`` double as cosine search).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageFile
from transformers import CLIPModel, CLIPProcessor

from . import config

# Some catalog JPEGs are slightly truncated; let PIL load them anyway.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)


def _pooled(out) -> torch.Tensor:
    """Extract the projected 512-d joint-space vector.

    transformers 5.x returns a BaseModelOutputWithPooling from
    get_image_features / get_text_features (pooler_output is the projected
    embedding); older versions returned the tensor directly.
    """
    return out.pooler_output if hasattr(out, "pooler_output") else out


def load_image(path: str | Path) -> Image.Image:
    """Open an image as RGB (robust to truncated / palette / grayscale files)."""
    return Image.open(path).convert("RGB")


class CLIPEmbedder:
    def __init__(self,
                 model_name: str = config.MODEL_NAME,
                 device: str | None = None,
                 batch_size: int = config.BATCH_SIZE):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        print(f"[clip] loaded {model_name} on {self.device} "
              f"(batch_size={self.batch_size})")

    # --- core embedding API (§3) -------------------------------------------
    @torch.no_grad()
    def embed_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        """(N, 512) L2-normalized image embeddings."""
        out = []
        for i in range(0, len(pil_images), self.batch_size):
            batch = pil_images[i:i + self.batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = _pooled(self.model.get_image_features(**inputs))
            out.append(_l2_normalize(feats).cpu())
        if not out:
            return np.zeros((0, config.EMBED_DIM), dtype="float32")
        return torch.cat(out).numpy().astype("float32")

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """(N, 512) L2-normalized text embeddings (same space as images)."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i:i + self.batch_size])
            inputs = self.processor(text=batch, return_tensors="pt",
                                    padding=True, truncation=True).to(self.device)
            feats = _pooled(self.model.get_text_features(**inputs))
            out.append(_l2_normalize(feats).cpu())
        if not out:
            return np.zeros((0, config.EMBED_DIM), dtype="float32")
        return torch.cat(out).numpy().astype("float32")

    # --- convenience: stream image files in batches (low memory) -----------
    @torch.no_grad()
    def embed_image_paths(self, paths: Iterable[str | Path],
                          show_progress: bool = True) -> np.ndarray:
        """Open + embed image files batch-by-batch so we never hold all PILs."""
        paths = list(paths)
        out = []
        rng = range(0, len(paths), self.batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                rng = tqdm(rng, desc="embed images", unit="batch")
            except Exception:
                pass
        for i in rng:
            batch_paths = paths[i:i + self.batch_size]
            imgs = [load_image(p) for p in batch_paths]
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            feats = _pooled(self.model.get_image_features(**inputs))
            out.append(_l2_normalize(feats).cpu())
            for im in imgs:
                im.close()
        if not out:
            return np.zeros((0, config.EMBED_DIM), dtype="float32")
        return torch.cat(out).numpy().astype("float32")
