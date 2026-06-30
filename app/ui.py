"""Reusable UI building blocks and the global stylesheet.

Keeping the look-and-feel in one place means every page renders product cards,
hero banners and metric strips identically. Pages call :func:`inject_css` once
at the top, then compose with :func:`hero`, :func:`product_card`,
:func:`product_grid` and :func:`score_badge`.
"""
from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

PALETTE = {
    "accent": "#7c6cff",
    "accent2": "#22d3ee",
    "good": "#34d399",
    "warn": "#fbbf24",
    "muted": "#8b90a0",
    "card": "#171a23",
    "line": "#262b36",
}

_CSS = """
<style>
:root { --accent:#7c6cff; --accent2:#22d3ee; --card:#171a23; --line:#262b36; }

/* tighten the default page padding a touch */
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }

/* ---------- hero banner ---------- */
.pi-hero {
  border-radius: 18px; padding: 26px 30px; margin-bottom: 22px;
  background: radial-gradient(120% 140% at 0% 0%, rgba(124,108,255,.30), transparent 60%),
              radial-gradient(120% 140% at 100% 0%, rgba(34,211,238,.18), transparent 55%),
              #14161f;
  border: 1px solid var(--line);
}
.pi-hero h1 { font-size: 2.0rem; margin: 0 0 6px 0; letter-spacing:-.5px; }
.pi-hero p  { color:#aeb3c2; margin:0; font-size:1.02rem; max-width: 760px; }
.pi-eyebrow {
  display:inline-block; font-size:.74rem; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; color:var(--accent2);
  background:rgba(34,211,238,.10); border:1px solid rgba(34,211,238,.25);
  padding:3px 10px; border-radius:999px; margin-bottom:12px;
}

/* ---------- product card ---------- */
.pi-card {
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  overflow:hidden; transition:transform .15s ease, border-color .15s ease, box-shadow .15s ease;
  height:100%;
}
.pi-card:hover { transform:translateY(-3px); border-color:rgba(124,108,255,.55);
  box-shadow:0 10px 30px -12px rgba(124,108,255,.55); }
.pi-card .pi-imgwrap {
  aspect-ratio:1/1; background:#fff; display:flex; align-items:center; justify-content:center;
}
.pi-card .pi-imgwrap img { width:100%; height:100%; object-fit:contain; }
.pi-card .pi-body { padding:10px 12px 12px; }
.pi-card .pi-title { font-size:.84rem; font-weight:600; line-height:1.25;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;
  min-height:2.1em; }
.pi-card .pi-meta { font-size:.72rem; color:var(--muted, #8b90a0); margin-top:4px; }

/* ---------- badges / chips ---------- */
.pi-badge { position:relative; }
.pi-score {
  display:inline-block; font-size:.72rem; font-weight:700; color:#0e1117;
  background:linear-gradient(90deg,var(--accent),var(--accent2));
  padding:2px 9px; border-radius:999px;
}
.pi-chip {
  display:inline-block; font-size:.70rem; color:#c8ccda;
  background:#1f2330; border:1px solid var(--line); border-radius:999px;
  padding:2px 9px; margin:2px 4px 2px 0;
}
.pi-cat {
  font-size:.78rem; font-weight:700; letter-spacing:.04em; text-transform:uppercase;
  color:var(--accent);
}

/* ---------- reason / callout ---------- */
.pi-reason { font-size:.82rem; color:#aeb3c2; background:#13151d;
  border-left:3px solid var(--accent); border-radius:0 8px 8px 0;
  padding:8px 12px; margin:6px 0 14px; }

/* nav cards on home */
.pi-nav { display:block; background:var(--card); border:1px solid var(--line);
  border-radius:14px; padding:18px 18px; height:100%; text-decoration:none !important; }
.pi-nav:hover { border-color:rgba(124,108,255,.55); }
.pi-nav .ic { font-size:1.6rem; }
.pi-nav .t  { font-weight:700; color:#e7e9ee; margin-top:6px; }
.pi-nav .d  { font-size:.84rem; color:#9aa0b0; margin-top:4px; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


@lru_cache(maxsize=4096)
def _img_data_uri(path: str) -> str:
    """Inline a (small) catalog JPEG as a data URI so it renders inside our
    HTML cards. Cached because the same image recurs across pages."""
    try:
        raw = Path(path).read_bytes()
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    except Exception:
        # 1x1 transparent pixel fallback
        return ("data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALA"
                "AAAAABAAEAAAIBRAA7")


def hero(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    eye = f'<span class="pi-eyebrow">{eyebrow}</span><br>' if eyebrow else ""
    st.markdown(
        f'<div class="pi-hero">{eye}<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def _esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def product_card_html(row, *, badge: str | None = None,
                      caption: str | None = None) -> str:
    """HTML for a single product card. ``row`` is a dict/Series with at least
    image_path, productDisplayName, articleType, baseColour."""
    title = _esc(row.get("productDisplayName", "") or row.get("canonical_name", ""))
    meta = f"{_esc(row.get('articleType',''))} · {_esc(row.get('baseColour',''))}"
    badge_html = f'<span class="pi-score">{_esc(badge)}</span>' if badge else ""
    cap = f'<div class="pi-meta">{_esc(caption)}</div>' if caption else ""
    return (
        '<div class="pi-card">'
        f'<div class="pi-imgwrap"><img src="{_img_data_uri(row["image_path"])}"></div>'
        '<div class="pi-body">'
        f'<div class="pi-title">{title or "&nbsp;"}</div>'
        f'<div class="pi-meta">{meta} {badge_html}</div>'
        f'{cap}'
        '</div></div>'
    )


def product_grid(rows, *, ncols: int = 4, badges=None, captions=None) -> None:
    """Render a responsive grid of product cards.

    ``rows`` is a list of dict/Series. ``badges`` / ``captions`` are optional
    parallel lists.
    """
    rows = list(rows)
    if not rows:
        st.info("No products to show.")
        return
    for start in range(0, len(rows), ncols):
        cols = st.columns(ncols, gap="medium")
        for off, col in enumerate(cols):
            i = start + off
            if i >= len(rows):
                continue
            badge = badges[i] if badges is not None else None
            cap = captions[i] if captions is not None else None
            col.markdown(
                product_card_html(rows[i], badge=badge, caption=cap),
                unsafe_allow_html=True,
            )


def metric_row(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)
