"""Shared HTML preview renderer for clustering and kNN similarity experiments."""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from string import Template

DEFAULT_TEMPLATE_PATH = Path("src/meme_organizer/resources/templates/group_preview.html")
DEFAULT_SILVER_DIR = Path("data/silver")


@dataclass(frozen=True)
class PreviewItem:
    """Single media card in a preview group."""

    filename: str
    meta: str


@dataclass(frozen=True)
class PreviewGroup:
    """Named group of media cards."""

    title: str
    items: list[PreviewItem]


class GroupPreviewRenderer:
    """Renders PreviewGroup lists into HTML using a resource template."""

    def __init__(
        self,
        template_path: Path = DEFAULT_TEMPLATE_PATH,
        silver_dir: Path = DEFAULT_SILVER_DIR,
    ) -> None:
        self._template_path = template_path
        self._silver_abs = silver_dir.resolve()

    def render(self, title: str, groups: list[PreviewGroup]) -> str:
        """Render groups into a complete HTML document."""
        template = Template(self._template_path.read_text(encoding="utf-8"))
        sections = "\n".join(self._render_group(g) for g in groups) if groups else "<p>No groups found.</p>"
        return template.safe_substitute(title=html.escape(title), sections=sections)

    def _render_group(self, group: PreviewGroup) -> str:
        cards = "".join(self._render_card(item) for item in group.items)
        return f"<h3>{html.escape(group.title)}</h3><div class='grid'>{cards}</div>"

    def _render_card(self, item: PreviewItem) -> str:
        src = f"file://{self._silver_abs / item.filename}"
        esc = html.escape(item.filename)
        if item.filename.lower().endswith((".mp4", ".webm", ".mov")):
            media = f'<video src="{src}" controls muted preload="metadata"></video>'
        else:
            media = f'<img src="{src}" alt="{esc}" loading="lazy">'
        return f'<div class="card">{media}<div class="meta">{esc}<br>{html.escape(item.meta)}</div></div>'
