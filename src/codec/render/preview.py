"""A standalone HTML page showing exactly what a model receives at a budget, and what was dropped."""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

from codec.container import ImageLoader
from codec.elements import Manifest
from codec.imaging import jpeg_base64, resize_to_max_side
from codec.rank import RankRules
from codec.render.claude import claude_element_cost, plan_claude
from codec.render.common import analysis_frame_size, element_label

PREVIEW_RULES: dict[str, RankRules | None] = {
    "default": None,
    "text_only": RankRules(enabled_kinds=frozenset({"text", "speech"})),
    "visual_only": RankRules(enabled_kinds=frozenset({"keyframe", "patch"})),
}

PAGE_STYLE = """
:root { --ink: #1d1d1f; --muted: #6e6e73; --line: #d2d2d7; --paper: #ffffff; }
@media (prefers-color-scheme: dark) {
  :root { --ink: #f5f5f7; --muted: #a1a1a6; --line: #424245; --paper: #1d1d1f; }
}
body { font-family: system-ui, sans-serif; color: var(--ink); background: var(--paper);
       max-width: 960px; margin: 0 auto; padding: 16px; }
li { margin: 12px 0; padding-bottom: 12px; border-bottom: 1px solid var(--line); }
img { display: block; max-width: 100%; margin-top: 6px; }
.cost, .meta { color: var(--muted); font-size: 0.9em; }
"""


def preview_html(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    *,
    image_max_side: int = 768,
    rules: RankRules | None = None,
    question: str = "",
    options: Sequence[str] = (),
) -> str:
    frame_size = analysis_frame_size(manifest)
    selected = plan_claude(manifest, budget_tokens, image_max_side=image_max_side, rules=rules)
    selected_ids = {element.id for element in selected}
    rows = []
    total = 0
    for element in selected:
        cost = claude_element_cost(element, image_max_side, frame_size)
        total += cost
        image_html = ""
        if element.is_image:
            image = resize_to_max_side(load_image(element.id), image_max_side)
            image_html = f'<img alt="{html.escape(element.id)}" src="data:image/jpeg;base64,{jpeg_base64(image)}">'
        rows.append(
            f"<li>{html.escape(element_label(element, frame_size))} "
            f'<span class="cost">{cost} tokens</span>{image_html}</li>'
        )
    dropped = sorted(
        (e for e in manifest.elements if e.id not in selected_ids),
        key=lambda element: (element.display_time, element.id),
    )
    dropped_rows = [f"<li>{html.escape(element_label(e, frame_size))}</li>" for e in dropped]
    question_html = ""
    if question:
        option_items = "".join(f"<li>{html.escape(option)}</li>" for option in options)
        question_html = f"<h2>Question</h2><p>{html.escape(question)}</p><ul>{option_items}</ul>"
    title = html.escape(str(manifest.source.get("file", "video")))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Preview {title}</title><style>{PAGE_STYLE}</style></head><body>"
        f"<h1>{title}</h1>"
        f"<p class='meta'>Budget {budget_tokens} tokens; selected {len(selected)} of "
        f"{len(manifest.elements)} elements, about {total} content tokens. "
        f"Duration {manifest.duration_s:.0f} s. Failures: "
        f"{html.escape(str(manifest.failures or 'none'))}.</p>"
        f"{question_html}<h2>What the model sees</h2><ol>{''.join(rows)}</ol>"
        f"<h2>Not selected</h2><ul>{''.join(dropped_rows)}</ul></body></html>"
    )


def write_preview(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    out_path: str | Path,
    **options,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(preview_html(manifest, load_image, budget_tokens, **options), encoding="utf-8")
    return out_path
