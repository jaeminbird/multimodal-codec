# API facts for the codec (verified 2026-12-01)

Sources: platform.claude.com/docs/en/build-with-claude/vision.md, the bundled Claude API skill (model table cached 2026-10-06), aistudio.google.com/docs (video-understanding, tokens, image-understanding, media-resolution, models). Gemini pricing is in `costs-and-baselines.md`.

## Claude

**Image tokens:** `ceil(width / 28) * ceil(height / 28)` visual tokens per image (one token per 28x28 patch).

| Tier | Models | Max long edge | Max visual tokens per image |
|---|---|---|---|
| High-resolution | Claude 4.7 and later (all current 5.x models) | 2,576 px | 4,784 |
| Standard | Older models | 1,568 px | 1,568 |

- Larger images are downscaled to fit, preserving aspect ratio (caps the cost). Set `"oversized_image": "error"` via the image block's `transformations` field to get an error instead.
- Hard limit 8000x8000 px. Formats: JPEG, PNG, GIF (first frame only), WebP.
- Up to 600 images per API request (100 for 200k-context models). **More than 20 images in one request applies a stricter per-image limit**: keep every dimension at or below 3,000 px.
- 10 MB per image (base64), 128 MB per request.
- Images before text work best; label multiple images ("Image 1:", ...).
- Examples: 1000x1000 = 1,296 tokens; 1920x1080 = 2,691 tokens on high-res models.

**Models and prices** (per 1M tokens, input / output):

| Model ID | Input | Output | Notes |
|---|---|---|---|
| `claude-haiku-5-5` | $0.10 | $0.50 | Prompts up to 100K tokens; $0.50 / $2.50 beyond. Thinking on by default, effort default `medium`. |
| `claude-sonnet-5-5` | $2.00 | $10.00 | Thinking can't be disabled (`between_tools` turns it off at effort `high` or below). |
| `claude-opus-5-5` | $4.00 | $20.00 | Thinking can't be disabled; effort default `medium`. |

- Message Batches: 50% off all tokens, up to 100,000 requests or 256 MB per batch, most finish within 1 hour. Python: `client.messages.batches.create(requests=[Request(custom_id=..., params=MessageCreateParamsNonStreaming(...))])`, poll `.retrieve(id).processing_status == "ended"`, read `.results(id)` keyed by `custom_id`.
- Token counting: `client.messages.count_tokens(model=..., messages=[...]).input_tokens` (model-specific; images supported).
- No assistant prefill on current models; use structured outputs (`output_config={"format": ...}`) or instructions to constrain the answer.

## Gemini (google-genai, interactions API)

- Call style: `client.interactions.create(model=..., input=[{"type": "video" | "image" | "text", ...}])`; output via `interaction.output_text`; usage via `interaction.usage.total_input_tokens` / `total_output_tokens` / `total_thought_tokens` / `total_tool_use_tokens`.
- Video upload: `client.files.upload(file=path)`, poll `client.files.get(name=...)` until `state.name == "ACTIVE"`, then `{"type": "video", "uri": f.uri, "mime_type": f.mime_type}`. Inline base64 for requests under about 20 MB.
- Static video processing: `"processing": {"type": "static", "fps": 0 < fps <= 24, "start_offset": "Ns", "end_offset": "Ns", "content_layers": ["frames", "audio", "transcript"]}`. Default 1 fps, layers `["frames", "audio"]`.
- Tokens for Gemini 4 / 3 models (media-resolution page): video 70 tokens per frame at low / medium (identical for video), 280 at high; audio 25 tokens/s. Images: 280 low, 560 medium, 1,120 high (default), 2,240 ultra_high. Older pages say 66 / 258 per frame and 32/s audio. **Verify with `interaction.usage` on a real request before trusting either.**
- Per-item resolution: `"resolution": "low" | "medium" | "high" | "ultra_high"` on the content item (documented for images; on video parts it is an undocumented inference).
- **Agentic video mode** (`"processing": "agentic"`): the model extracts frames on demand; "up to 88% more token-efficient" on long content; a 60 s video typically costs 1,500 to 3,000 tokens. Supported on gemini-4 Carbon/Argon/Neon/Hydrogen, 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite. **This is the strongest native baseline: a model-driven token saver. The codec must be compared against it, not only against static 1 fps.**
- Model IDs: `gemini-4-hydrogen` (docs default, efficient), `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` (cheapest, supports agentic video), `gemini-3.1-flash-lite`.
