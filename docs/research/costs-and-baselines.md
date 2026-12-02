# Costs and baselines for the codec evaluation (researched 2026-12-01)

Scope: API prices, limits and request shapes for the headline tier (Claude and Gemini on a 300-question multiple-choice slice), a cost model, and an experiment matrix that fits a $50 budget with a 30% margin (so about $35 planned spend). Companion to `api-facts.md` in this folder.

Legend: **[verified]** read in the linked doc today. **[composed]** code built from documented shapes, not copied from a doc example. **[unverified]** inferred or not stated in the docs; check it in the pilot run before relying on it.

## Summary

- Run Claude through **claude-haiku-5-5 on Message Batches** with thinking off (or effort `low`). Below 100K prompt tokens it costs **$0.05 per million input tokens**, so the token budgets that matter (2K to 32K per question) cost **$0.04 to $0.49 per 300 questions**. The whole Haiku ablation grid comes to about $4.
- **Haiku has a price cliff at 100K prompt tokens.** Above it, every token in the request is billed at 5x ($0.25 per million in a batch). Naive 1 fps frames on a 10-minute video go over that line: 129K tokens at 512x288 and 273K at 768x432. Cap Haiku requests at 100K tokens.
- Claude **cannot take 1 fps on 30-minute videos.** That would be 1,800 images and the limit is 600 per request. Use a fixed frame count, or drop to about 0.33 fps.
- **Sonnet is 20x Haiku.** Spend most of its share on a spot check at the 8K budget, and run 32K on half the slice.
- For Gemini the cheapest model is **gemini-3.1-flash-lite**, not 3.5-flash-lite. It costs $0.25 per million input, or $0.125 in a batch. 3.1-flash-lite **does not support agentic video**. The cheapest model that does is **gemini-3.5-flash-lite** ($0.30 / $2.50).
- The Gemini free tier is a poor fit. Free-tier content is used to improve Google's products, there is no Batch API, and the one published free-tier TPM figure (50K) is smaller than a single 10-minute video at 1 fps (about 42K tokens plus overhead, close to the line) or a 30-minute one (about 126K tokens).
- A **3,000-question Haiku scale run** costs about $1.30 at the 8K budget and about $4.90 at 32K per configuration. That is cheap enough to replace part of the local VLM tier; see [Scale run](#scale-run-on-claude-haiku-5-5).

## 1. Gemini pricing, Batch API and free tier

Source: [aistudio.google.com/docs/pricing](https://aistudio.google.com/docs/pricing) **[verified]**. Prices per 1M tokens. None of these four models has prompt-length pricing tiers. Output prices include thinking tokens.

| Model | Input (text / image / video) | Input (audio) | Output | Batch input | Batch output | Agentic video |
|---|---|---|---|---|---|---|
| `gemini-3.1-flash-lite` | $0.25 | $0.50 | $1.50 | $0.125 (audio $0.25) | $0.75 | No |
| `gemini-3.5-flash-lite` | $0.30 | $0.30 | $2.50 | $0.15 | $1.25 | Yes |
| `gemini-3.8-flash` | $0.75 until 2026-12-31, then $1.50 | same | $3.75, then $7.50 | $0.375, then $0.75 | $1.875, then $3.75 | Yes |
| `gemini-4-hydrogen` | $1.50 | $1.50 | $7.50 | $0.75 | $3.75 | Yes |

Notes:

- **gemini-3.8-flash doubles in price on 2027-01-01.** Run any 3.8-flash work in December.
- Agentic support comes from [video-understanding](https://aistudio.google.com/docs/video-understanding.md) **[verified]**: "Gemini 4 Carbon, Gemini 4 Argon, Gemini 4 Neon, Gemini 4 Hydrogen, 3.8 Flash, 3.6 Flash, and 3.5 Flash Lite". 3.1 Flash-Lite is not on the list.
- **Batch API** ([batch-api.md](https://aistudio.google.com/docs/batch-api.md)) **[verified]**: "50% of the standard cost". The target turnaround is 24 hours, usually faster. Inline batches must stay under 20 MB; JSONL input files can be up to 2 GB. Tier 1 batch-enqueued token limits ([rate-limits](https://aistudio.google.com/docs/rate-limits)) are 10M for the flash-lite models and 3M for 3.8-flash and 4-hydrogen; up to 100 concurrent batches.
- **The Batch API uses the generateContent request shape** (`contents` / `parts`), not the interactions shape. The batch page doesn't mention the interactions API, `processing`, or agentic mode **[unverified whether `processing.fps`, `content_layers` or agentic work in batch]**. Plan agentic runs as standard (non-batch) calls. For frames-only native video in a batch, strip the audio track with `ffmpeg -an` before upload rather than relying on `content_layers`.
- **Free tier**: input and output for all four models are "Free of charge", but batch is not available on the free tier. Free-tier content **is used to improve Google's products** ("Yes"); paid-tier content is not. Benchmark videos are public, so privacy isn't the issue. The issue is that results run on the free tier can't be batched and are rate-limited.
- **Free-tier rate limits** ([rate-limits.md](https://aistudio.google.com/docs/rate-limits.md)) **[verified, incomplete]**: the docs don't list per-model free-tier RPM/TPM/RPD for these four models. They say limits "can be viewed in Google AI Studio" at [aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit). The only free-tier figures on the page are for one model: 200 RPM, 50,000 TPM, 10,000 RPD. If the four models share that 50K TPM, a single 30-minute video at 1 fps (about 126K tokens) can't be sent at all **[unverified for these models; check the console]**.
- **Paid tiers**: Tier 1 needs a linked billing account. It has a $250 spending cap and a $10-per-10-minutes spend-rate limit. Tier 2 requires $100 paid plus 3 days.

**Thinking** ([thinking.md](https://aistudio.google.com/docs/thinking.md)) **[verified]**: set it with `generation_config={"thinking_level": ...}`. Thinking tokens are billed as output.

| Model | Default | Lowest level |
|---|---|---|
| `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite` | `minimal` ("near-off") | `minimal` |
| `gemini-3.8-flash` | `medium` | `low` |
| `gemini-4-hydrogen` | `high` | `low` |

For multiple choice, use `minimal` on flash-lite and `low` elsewhere. Read `total_thought_tokens` to confirm.

### Gemini token rates (a conflict to resolve in the pilot)

| Source | Video frame, low/medium | Video frame, high | Audio | Image |
|---|---|---|---|---|
| [media-resolution.md](https://aistudio.google.com/docs/media-resolution.md) (Gemini 4 and 3) | 70 | 280 | 25/s | 280 low, 560 medium, 1,120 high (default), 2,240 ultra_high |
| [video-understanding.md](https://aistudio.google.com/docs/video-understanding.md) | 66 | 258 | 32/s | n/a |
| [tokens.md](https://aistudio.google.com/docs/tokens.md) | "263 tokens per second" for video (static) | n/a | 32/s | 258 per 768x768 tile |

This model uses 70 / 280 per frame and 25/s audio. **[unverified]** Send one 60-second clip at low and at high resolution and compare against `interaction.usage.total_input_tokens` before the main run. On video, `low` and `medium` are identical (70 tokens).

## 2. Gemini interactions API in Python

Sources: [image-understanding](https://aistudio.google.com/docs/image-understanding), [media-resolution.md](https://aistudio.google.com/docs/media-resolution.md), [video-understanding.md](https://aistudio.google.com/docs/video-understanding.md), [tokens.md](https://aistudio.google.com/docs/tokens.md). The doc fetcher returns code only in short excerpts, so the blocks below are **[composed]** from documented part shapes. Each documented field is noted.

### Multiple images, interleaved text, per-image resolution

Documented: `{"type": "image", "data": <b64>, "mime_type": ...}` and `{"type": "image", "uri": ..., "mime_type": ...}` parts, and `"resolution": "high"` on an individual image item (media-resolution page: per-item setting for Gemini 4 and 3, levels can be mixed in one request). The limit is 3,600 images per request.

```python
import base64
from google import genai

client = genai.Client()

def img(path, resolution="low"):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image", "data": b64, "mime_type": "image/jpeg", "resolution": resolution}

interaction = client.interactions.create(
    model="gemini-3.1-flash-lite",
    input=[
        {"type": "text", "text": "[00:00:12] Keyframe, shot 1:"},
        img("kf_0001.jpg", "medium"),               # 560 tokens
        {"type": "text", "text": "[00:00:31] Changed region (x=640, y=80):"},
        img("patch_0007.jpg", "high"),              # 1,120 tokens
        {"type": "text", "text": "[00:00:30-00:00:41] On-screen text: \"EXIT 14\""},
        {"type": "text", "text": "Question: ... Options: A) ... B) ... C) ... D) ...\nAnswer with one letter."},
    ],
    generation_config={"thinking_level": "minimal"},
)
print(interaction.output_text)
u = interaction.usage
print(u.total_input_tokens, u.total_output_tokens, u.total_thought_tokens, u.total_tokens)
```

Notes:

- Images are charged by resolution level (280 / 560 / 1,120 / 2,240), not by pixel count, on Gemini 3 and 4. The codec's Gemini renderer should budget in those units. Older docs describe 258-token tiles; check which rule the API applies.
- Inline requests have a size limit (the doc says under 100 MB for video inline; images were not stated). Upload large sets with `client.files.upload(file=path)` and pass `{"type": "image", "uri": f.uri, "mime_type": f.mime_type}`.

### Native video (static) and agentic mode

Documented: a video part with `uri` / `mime_type`; `"processing": {"type": "static", "fps": 0.5, "start_offset": "1200s", "end_offset": "1500s"}`, with fps in (0, 24]; `content_layers` from `["frames", "audio", "transcript"]`, default `["frames", "audio"]`; `"processing": "agentic"` with `background=True` for long videos; and `interaction.steps` containing `processing_call` / `processing_result` when agentic processing ran.

```python
import time
from google import genai

client = genai.Client()
f = client.files.upload(file="video.mp4")
while f.state.name != "ACTIVE":
    time.sleep(5)
    f = client.files.get(name=f.name)

question = {"type": "text", "text": "Question: ... A) ... D) ... Answer with one letter."}

# Static baseline, frames only, 1 fps, low resolution (70 tokens/frame)
static = client.interactions.create(
    model="gemini-3.1-flash-lite",
    input=[
        {"type": "video", "uri": f.uri, "mime_type": f.mime_type,
         "processing": {"type": "static", "fps": 1, "content_layers": ["frames"]},
         "resolution": "low"},          # [unverified] resolution key on a video item
        question,
    ],
    generation_config={"thinking_level": "minimal"},
)

# Agentic: the model fetches frames on demand (not on 3.1-flash-lite)
agentic = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=[
        {"type": "video", "uri": f.uri, "mime_type": f.mime_type, "processing": "agentic"},
        question,
    ],
    background=True,
)
# Poll until complete [unverified method; see the interactions API reference:
# https://aistudio.google.com/api-reference/interactions-api/get-interaction-by-id.md]
# then read agentic.usage.total_input_tokens / total_output_tokens /
# total_thought_tokens / total_tool_use_tokens, and check agentic.steps.
```

- The media-resolution page says `media_resolution` and `processing` "are independent: you can set both on the same video input". It shows `resolution` only on images, so the exact key on a video item is **[unverified]**.
- Agentic cost is "up to 88% fewer total tokens than static processing for long-form content", and usage "varies based on content complexity". No per-minute figure is published. (`api-facts.md` quotes 1,500 to 3,000 tokens per 60 s; the doc fetch today didn't find that line, so treat it as **[unverified]**.) Agentic mode adds thought and tool-use tokens, which are billed at the output rate.
- Counting before sending: `client.models.count_tokens(model=..., contents=...)` returns input tokens only (tokens.md).

## 3. Claude: batches, caching, effort

### Message Batches with images

[batch-processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) **[verified]**:

- "Almost any request you can make to the Messages API can be included in a batch. This includes: Vision, ..." Images in a batch follow the normal vision rules. There's no batch-specific downscaling, so frames go in at full size, up to each model's own cap.
- Limits: "100,000 Message requests or 256 MB in size, whichever is reached first". Most batches finish within 1 hour; they expire at 24 hours (expired requests are not billed). Results are kept for 29 days.
- Not allowed in a batch: `stream`, `speed`, `fallbacks`, and `max_tokens: 0`.
- Batch prices: Haiku 5.5 is $0.05 / $0.25 up to 100K prompt tokens and $0.25 / $1.25 above that. Sonnet 5.5 is $1 / $5. Opus 5.5 is half of $4 / $20, so $2 / $10.

**The 256 MB cap matters with base64 frames.** 300 questions x 64 frames x about 60 KB of JPEG (about 80 KB in base64) is about 1.5 GB. That's six or more batches, or one batch if frames are uploaded once to the Files API and sent as `{"type": "image", "source": {"type": "file", "file_id": ...}}`. The vision doc recommends the Files API for many images. It doesn't say explicitly that `file_id` image sources work inside batches **[unverified; smoke-test with a 2-request batch]**. Without that, split the slice into batches of 256 MB or less; splitting costs nothing extra.

[vision](https://platform.claude.com/docs/en/build-with-claude/vision) **[verified]**:

- 600 images per request.
- More than 20 images in a request triggers a stricter per-image limit; keep both dimensions at 3,000 px or less.
- 10 MB per image, 128 MB per request.
- High-resolution tier (Claude 4.7 and later): 2,576 px long edge, 4,784 tokens.
- "Claude works best when images come before text." Images interleaved with text "still perform well". The codec needs interleaved timestamps, so test both orderings once.

### Prompt caching

- **Across different videos: no help.** The cache matches on prefix, and every video's frames differ.
- **When it helps: several questions on the same video.** Video-MME has 3 questions per video. Order the request as instructions, then frames (with `cache_control`), then the question. Per video, cache writes cost 1.25x for 5 minutes or 2x for 1 hour, and reads cost 0.1x of input. Three questions cost 1.25 + 0.1 + 0.1 = 1.45 units instead of 3, which is 52% off the frame tokens.
- **In batches, caching is best-effort.** The doc says hit rates range "from 30 percent to 98 percent", and it suggests the 1-hour cache for batches. The two discounts stack. In practice, a batch without caching (3 x 0.5 = 1.5 units) costs about the same as synchronous calls with caching (1.45 units). Batch plus caching can reach about 0.73 units when the hits land.
- **Not worth it at headline scale.** The Haiku grid is a few dollars. Consider caching for Sonnet runs and the Haiku scale run, and keep one question per request in every case so results stay comparable to published numbers.

### Effort and thinking for multiple choice

From the [effort](https://platform.claude.com/docs/en/build-with-claude/effort) page and the Haiku 5.5 migration notes **[verified]**:

- **claude-haiku-5-5**: thinking is on by default and effort defaults to `medium`. Use `low` for "simple, high-volume requests". `thinking: {"type": "disabled"}` is accepted at effort `high` or below (400 at `xhigh` / `max`). Thinking counts toward `max_tokens`, so don't set it to 1 or 5 with thinking on. Non-default `temperature` / `top_p` / `top_k` return a 400, and so does prefill. Use structured outputs to force a letter.
- **claude-sonnet-5-5**: effort defaults to `high`. `{"type": "disabled"}` returns a 400; use `thinking: {"type": "between_tools"}` at effort `high` or below to answer without thinking first.
- Lowest-cost setting: thinking off with an enum-constrained JSON answer, about 30 output tokens. With adaptive thinking at `low`, assume about 300 output tokens. On Haiku that adds only about $0.02 per 300 questions (see the [sensitivity table](#cost-model)), so run one thinking-on arm. Thinking may help on temporal questions.

```python
import anthropic
client = anthropic.Anthropic()

def request(qid, frames_b64, question):
    content = []
    for ts, b64 in frames_b64:                      # images first, each labelled
        content.append({"type": "text", "text": f"[{ts}]"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
    content.append({"type": "text", "text": question})
    return {
        "custom_id": qid,
        "params": {
            "model": "claude-haiku-5-5",
            "max_tokens": 1024,
            "thinking": {"type": "disabled"},        # Sonnet 5.5: {"type": "between_tools"}
            "output_config": {
                "effort": "low",
                "format": {"type": "json_schema", "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string", "enum": ["A", "B", "C", "D"]}},
                    "required": ["answer"], "additionalProperties": False}},
            },
            "messages": [{"role": "user", "content": content}],
        },
    }

batch = client.messages.batches.create(requests=[request(...) for ...])
# poll client.messages.batches.retrieve(batch.id).processing_status == "ended"
# for r in client.messages.batches.results(batch.id): key by r.custom_id;
#   r.result.message.usage.input_tokens / output_tokens
```

**[composed]** from the skill's batch and structured-output patterns. Check `client.messages.count_tokens` against `usage.input_tokens` on a few requests, as the design doc requires.

## 4. Cost model

Assumptions:

- 300 questions, one per request.
- 400 text tokens of instructions and question per request, plus 6 tokens per frame label.
- 30 output tokens (thinking off).
- Claude on batch pricing.
- Claude tokens from `ceil(w/28) * ceil(h/28)`: 512x288 = 209, 768x432 = 448, 1280x720 = 1,196 tokens per frame. All three are under the 3,000 px many-image limit and the 2,576 px cap.
- Gemini at 70 tokens per frame (low) and 280 (high), audio 25/s. Script: scratchpad `cost.py`, reproducible.

### (a) Claude naive frames, Message Batches, dollars per 300 questions

| Model | Resolution | Frames | L=1 min: tokens/q | $ | L=10: tokens/q | $ | L=30: tokens/q | $ |
|---|---|---|---|---|---|---|---|---|
| haiku-5-5 | 512x288 | 1 fps | 13,300 | 0.20 | 129,400 (over 100K) | **9.72** | over 600 images | n/a |
| haiku-5-5 | 512x288 | 8 | 2,120 | 0.03 | 2,120 | 0.03 | 2,120 | 0.03 |
| haiku-5-5 | 512x288 | 32 | 7,280 | 0.11 | 7,280 | 0.11 | 7,280 | 0.11 |
| haiku-5-5 | 512x288 | 64 | 14,160 | 0.21 | 14,160 | 0.21 | 14,160 | 0.21 |
| haiku-5-5 | 768x432 | 1 fps | 27,640 | 0.42 | 272,800 (over 100K) | **20.47** | over 600 images | n/a |
| haiku-5-5 | 768x432 | 8 | 4,032 | 0.06 | 4,032 | 0.06 | 4,032 | 0.06 |
| haiku-5-5 | 768x432 | 32 | 14,928 | 0.23 | 14,928 | 0.23 | 14,928 | 0.23 |
| haiku-5-5 | 768x432 | 64 | 29,456 | 0.44 | 29,456 | 0.44 | 29,456 | 0.44 |
| haiku-5-5 | 1280x720 | 1 fps | 72,520 | 1.09 | 721,600 (over 100K) | **54.13** | over 600 images | n/a |
| haiku-5-5 | 1280x720 | 8 | 10,016 | 0.15 | 10,016 | 0.15 | 10,016 | 0.15 |
| haiku-5-5 | 1280x720 | 32 | 38,864 | 0.59 | 38,864 | 0.59 | 38,864 | 0.59 |
| haiku-5-5 | 1280x720 | 64 | 77,328 | 1.16 | 77,328 | 1.16 | 77,328 | 1.16 |
| sonnet-5-5 | 512x288 | 1 fps | 13,300 | 4.04 | 129,400 | 38.87 | over 600 images | n/a |
| sonnet-5-5 | 512x288 | 8 | 2,120 | 0.68 | 2,120 | 0.68 | 2,120 | 0.68 |
| sonnet-5-5 | 512x288 | 32 | 7,280 | 2.23 | 7,280 | 2.23 | 7,280 | 2.23 |
| sonnet-5-5 | 512x288 | 64 | 14,160 | 4.29 | 14,160 | 4.29 | 14,160 | 4.29 |
| sonnet-5-5 | 768x432 | 1 fps | 27,640 | 8.34 | 272,800 | 81.89 | over 600 images | n/a |
| sonnet-5-5 | 768x432 | 8 | 4,032 | 1.25 | 4,032 | 1.25 | 4,032 | 1.25 |
| sonnet-5-5 | 768x432 | 32 | 14,928 | 4.52 | 14,928 | 4.52 | 14,928 | 4.52 |
| sonnet-5-5 | 768x432 | 64 | 29,456 | 8.88 | 29,456 | 8.88 | 29,456 | 8.88 |
| sonnet-5-5 | 1280x720 | 1 fps | 72,520 | 21.80 | 721,600 | 216.53 | over 600 images | n/a |
| sonnet-5-5 | 1280x720 | 8 | 10,016 | 3.05 | 10,016 | 3.05 | 10,016 | 3.05 |
| sonnet-5-5 | 1280x720 | 32 | 38,864 | 11.70 | 38,864 | 11.70 | 38,864 | 11.70 |
| sonnet-5-5 | 1280x720 | 64 | 77,328 | 23.24 | 77,328 | 23.24 | 77,328 | 23.24 |

Reading the table:

- Fixed frame counts cost the same at any video length. Only 1 fps grows with L, and on Haiku it crosses the 100K-token cliff on a 10-minute video.
- To stay under 100K on Haiku: about 470 frames at 512x288, about 220 at 768x432, or about 80 at 1280x720.
- Synchronous (non-batch) calls cost twice these figures.

**Output and thinking sensitivity** (64 frames at 768x432, 300 questions, batch):

| Output tokens per question | 30 (thinking off) | 300 (effort low) | 1,000 (effort medium) |
|---|---|---|---|
| haiku-5-5 | $0.44 | $0.46 | $0.52 |
| sonnet-5-5 | $8.88 | $9.29 | $10.34 |

Input dominates, so the thinking arm is cheap.

**Budget-matched arms** (any renderer, codec or naive, filling a budget of B visual tokens; 300 questions; batch):

| Budget B | haiku-5-5 | sonnet-5-5 |
|---|---|---|
| 2K | $0.04 | $0.77 |
| 8K | $0.13 | $2.57 |
| 32K | $0.49 | $9.77 |

### (b) Gemini native video, dollars per 300 questions

| Configuration | L=1: tokens/q | $ | L=10: tokens/q | $ | L=30: tokens/q | $ |
|---|---|---|---|---|---|---|
| 3.1-flash-lite, batch, 1 fps, low, frames only | 4,600 | 0.18 | 42,400 | 1.60 | 126,400 | 4.75 |
| 3.1-flash-lite, batch, 1 fps, low, frames + audio | 6,100 | 0.24 | 57,400 | 2.16 | 171,400 | 6.43 |
| 3.1-flash-lite, batch, 1 fps, high, frames only | 17,200 | 0.65 | 168,400 | 6.32 | 504,400 | 18.92 |
| 3.1-flash-lite, standard, 1 fps, low, frames only | 4,600 | 0.36 | 42,400 | 3.19 | 126,400 | 9.49 |
| 3.5-flash-lite, standard, agentic, 12% of static tokens, 1,500 output **[assumed]** | 904 | 1.21 | 5,440 | 1.61 | 15,520 | 2.52 |
| 3.5-flash-lite, standard, agentic, 50% of static tokens, 1,500 output **[assumed]** | 2,500 | 1.35 | 21,400 | 3.05 | 63,400 | 6.83 |
| 4-hydrogen, batch, 1 fps, low, frames only | 4,600 | 1.07 | 42,400 | 9.57 | 126,400 | 28.47 |
| 4-hydrogen, standard, agentic, 50% **[assumed]** | 2,500 | 4.50 | 21,400 | 13.01 | 63,400 | 31.91 |

Agentic figures are bounds, not estimates. The docs give only "up to 88% fewer", so 12% of static tokens is the best case and 50% a pessimistic one. The 1,500 thought and tool tokens at the output rate are an assumption. **Price agentic mode from a 20-question pilot before committing.**

**Video-MME mix.** Short videos are under 2 minutes, medium 4 to 15 minutes, long 30 to 60 minutes, at 3 questions per video **[from memory; confirm in planning]**. A balanced slice of 100 questions per class averages about 17 minutes, which is about 72K tokens per question for the 3.1-flash-lite static low-resolution frames-only baseline. That baseline costs about **$2.70 per 300 questions** in a batch.

## 5. Experiment matrix (target $35 or less, which leaves a 30% margin on $50)

Budgets are visual tokens per question, counted by each model's own rules: **2K, 8K, 32K**. Haiku stays under its 100K cliff and Sonnet stays affordable. Naive frames are matched to each budget: 8 frames at 512x288 is about 2.1K; 32 frames at 512x288 (or 16 at 768x432) is about 7.3K; 64 at 768x432 is about 29.5K.

| # | Arm | Model and mode | Configs x budgets | Questions | Est. $ |
|---|---|---|---|---|---|
| 0 | Pilot: check token counts against `usage` (Claude formula; Gemini 70/66, 280/258, audio 25/32, image levels), smoke-test Files API in a batch, price agentic mode | all | about 6 | 20 | 1.00 |
| 1 | Naive frames | haiku-5-5, batch, thinking off | 1 x 3 | 300 | 0.65 |
| 2 | Full codec | haiku-5-5, batch | 1 x 3 | 300 | 0.65 |
| 3 | Visual-only control (keyframes + patches) | haiku-5-5, batch | 1 x 3 | 300 | 0.65 |
| 4 | Text-only control (OCR + speech, about 3K tokens) | haiku-5-5, batch | 1 x 1 | 300 | 0.05 |
| 5 | Track ladder: keyframes, +patches, +text, +speech | haiku-5-5, batch | 4 x 1 (8K) | 300 | 0.52 |
| 6 | Ranking rules off vs on | haiku-5-5, batch | 1 x 2 (8K, 32K) | 300 | 0.62 |
| 7 | Thinking arm (effort `low`, adaptive) on arms 1 and 2 | haiku-5-5, batch | 2 x 2 (8K, 32K) | 300 | 1.30 |
| 8 | Repeats for confidence intervals (3 runs of arms 1 to 3) | haiku-5-5, batch | 9 x 1 (8K) | 100 | 0.40 |
| 9 | Sonnet spot check: naive vs codec | sonnet-5-5, batch, `between_tools` | 2 x 1 (8K) | 300 | 5.15 |
| 10 | Sonnet spot check: naive vs codec | sonnet-5-5, batch | 2 x 1 (32K) | 150 | 9.80 |
| 11 | Gemini native static, 1 fps, low, frames only | 3.1-flash-lite, batch | 1 | 300 | 2.70 |
| 12 | Codec rendered for Gemini | 3.1-flash-lite, batch | 1 x 3 | 300 | 1.65 |
| 13 | Gemini agentic (the strongest native baseline) | 3.5-flash-lite, standard | 1 | 300 | 7.00 (cap; pilot sets it) |
| 14 | Gemini stronger-model spot check, native static low | 4-hydrogen, batch | 1 | 100 (short + medium) | 1.60 |
| 15 | Retries, re-runs after bugs | n/a | n/a | n/a | 2.00 |
| | **Total** | | | | **about $35.75** |

- The planned total is about $36, which leaves about $14 (28%) against $50. To get a full 30%, cut arm 10 to 120 questions or arm 13 to 250. Hard stops: set a Claude Console workspace spend limit of $30. Set a Gemini project budget alert at $20 (the Tier 1 cap is $250, so add your own alert).
- Optional if the pilot runs cheap: Gemini static at **high** resolution on 3.1-flash-lite costs about $10 on the full mix, so run it on short + medium only (about $2.50).
- Skip Opus 5.5. At 2x Sonnet it can't fit alongside the Sonnet spot check.
- What drives the cost: Sonnet is 42% of the plan and agentic Gemini 20%. The whole Haiku grid is about $5.

## Scale run on claude-haiku-5-5

3,000 questions in a batch, thinking off:

| Configuration | Tokens/q | $ per 3,000 q |
|---|---|---|
| Budget 2K (any renderer) | 2,400 | 0.38 |
| Budget 8K | 8,400 | 1.28 |
| Budget 32K | 32,400 | 4.88 |
| Naive 64 frames at 768x432 | 29,456 | 4.44 |
| Naive 64 frames at 1280x720 | 77,328 | 11.62 |
| Naive 600 frames at 512x288 (over 100K) | 129,400 | 97.16 |

**Conclusion: Haiku is cheap enough to complement the local VLM tier, and in part to replace it.** Each configuration costs about $6.50 across all three budgets on 3,000 questions. Two options:

- **Run one key comparison at scale on Haiku:** naive vs codec vs visual-only at 3 budgets on 3,000 questions. That's about $20, which would need a second budget or trimming arms 10 and 13.
- **Run only the 2K and 8K budgets at scale:** about $1.70 per configuration. Every ablation arm (about 10 configs) then costs about $17.

Haiku answers come from the same model family as the headline result. A small 8 GB local VLM may sit near chance on long videos, which would make its ablation curves uninformative. Recommendation: keep the local VLM for free iteration while developing (render bugs, ranking-rule sweeps). Use Haiku at 3,000 questions for the reported ablation grid if the remaining money allows. Keep requests under 100K tokens either way.

## Open checks for the pilot

1. Gemini tokens per frame and per second of audio (70 vs 66 vs "263/s"), and image tokens by `resolution` level, measured with `usage`.
2. Whether `resolution` is honoured on a video item, and whether `processing` / `content_layers` / agentic work in the Gemini Batch API.
3. Agentic tokens per question on 3.5-flash-lite for short, medium and long videos (sets arm 13).
4. Claude `file_id` image sources inside a Message Batch.
5. Haiku `usage.input_tokens` against the 28 px formula for 512x288, 768x432 and 1280x720 frames.
6. Free-tier limits for each Gemini model at aistudio.google.com/rate-limit, only if free-tier runs are still wanted.
7. Video-MME duration classes and per-class average lengths.
