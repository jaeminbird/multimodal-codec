# Benchmark research: video codec for token-budgeted multimodal LLM input

Date: 2026-12-01. Companion to `../design.md`.

Scope: pick the evaluation sets for a codec that turns videos into token-budgeted inputs for Claude, Gemini and a small local VLM, scored on multiple-choice video QA. Constraints: Windows 11, RTX 2080 (8 GB), under about 200 GB of disk, about $50 of API spend, about 4 weeks.

How to read this: each fact has a link. "Observed" means I measured it directly from the dataset files on 2026-12-01: question parquets, plus zip central directories read with HTTP range requests, so no video was downloaded. "Unverified" means I could not confirm the fact from a primary source. Numbers from different sources often use different frame counts and model snapshots, so compare them only within one table.

---

## 1. Recommendation (short version)

| Role | Benchmark | Slice | Disk | Human action needed |
|---|---|---|---|---|
| Primary, headline tier (Claude, Gemini) | **Video-MME (v1)** | 100 videos x 3 questions = **300 questions**, stratified by duration (34/33/33) and by domain in proportion (section 4) | **11.5 GB** (observed) | None. The repo is ungated. |
| Primary, scale tier (local VLM) | Video-MME (v1) | All 900 videos, **2,700 questions** | **101.4 GB** of mp4 (observed) plus 7.5 MB of subtitles | None |
| Secondary stress test | **LVBench** (hour-long, with a time reference on every question) | Headline: about 30 videos, about 450 questions. Scale: all 103 videos, 1,549 questions | About 18 GB for the subset (estimate). 61.8 GB in full (observed) | None if you use the `lmms-eval/LVBench` mirror. The official route downloads from YouTube. |
| Optional contamination check | Video-MME-v2 (April 2026) | 25 to 50 videos (100 to 200 questions) on the headline tier only | About 2.6 GB per 20-video zip | None (ungated) |

Why this choice:

- **Video-MME** has the most published accuracy numbers at known frame counts, including a Claude row. It has duration strata and 6 domains with 30 subcategories, and it includes OCR, counting and temporal task types. It ships SRT subtitles, always has 4 options and is scored by plain accuracy. You can pull videos one at a time out of the HF zips, so a subset costs only its own bytes.
- **LVBench** stresses a different axis: 68-minute videos with a median evidence window of 17 s, and a `time_reference` (the evidence window) on every question. That enables a codec-specific diagnostic that plain accuracy cannot give: did the encoding at budget B keep any content from the evidence window? Questions are also labeled with a "temporal grounding" capability.
- Total disk for everything above is about 135 GB, which fits under 200 GB because members are extracted straight from the remote zips, never stored as zip plus extracted copy.

---

## 2. Comparison table

Sizes and counts are "observed" unless they carry a link. "HF" means the Hugging Face dataset repo. A gated value of "auto" means you must log in to HF and click "agree" once, after which access is granted immediately.

| Benchmark | Tests | Videos / questions | Length | Options | Subtitles | Access (HF repo) | Total size | License |
|---|---|---|---|---|---|---|---|---|
| **Video-MME** | Broad perception and reasoning across 12 task types | 900 / 2,700 (3 per video) | short <2 min, medium 4-15 min, long 30-60 min; 300 videos each | 4 (A-D) | Yes: 744 SRT files (observed) | `lmms-lab/Video-MME`, which redirects to `lmms-eval/Video-MME`; ungated | 101.4 GB (20 zips) | Academic research only, no commercial use, no redistribution [GH] |
| Video-MME-v2 | Tiered: retrieval, then temporal, then complex reasoning; grouped consistency/coherence scoring | 800 / 3,200 (4 per video) | Average 10.4 min; 99% <20 min | **8** (A-H) | Yes: word-level JSONL with timestamps | `MME-Benchmarks/Video-MME-v2`; ungated | 105.2 GB (40 zips of 20 videos, 1080p H.265) | HF tag says MIT; the GitHub page says academic only, no commercial use [v2GH] |
| EgoSchema | Very long-range egocentric reasoning | 5,031 questions on 3-min clips; answers public for only 500 | 3 min | 5 | No | `lmms-eval/egoschema`; ungated | 105.7 GB (5 zips of about 21 GB) | HF tag says MIT; the source is Ego4D (whether Ego4D terms apply: unverified) |
| NExT-QA (MC) | Causal, temporal and descriptive everyday actions | MC test 8,564 Q / 1,000 videos | Average 44 s | 5 | No | `lmms-eval/NExTQA`; ungated | 6.5 GB | Not stated (repo code is MIT) |
| MVBench | 20 short temporal tasks built from existing datasets | 4,000 (200 per task) | Short clips (seconds) | 3-4 in samples | No | `OpenGVLab/MVBench`; ungated, but 320 NTU RGB+D videos must be fetched by hand | 17.3 GB | MIT |
| MLVU | Long-video holistic, single-detail and multi-detail tasks | Dev: 9 tasks; test: 11 tasks (counts unverified) | 3 min to 2 h | Test: 6 | No (visual only) | `MLVU/MVLU` (dev), `MLVU/MLVU_Test`; **gated (auto)** | Dev 359 GB, test 75.3 GB | CC-BY-NC-SA-4.0 |
| LongVideoBench | Referring reasoning with subtitles interleaved | 3,763 / 6,678 (val about 1.3k; exact count unverified) | 8 s to 1 h, in 4 groups | Unverified | Yes (interleaved) | `longvideobench/LongVideoBench`; **gated (auto)** | 161.7 GB | CC-BY-NC-SA-4.0 |
| TempCompass | Fine temporal perception: action, direction, speed, order, attribute change; uses conflicting (for example reversed) videos | 410 videos; MC 1,580 Q | Short clips | 3-4 in samples | No | `lmms-eval/TempCompass`; ungated | 0.42 GB | CC BY-NC 4.0 |
| Perception Test | Memory, abstraction, physics, semantics | MC val 19,140 Q / 5,260 videos | Average about 23 s | 3 | No (audio available) | `lmms-eval/PerceptionTest_Val`; ungated | 110.9 GB (val, including audio) | CC-BY 4.0 |
| **LVBench** | Hour-long: entity recognition, event understanding, key-info retrieval, **temporal grounding**, reasoning, summarization | 103 / 1,549 | Average 4,101 s (about 68 min) | 4 | No | Mirror `lmms-eval/LVBench` (ungated, zipped). Official `zai-org/LVBench` is metadata plus a YouTube download script | 61.8 GB | CC-BY-NC-SA-4.0 |
| CG-Bench | Clue-grounded long-video QA with evidence intervals | 1,219 / 12,129 | 10-80 min | Unverified | Yes | `CG-Bench/CG-Bench`; **gated (auto)** | 411 GB | HF tag MIT; academic only |
| TimeScope | Needle-in-haystack: inserted short clips in 1 min to 3 h haystacks; retrieval, OCR synthesis, temporal counting | 1,500 (3 types x 10 lengths x 50) | 60 s to 10,800 s | Up to 6 in samples | No | `Apollo-LMMs/TimeScope`; ungated | 168.2 GB (split tar; **cannot be subset**) | No license tag |
| VidText (2025) | Text in video (OCR, text reasoning, localization) | 8 tasks per the paper | Mixed | Mixed MC, open-ended and IoU | No | `sy1998/VidText` | 20.4 GB | Apache-2.0 |

Sources for the table: Video-MME [GH](https://github.com/MME-Benchmarks/Video-MME), [leaderboard](https://video-mme.github.io/home_page.html), [HF](https://huggingface.co/datasets/lmms-eval/Video-MME). Video-MME-v2 [paper](https://arxiv.org/html/2604.05015v1), [HF](https://huggingface.co/datasets/MME-Benchmarks/Video-MME-v2), [GH](https://github.com/MME-Benchmarks/Video-MME-v2). EgoSchema [paper](https://arxiv.org/abs/2308.09126), [GH](https://github.com/egoschema/EgoSchema). NExT-QA [paper](https://arxiv.org/html/2105.08276), [GH](https://github.com/doc-doc/NExT-QA). MVBench [HF](https://huggingface.co/datasets/OpenGVLab/MVBench). MLVU [GH](https://github.com/JUNJIE99/MLVU), [HF](https://huggingface.co/datasets/MLVU/MVLU). LongVideoBench [paper](https://arxiv.org/abs/2407.15754), [HF](https://huggingface.co/datasets/longvideobench/LongVideoBench). TempCompass [GH](https://github.com/llyx97/TempCompass). Perception Test [paper](https://arxiv.org/abs/2305.13786), [GH](https://github.com/google-deepmind/perception_test). LVBench [paper](https://arxiv.org/html/2406.08035), [GH](https://github.com/zai-org/LVBench). CG-Bench [HF](https://huggingface.co/datasets/CG-Bench/CG-Bench). TimeScope [blog](https://huggingface.co/blog/timescope-video-lmm-benchmark), [HF](https://huggingface.co/datasets/Apollo-LMMs/TimeScope). VidText [paper](https://arxiv.org/html/2505.22810v2), [HF](https://huggingface.co/datasets/sy1998/VidText). Repo sizes and gating come from the HF API (`https://huggingface.co/api/datasets/<repo>` and `/tree/main?recursive=true`).

### Disqualified or deprioritized, and why

- **TimeScope**: it is a synthetic needle test, and the videos ship as one 168 GB split tar, so there is no partial download.
- **CG-Bench**: 411 GB, and gated. Conceptually it is the best match for evidence grounding, but too large.
- **LongVideoBench and MLVU**: gated, 75 to 360 GB, and they overlap with Video-MME on what they test.
- **MVBench, TempCompass, Perception Test, NExT-QA**: clips of a few seconds to 44 s. At any realistic budget a naive uniform sampler already covers the clip, so they barely separate codecs. TempCompass is worth 0.4 GB as a later sanity check that the codec keeps motion direction and order.
- **VidText**: the HF repo currently holds only 3 of the 8 tasks (HolisticOCR, HolisticReasoning, LocalOCR; observed), and it mixes open-ended and IoU metrics. For text-heavy content, use Video-MME's `OCR Problems` task type plus the `Knowledge` domain instead.
- **EgoSchema**: a reasonable egocentric alternative to LVBench (the design doc mentions it). Answers are public for only 500 questions, and full-set scoring needs the Kaggle or validation server [GH](https://github.com/egoschema/EgoSchema). The 500 videos are spread over 5 zips of about 21 GB, but they can be range-extracted (about 21 MB per video, so about 10.5 GB; estimate). It has no time references and no text-heavy content, so LVBench serves the codec question better.

---

## 3. Per-benchmark detail

### 3.1 Video-MME (primary)

- **Tests:** 12 task types (observed counts out of 2,700): Object Reasoning 454, Object Recognition 354, Information Synopsis 323, Action Recognition 313, Action Reasoning 285, Counting 268, Attribute Perception 222, Temporal Reasoning 177, **OCR Problems 139**, Spatial Reasoning 56, **Temporal Perception 55**, Spatial Perception 54.
- **Size:** 900 videos (254 h), 2,700 human-annotated questions, 3 per video. The videos were newly collected, not taken from existing datasets ([GH](https://github.com/MME-Benchmarks/Video-MME)).
- **Duration:** 300 videos each in short (<2 min), medium (4-15 min) and long (30-60 min); the overall range is 11 s to 1 h ([leaderboard](https://video-mme.github.io/home_page.html)). Observed mp4 sizes: short median 9.0 MB, medium 43.8 MB, long 216 MB (max 922 MB).
- **Domains (observed):** 6 domains, 30 subcategories. Video counts are the same in every duration bucket: Knowledge 90 (9 subcategories), Life Record 70 (7), Sports Competition 50 (5), Artistic Performance 40 (4), Film & Television 40 (4), Multilingual 10 (1).
- **Answer format:** 4 options, A-D. Observed answer distribution: A 677, B 735, C 684, D 604. Always answering "B" scores 27.2%.
- **Subtitles:** `subtitle.zip` (7.5 MB) holds 744 SRT files keyed by YouTube ID. Observed: 292 of 300 long, 248 of 300 medium and 204 of 300 short videos have one. The GitHub README says "all long videos have subtitles", but 8 long videos have none in the zip. The official protocol uses only the subtitle lines that match the sampled frames ([GH](https://github.com/MME-Benchmarks/Video-MME)).
- **License/access:** academic research only. "Commercial use in any form is prohibited." Redistribution or modification needs prior approval ([GH](https://github.com/MME-Benchmarks/Video-MME)). The HF repo is ungated, and its card README is empty. Videos are mirrored on HF, so dead YouTube links do not matter.
- **Files (observed):** `videomme/test-00000-of-00001.parquet` (405 KB), `subtitle.zip` (7.5 MB), and `videos_chunked_01..20.zip` (about 5.1 GB each, chunk 20 is 2.2 GB) containing `data/<videoID>.mp4`. Zip members are deflate-compressed and **each video can be pulled on its own with HTTP range requests** (tested on one 2.9 MB member).
- **Fields:** `video_id` ("001"), `duration` (short/medium/long), `domain`, `sub_category`, `url`, `videoID` (YouTube ID, which is also the mp4 file name), `question_id` ("001-1"), `task_type`, `question`, `options` (list of 4 strings, already prefixed "A. ..."), `answer` (letter).
- **Reference prompt** (lmms-eval [utils.py](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/videomme/utils.py)): "Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option." lmms-eval also sets `cluster_key: videoID` for clustered standard errors, because questions from the same video are correlated ([videomme.yaml](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/videomme/videomme.yaml)).

**Published numbers** (overall accuracy without / with subtitles):

| Model | Frames | w/o subs | w/ subs | Source |
|---|---|---|---|---|
| Gemini 1.5 Pro | 1 fps (0.5 fps for long) | 75.0 | 81.3 | [leaderboard](https://video-mme.github.io/home_page.html) |
| Gemini 1.5 Flash | 1 / 0.5 fps | 70.3 | 75.0 | same |
| GPT-4o | 384 | 71.9 | 77.2 | same |
| GPT-4o mini | 250 | 64.8 | 68.9 | same |
| **Claude 3.5 Sonnet** | **20** | **60.0** | **62.9** | same (short 71.0, medium 57.4, long 51.2 w/o subs) |
| Qwen2-VL-72B | up to 768 | 71.2 | 77.8 | same |
| Qwen2.5-VL-7B | up to 768 frames, 24,576 video tokens | 65.1 | 71.6 | [Qwen2.5-VL report, Table 8](https://arxiv.org/html/2502.13923) |
| Qwen2.5-VL-3B | same | 61.5 | 67.6 | same |
| Gemini 2.5 Pro | not stated | 84.8 | not stated | Google quote on [GH](https://github.com/MME-Benchmarks/Video-MME) |
| Newer Claude, Qwen3-VL 2B/4B/8B | n/a | **not found** | | The Qwen3-VL report tables were not machine-readable ([arXiv 2511.21631](https://arxiv.org/abs/2511.21631)); unverified |

Note: GPT-4o's earlier 10-frame entry was replaced by the 384-frame run ([GH](https://github.com/MME-Benchmarks/Video-MME)). The spread between Claude 3.5 Sonnet at 20 frames and GPT-4o at 384 frames is the kind of frames-versus-accuracy gap the codec is meant to close.

**Contamination:** the videos are 2024-era YouTube, and questions and answers have been public on HF since mid-2024. Video-MME is now a standard launch benchmark (GPT-4.1, GPT-5, Gemini 2.5 and Gemini 3 per [GH](https://github.com/MME-Benchmarks/Video-MME) news), so frontier models may have seen the QA text. Mitigation (my suggestion, not from a source): always run a **no-video, text-only baseline** and a **subtitles-only baseline** on the same 300 questions. Report codec gains above both.

### 3.2 LVBench (secondary stress test)

- 103 YouTube videos (117 h), 1,549 questions, average 4,101 s, 6 categories, 4 options; human accuracy 94.4 ([paper](https://arxiv.org/html/2406.08035)).
- Observed: type counts are selfmedia 317, cartoon 283, live 262, tv 250, sport 240, documentary 197. Capability tags (multi-label) are entity recognition 677, event understanding 647, key information retrieval 291, **temporal grounding 220**, reasoning 201, summarization 58.
- **`time_reference` on every question**, for example `"00:15-00:19"`. Parsable on 1,547 of 1,549; 2 are malformed (`"None-None"`, `"08:17-None"`). Evidence windows have median 17 s, quartiles 4 s and 75 s, and a few are negative or very long (bad annotations; filter them out). Answers are balanced (A 383, B 374, C 380, D 412).
- Fields (mirror parquet): `video_path` ("<key>.mp4"), `uid`, `question` (options embedded as "(A) ..."), `question_type` (list), `answer`, `time_reference`, `type`, `key`.
- Mirror zips hold one to 22 whole mp4s each (observed). mp4 sizes: median 412 MB, mean 602 MB, max 3.4 GB. These can also be range-extracted.
- License: CC-BY-NC-SA-4.0, academic only ([GH](https://github.com/zai-org/LVBench)).

| Model | Overall | Source |
|---|---|---|
| Gemini 2.5 Pro | 67.4 | [paper (updated version)](https://arxiv.org/html/2406.08035) |
| GPT-4.1 (32 or 96 frames) | 60.1 | same |
| GPT-4o-2024-11-20 (32 or 96 frames) | 48.9 | same |
| Gemini 1.5 Pro | 33.1 | same; also [Qwen2.5-VL report](https://arxiv.org/html/2502.13923) |
| GPT-4o | 30.8 | [Qwen2.5-VL report](https://arxiv.org/html/2502.13923). This conflicts with the 48.9 above; probably a different snapshot or setting (unverified) |
| Qwen2.5-VL-7B / 3B | 45.3 / 43.3 | Qwen2.5-VL report |
| Claude | not reported | |

Contamination: 2024-era YouTube, with low-profile usage compared with Video-MME (my judgment).

### 3.3 Video-MME-v2 (optional contamination check)

- 800 videos, 3,200 questions (4 per video, in groups), **8 options** (chance is 12.5%), average 10.4 min. Domains: Sports & Competition, Lifestyle & Entertainment, Art & Literature, Knowledge & Education (31 subcategories). Over 80% of the videos were published in 2025 or later, and nearly 40% after October 2025. Classic films and top-influencer content were removed to limit memorization ([paper](https://arxiv.org/html/2604.05015v1), [HF README](https://huggingface.co/datasets/MME-Benchmarks/Video-MME-v2)).
- Fields (observed): `video_id`, `url`, `group_type` (relevance 2,076 / logic 1,124), `group_structure`, `question_id`, `question`, `options` (one newline-joined string), `answer` (A-H), `level` (1-3), `second_head`, `third_head` (33 task types, including Temporal Action Localization 42 and Event Sequence Ordering 151). There is **no duration or domain field** in the parquet.
- Primary metric: a non-linear group score. For example, in a consistency group the score is (N/4)^2. Average accuracy is also reported.
- Videos `001-020.mp4` are in `videos/001.zip` and so on, so a subset maps directly to whole zips. Re-encoded to H.265 on 2026-06-11 ([HF README](https://huggingface.co/datasets/MME-Benchmarks/Video-MME-v2)). The RTX 2080's NVDEC decodes HEVC; software decode of 1080p HEVC is slow.

| Model | Frames | Avg acc, with / without subs or audio | Non-linear score, with / without | Source |
|---|---|---|---|---|
| Gemini 3 Pro | 1 fps | 66.1 / 56.8 | 49.4 / 38.2 | [paper](https://arxiv.org/html/2604.05015v1) |
| Gemini 3 Flash | 1 fps | 61.1 / 52.4 | 42.5 / 32.9 | same |
| GPT-5 | 50 | 55.6 / 44.7 | 37.0 / 26.4 | same |
| Qwen3-VL-8B-Instruct | 64 | 35.7 / 27.9 | 18.2 / 12.4 | same |
| Qwen3-VL-4B-Instruct | 64 | 34.1 / 26.2 | 17.6 / 11.6 | same |
| Qwen2.5-VL-7B-Instruct | 64 | 30.9 / 25.3 | 14.4 / 10.3 | same |
| Human experts | | 94.9 | 90.7 | same |
| Claude | | not reported | | |

Why it is not the primary: small local models sit near the floor (26-28% against a 12.5% chance rate), so the scale tier would show little signal. It also has no duration strata, and there are few published frame-count comparisons.

### 3.4 Other candidates: published numbers

From the [Qwen2.5-VL report, Table 8](https://arxiv.org/html/2502.13923). Each model ran at up to 768 frames and 24,576 video tokens, so these are not equal-budget numbers.

| Benchmark | Gemini 1.5 Pro | GPT-4o | Qwen2.5-VL-7B | Qwen2.5-VL-3B |
|---|---|---|---|---|
| MVBench | 60.5 | 64.6 | 69.6 | 67.0 |
| LongVideoBench (val) | 64.0 | 66.7 | 56.0 | 54.2 |
| MLVU (M-Avg) | n/a | 64.6 | 70.2 | 68.2 |
| PerceptionTest (test) | n/a | n/a | 70.5 | 66.9 |
| EgoSchema (test) | 71.2 | 72.2 | 65.0 | 64.8 |
| TempCompass (avg) | 67.1 | 73.8 | 71.7 | 64.4 |
| Charades-STA (mIoU, temporal grounding) | n/a | 35.7 | 43.6 | 38.8 |

Other Claude data points: MLVU dev M-Avg, Claude-3-Opus 36.5 at 16 frames (test: 25.0) ([MLVU GH](https://github.com/JUNJIE99/MLVU)). LongVideoBench lists GPT-4o 66.7 and Gemini 1.5 Pro 64.0 (256 frames) but has no Claude row ([HF](https://huggingface.co/datasets/longvideobench/LongVideoBench)). The CG-Bench card shows CG-Bench-Hard results attributed to unreleased-sounding model names; I did not verify them and would not cite them.

---

## 4. Video-MME subset strategy

### Headline tier: 300 questions (Claude, Gemini)

- **Unit = video, not question.** Take all 3 questions of each sampled video. The encode is per video, and it lets you cache the frame prefix across the 3 questions (prompt caching), so you pay for the video once at full price.
- **100 videos: 34 short, 33 medium, 33 long.** Within each duration bucket, allocate by domain in proportion using largest remainder: Knowledge 10, Life Record 8, Sports 6, Artistic 4 or 5, Film & TV 4, Multilingual 1. Round-robin across subcategories so all 30 appear where counts allow. Seed `20261201`.
- Observed result of that draw (script below): 300 questions, **11.48 GB**, touching all 20 zips (which is why range extraction matters). Task types: Object Reasoning 48, Action Recognition 43, Information Synopsis 40, Object Recognition 34, Counting 27, Action Reasoning 27, Attribute Perception 25, Temporal Reasoning 23, **OCR 19**, Temporal Perception 8, Spatial Reasoning 4, Spatial Perception 2. 15 of the 100 videos have no SRT. Answer letters: A 70, B 94, C 87, D 49, so always answering "B" scores 31% on this slice. Report this blind-letter baseline next to the results, or re-draw with answer balance as an extra constraint.
- The video list is saved at `C:\Users\Jae\AppData\Local\Temp\claude\E--resume\ffdca21c-2785-4b6e-8e84-2e5114b06374\scratchpad\research\videomme\headline_100videos.csv`. That path is temporary scratch, so copy it into the project repo if you adopt it.
- **Statistics:** 300 questions give a 95% CI of about +/-5.5 points on one accuracy figure (binomial at p = 0.6), and wider once you cluster by video. Compare codecs and baselines **paired, on the same questions**: McNemar's test, or a bootstrap that resamples videos. That is far more sensitive than comparing two independent CIs.
- **Per-slice claims:** 100 questions per duration bucket is enough for coarse trends, such as "the codec helps long videos most". Per-domain or per-task-type cells of 2 to 48 questions should be shown descriptively only, without significance claims.

### Scale tier: thousands of questions (local VLM)

- Use all 2,700 questions, 900 videos. The headline 300 is a subset of the scale tier, which gives a free check that the local model and the API models move in the same direction across budgets.
- If disk or time runs short, use 450 videos (1,350 questions): 150 per duration bucket, same proportional-domain rule, about 51 GB.

### API cost sanity check (Claude)

- Claude bills images at `ceil(w/28) * ceil(h/28)` visual tokens. Models from Claude 4.7 on accept up to 2,576 px on the long edge and 4,784 tokens; up to 600 images per request (100 for 200k-context models); and over 20 images per request, each image must be at most 3,000 px per side ([vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)).
- Example: one 448x252 frame is 16 x 9 = 144 tokens, so 32 frames is about 4.6k tokens per question. 300 questions is about 1.4M input tokens, about $5.50 at $4 per M tokens (the Opus 5.5 rate quoted in the same docs). Other model prices were not verified here; check the [pricing page](https://claude.com/pricing) before running.

---

## 5. Download steps and disk

Total plan: Video-MME 101.4 GB + LVBench subset about 18 GB + frame/encode cache (estimate 5-15 GB) is about **125-135 GB**. Use range extraction so nothing is stored twice. If you download whole zips instead, extract and delete them one chunk at a time, because zip plus extracted copy would need about 203 GB for Video-MME alone.

### 5.1 Questions and subtitles (small, no auth)

```python
# pip install huggingface_hub pandas pyarrow
from huggingface_hub import hf_hub_download
import pandas as pd

REPO = "lmms-eval/Video-MME"   # "lmms-lab/Video-MME" redirects here
q = pd.read_parquet(hf_hub_download(REPO, "videomme/test-00000-of-00001.parquet", repo_type="dataset"))
subs_zip = hf_hub_download(REPO, "subtitle.zip", repo_type="dataset")   # 7.5 MB, subtitle/<videoID>.srt
# Fields: video_id, duration, domain, sub_category, url, videoID, question_id, task_type, question, options[4], answer

# Equivalent with datasets:
# from datasets import load_dataset
# q = load_dataset("lmms-eval/Video-MME", "videomme", split="test").to_pandas()

lv = pd.read_parquet(hf_hub_download("lmms-eval/LVBench", "data/train-00000-of-00001.parquet", repo_type="dataset"))
# Fields: video_path, uid, question (options inline "(A) .."), question_type[list], answer, time_reference "MM:SS-MM:SS", type, key
```

### 5.2 Pull individual videos out of the remote zips (tested approach)

The approach was tested with the standard library on 2026-12-01. It reads only the zip central directory, then streams one member.

```python
import io, zipfile, shutil, urllib.request
from pathlib import Path

class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests."""
    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.url, self.size = r.geturl(), int(r.headers["Content-Length"])  # follows HF -> CDN redirect
        self.pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r: data = r.read()
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

BASE = "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/"

def index_chunks():
    """Map videoID -> chunk name (20 small range reads)."""
    where = {}
    for i in range(1, 21):
        name = f"videos_chunked_{i:02d}.zip"
        for info in zipfile.ZipFile(RangeFile(BASE + name)).infolist():
            if info.filename.endswith(".mp4"):
                where[Path(info.filename).stem] = name
    return where

def fetch(video_ids, out_dir, where):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    by_chunk = {}
    for v in video_ids: by_chunk.setdefault(where[v], []).append(v)
    for chunk, vids in by_chunk.items():
        z = zipfile.ZipFile(RangeFile(BASE + chunk))   # re-open per chunk: the signed CDN URL expires
        for v in vids:
            dst = out_dir / f"{v}.mp4"
            if dst.exists(): continue
            with z.open(f"data/{v}.mp4") as src, open(dst.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(src, f, 16 << 20)   # 16 MB reads = 16 MB HTTP ranges
            dst.with_suffix(".part").rename(dst)
```

- For LVBench, set `BASE = "https://huggingface.co/datasets/lmms-eval/LVBench/resolve/main/video_chunks/"` and loop over `videos_chunk_001..014.zip`. Members there are `<key>.mp4` at the zip root.
- The third-party `remotezip` package does the same thing, but I did not test it.
- For the full scale tier, `huggingface-cli download lmms-eval/Video-MME --repo-type dataset --include "videos_chunked_*.zip" --local-dir ...` is simpler. Then extract and delete each zip in turn.

### 5.3 Stratified headline sampler (produces the observed numbers in section 4)

```python
import pandas as pd
def headline(q, where, seed=20261201, n=(("short", 34), ("medium", 33), ("long", 33))):
    vids = q.drop_duplicates("videoID")[["videoID", "duration", "domain", "sub_category"]]
    share = vids[vids.duration == "short"].domain.value_counts(normalize=True)   # identical across buckets
    picks = []
    for dur, k in n:
        raw = share * k; alloc = raw.astype(int)
        for d in (raw - alloc).sort_values(ascending=False).index[: k - alloc.sum()]: alloc[d] += 1
        for d, m in alloc.items():
            pool = vids[(vids.duration == dur) & (vids.domain == d)].sample(frac=1, random_state=seed)
            pool = pool.assign(r=pool.groupby("sub_category").cumcount()).sort_values("r")   # spread subcategories
            picks.append(pool.head(m))
    sel = pd.concat(picks)
    return sel, q[q.videoID.isin(sel.videoID)]
```

---

## 6. Gotchas

### Human action required

- **None for the recommended plan.** Video-MME (`lmms-eval/Video-MME`), the LVBench mirror (`lmms-eval/LVBench`) and Video-MME-v2 are all ungated on HF as of 2026-12-01 (API `gated: false`).
- **Only if you switch to a gated set:** you must log in to Hugging Face, open the dataset page, accept the conditions (auto-approved), and create a read token (`huggingface-cli login`). This applies to `longvideobench/LongVideoBench`, `MLVU/MVLU`, `MLVU/MLVU_Test`, `CG-Bench/CG-Bench` and `lmms-eval/VideoMMMU`. I could not read their files without a token (HTTP 401).
- **EgoSchema full-set scoring** requires a Kaggle account and accepting the competition rules, or the validation server ([GH](https://github.com/egoschema/EgoSchema)). The 500-question subset with public answers does not.
- **MVBench**: 320 NTU RGB+D videos need a manual request through ROSE Lab ([HF](https://huggingface.co/datasets/OpenGVLab/MVBench)). Not needed for this plan.
- **Licensing decision:** Video-MME is "academic research only", no commercial use and no redistribution ([GH](https://github.com/MME-Benchmarks/Video-MME)). LVBench is CC-BY-NC-SA. If the codec repo will be public (like `jaeminbird/babble`), **do not commit videos, extracted frames, encoded `.vcf` files or rendered previews of benchmark videos**. Publish code, question IDs and aggregate results only. Any preview GIF in a README should come from your own footage.

### Data and evaluation gotchas

- **Dead YouTube links:** not an issue on the recommended route, because Video-MME, the LVBench mirror and Video-MME-v2 host the mp4s on HF. The official LVBench route (`zai-org/LVBench` plus `scripts/download.sh`) and TempCompass's `download_video.py` scrape YouTube and can break as videos are taken down ([LVBench GH](https://github.com/zai-org/LVBench), [TempCompass GH](https://github.com/llyx97/TempCompass)).
- **Repo rename:** `lmms-lab/*` now redirects to `lmms-eval/*` (observed HTTP 307 on the API). Pin `lmms-eval/...` and the commit `sha` (Video-MME: `ead1408f75b618502df9a1d8e0950166bf0a2a0b`) in configs.
- **Subtitles missing for 156 of 900 Video-MME videos**, including 8 long ones, despite the README saying all long videos have them. With-subtitle runs must handle a missing SRT. lmms-eval writes "No subtitles available".
- **Answer-letter imbalance:** "B" alone scores 27.2% on the full set and 31% on the headline draw. Report blind baselines.
- **Video-MME saturation and contamination:** Gemini 2.5 Pro reaches 84.8. The codec's value shows in the accuracy-versus-tokens curve at low budgets, not at the top. Always include text-only and subtitles-only baselines.
- **LVBench annotation noise:** 2 malformed `time_reference` values and some negative or very long windows. Filter them out before computing evidence-retention metrics.
- **Correlated questions:** cluster standard errors by video (lmms-eval does the same via `cluster_key: videoID`).
- **Video-MME-v2 scoring** is group-based; use the official script or VLMEvalKit/lmms-eval ([v2 GH](https://github.com/MME-Benchmarks/Video-MME-v2)). Its options are one newline-joined string, while v1 uses a list.
- **Signed CDN URLs expire.** Re-open the RangeFile for each chunk, and re-run on failure; the fetcher skips files that already exist.
- **RTX 2080 (Turing):** no native bf16 and no FlashAttention-2 (general hardware knowledge, not checked against a source). Run small VLMs in fp16 or 4-bit. Qwen2.5-VL-3B is about 3.75B parameters, so about 7.5 GB of fp16 weights, which leaves no room for video tokens in 8 GB. Prefer a 2B-class model in fp16, or a 4-bit 3B/4B/7B (estimate; confirm in the local-VLM research). Pre-extract frames once with ffmpeg (for example 1 fps at 448 px) into a cache: decoding 30-60 min videos otherwise dominates runtime.
- **Comparability of published numbers:** leaderboard rows use different frame counts, resolutions and model snapshots (for example GPT-4o on LVBench: 30.8 against 48.9). Treat them as orientation only. The project's own curves at matched token budgets are the result.
