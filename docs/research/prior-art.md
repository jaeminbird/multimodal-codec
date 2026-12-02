# Prior art: model-native video codec

Date: 2026-12-01. Scope: 2023 through November 2026. Companion to [../design.md](../design.md).

How to read this: every claim links to its source. "Unverified" means the figure came from a search snippet or a secondary source that I could not check against the primary paper in this session. Nothing here is from memory without a link. Where I give an arXiv ID I did not open directly in this session, it is marked as such.

## Executive summary

1. **The parts of the idea all exist; the combination mostly does not.** Query-aware frame selection (AKS, BOLT, Q-Frame, QCA, FOCUS), text side-channels (Video-RAG's OCR, ASR and detection text), explicit timestamps (NumPro, TimeMarker), codec-structured token reduction (CoPE-VideoLM, AdaCodec, Visual Token Coding), and "one ranking, any budget" progressive ordering (MEC, Memryoshka) are all published. What I did not find is a query-agnostic, encode-once, multimodal element stream (keyframes plus change crops plus OCR plus ASR, ranked together across modalities), rendered for closed API models and judged by a full accuracy-vs-billed-tokens curve against Gemini's native video input.
2. **The two closest works appeared in the last four months.** *One Ranking, Any Budget* (MEC, Aug 2026) proposes exactly the progressive "cut the ranking anywhere" property, but for frames only and conditioned on the question. *Lembas* (Nov 2026) allocates one token budget across frames and subtitles with water-filling, but per query and on open models. Memryoshka (Nov 2026) is an explicit Lagrangian rate-distortion memory with nested, truncatable codes, but inside an open model's token space. Say this plainly in any write-up.
3. **Google ships a native competitor.** The Gemini API now has an "agentic" video processing mode that loads only needed content and claims up to 88% fewer tokens on long videos ([Gemini docs](https://aistudio.google.com/docs/video-understanding)). It must be a baseline.
4. **Text carries a large share of benchmark accuracy, but not most of it.** Subtitles add about 5 to 6 points overall and about 7 to 10 points on long videos for GPT-4o and Gemini 1.5 Pro on Video-MME ([Video-MME](https://arxiv.org/html/2405.21075v3)). Subtitles alone score only 43 to 45% on LongVideoBench versus 60 to 63% for frames alone ([LongVideoBench](https://arxiv.org/html/2407.15754)). About 31% of Video-MME questions are answerable without the video at all, and only about 14% need temporal order ([VBenchComp](https://arxiv.org/html/2505.14321v1)).
5. **Query-agnostic ranking is defensible.** A controlled 21-method study found strong query-agnostic coverage methods "competitive with or superior to" query-conditioned ones, with query relevance helping mainly at tight budgets on evidence-specific questions ([Kothandaraman et al., 2026](https://arxiv.org/abs/2611.25537)). That supports encode once; it also says where a query-aware second pass would pay off.
6. **Typical gains to expect are small.** Training-free selectors gain about 1 to 6 points over uniform sampling at a matched budget on open 7 to 8B models ([NullTok](https://arxiv.org/html/2611.23881v1), [MEC](https://arxiv.org/abs/2608.05707)), and Q-Frame gave GPT-4o +1.9 on Video-MME at 8 frames ([Q-Frame](https://arxiv.org/html/2506.22139v1)). A claim of beating Gemini native at fewer tokens is plausible at low budgets and on text-heavy or long videos, and much less plausible at high budgets on short videos.

## Most relevant works

"API?" means the method can run with a closed model where you only choose which images and text to send. "TF" means training-free.

| Work | Year | Link | What it does | TF? | API? | Headline result |
|---|---|---|---|---|---|---|
| MEC: One Ranking, Any Budget | 2026 (Aug) | [arXiv 2608.05707](https://arxiv.org/abs/2608.05707) | One query-conditioned priority sequence of frames; any prefix is the selection for that budget. Early prefixes are evidence, later ones add coverage. | Yes | Likely (frame selection); models used not confirmed | +3.77 avg over uniform across 4 benchmarks and 6 budgets; 47 to 51% lower selection latency (abstract) |
| Lembas | 2026 (Nov) | [arXiv 2611.32938](https://arxiv.org/html/2611.32938v1) | Video RAG as token allocation over frames and subtitles under one budget, diminishing returns plus redundancy, iterative water-filling | No training of the VLM; 2 fitted parameters | In principle; evaluated on Qwen3-VL-8B, InternVL3.5-4B | +4.2 on Video-MME vs Top-K at comparable compute; Video-MME long 63.6 to 71.7 |
| Memryoshka | 2026 (Nov) | [arXiv 2611.35456](https://arxiv.org/html/2611.35456) | Streaming memory of nested PCA bitstreams, Lagrangian rate-distortion allocation (shared price per bit), query-conditioned readout | Yes (PCA basis only) | No (token space of open model) | 59.7% avg at 7.2 MB vs 59.4% uncapped full-precision memory |
| Video-RAG | 2024; NeurIPS 2025 | [arXiv 2411.13093](https://arxiv.org/html/2411.13093v4) | Extracts OCR, ASR, object-detection text; retrieves relevant pieces as auxiliary text alongside frames | Yes | Yes in principle (text plus frames) | +0.9 to +6.0 over the with-subtitles baseline on 7 open models; LLaVA-Video-72B 77.4 on Video-MME, above GPT-4o's 77.2 |
| Q-Frame | 2025 (ICCV'25 per Lembas) | [arXiv 2506.22139](https://arxiv.org/html/2506.22139v1) | CLIP query-frame scoring, Gumbel-Max sampling, multi-resolution per frame | Yes | Yes, tested on GPT-4o | GPT-4o, 8 frames: Video-MME 61.9 to 63.8 (no subs), 64.5 to 66.5 (subs); LongVideoBench 53.3 to 58.6 |
| AKS | 2025 (CVPR) | [arXiv 2502.21271](https://arxiv.org/abs/2502.21271), [CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_Adaptive_Keyframe_Sampling_for_Long_Video_Understanding_CVPR_2025_paper.html) | Keyframe selection maximizing prompt relevance plus temporal coverage via recursive bin splitting | Yes | Yes (frame selection) | Plug-in gains on open models (numbers not checked here) |
| BOLT | 2025 (CVPR) | [arXiv 2503.21483](https://arxiv.org/html/2503.21483v1) | Compares uniform, top-K, watershed, inverse transform sampling from query-frame similarity; ITS wins | Yes | Yes (frame selection) | Video-MME 53.8 to 56.1, MLVU 58.9 to 63.4 (arXiv abstract; CVPR abstract gives different baseline; unverified) |
| QCA | 2026 | [arXiv 2607.00983](https://arxiv.org/html/2607.00983v1) | Query- and content-aware keyframe selection | Yes | Yes (frame selection) | 67.8 on LongVideoBench at 128 frames vs GPT-4o 66.7 at 256 (unverified snippet) |
| FOCUS (keyframes) | ICLR 2026 | [arXiv 2510.27280](https://arxiv.org/pdf/2510.27280) | Model-agnostic keyframe selection processing under 2% of frames | Yes | Yes, tested with GPT-4o | Gains on 4 MLLMs (exact numbers unverified) |
| NullTok | 2026 (Nov) | [arXiv 2611.23881](https://arxiv.org/html/2611.23881v1) | Token-level selection with an empirical-null p-value test, dedup, joint frame-token allocation | Yes | No (token level) | +1.2 to +6.3 over uniform at 64 frame-equivalents; does not beat best baseline everywhere |
| Query-aware vs query-agnostic pruning | 2026 (Nov) | [arXiv 2611.25537](https://arxiv.org/abs/2611.25537) | Controlled study of 21 pre-LLM token selection principles | Yes | Principles transfer; study is token level | Query-agnostic coverage competitive or better; raw question-embedding relevance 8 to 16 points below best |
| AdaAlloc | NeurIPS 2026 | [arXiv 2611.09092](https://arxiv.org/pdf/2611.09092), [project](https://vision.cs.utexas.edu/projects/adaalloc/) | Agentic split of a fixed budget between low-res global coverage and high-res local evidence | Yes | Likely (frames and clips); evaluated on 7 to 8B | Consistent gains at matched budgets; largest on longest videos |
| Visual Token Coding (VTC) | 2026 | [arXiv 2608.28008](https://arxiv.org/html/2608.28008) | I/P-frame structure applied to visual tokens; residual energy picks tokens; codec bitcost sets budgets | Yes | No (token level) | Qwen3-VL-8B at 25% tokens retains 98.3% of accuracy |
| CoPE-VideoLM | 2026 | [arXiv 2602.13191](https://arxiv.org/abs/2602.13191), [project](https://microsoft.github.io/CoPE/) | I-frames as RGB tokens, motion vectors and residuals as compact learned delta-tokens | No (trained encoders) | No | Up to 93% fewer tokens, 86% lower TTFT, accuracy maintained across 14 benchmarks |
| Gemini agentic video mode | 2026 | [Gemini docs](https://aistudio.google.com/docs/video-understanding) | Model navigates the timeline and loads only needed content | N/A (product) | It is the API | "Up to 88% fewer tokens for long-form content" (vendor claim) |
| NumPro (Number It) | CVPR 2025 | [arXiv 2411.10332](https://arxiv.org/html/2411.10332v3) | Draws frame numbers on frames so a VLM can ground time | Yes (plus FT variant) | Yes | Large temporal-grounding gains; frame numbers beat timestamps on ActivityNet (supplement) |
| TimeMarker | 2024 | [arXiv 2411.18211](https://arxiv.org/html/2411.18211v1) | Inserts "Second{i}" text tokens before each frame's visual tokens | No (trained model) | Idea transfers as text | Strong temporal localization (model-specific) |
| LLoVi | 2023; ACL 2024 | [arXiv 2312.17235](https://arxiv.org/html/2312.17235v3) | Dense 1-second clip captions, then an LLM answers | Yes | Yes (text only) | 50.3% EgoSchema full; GPT-4 on captions 61.2% on subset; ground-truth captions +10.8 |
| VideoAgent (Stanford) | 2024 | [arXiv 2403.10517](https://arxiv.org/pdf/2403.10517) | LLM agent iteratively requests frames, which are captioned | Yes | Yes | 54.1% EgoSchema full with 8.4 frames on average, about 20x fewer than LLoVi |
| VideoTree | CVPR 2025 | [arXiv 2405.19209](https://arxiv.org/abs/2405.19209v3) | Query-adaptive hierarchical keyframe tree, captions to LLM | Yes | Yes | (Numbers not checked here) |
| Deep Video Discovery | NeurIPS 2025 | [arXiv 2505.18079](https://arxiv.org/abs/2505.18079) | Agentic search with tools over a multi-granular clip database | Yes | Yes | 74.2% on LVBench, 76.0% with transcripts |
| LVNet (Too Many Frames) | 2024 | [arXiv 2406.09396](https://arxiv.org/html/2406.09396) | Hierarchical keyframe selector, GPT-4o reasoner | Yes | Yes | (Numbers not checked here) |
| Zoom-Refine, ViCrop ("MLLMs know where to look") | 2025 | [arXiv 2506.21710](https://arxiv.org/html/2506.21710v2), [arXiv 2502.17422](https://arxiv.org/html/2502.17422v1) | Training-free crop-and-zoom on images using model attention or predicted boxes | Yes | Zoom-Refine yes; ViCrop needs attention maps | Image-only; shows crops help fine detail (numbers not checked) |
| Temporal Search | 2025 | [arXiv 2507.02946](https://arxiv.org/html/2507.02946v1) | Iteratively zooms in on time intervals | Yes | Yes | (Numbers not checked here) |
| RAPID | 2026 (Nov) | [arXiv 2611.30557](https://arxiv.org/abs/2611.30557) | Uses bitstream reference structure and random access points to decode and pre-select frames cheaply | Not stated | Pre-processing only | Up to 3.7x decode speedup, 4.9x TTFT on hour-long videos |

## 1. Token reduction for video VLMs

**Frame selection.** The query-aware, training-free line is mature. AKS optimizes relevance plus coverage ([CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_Adaptive_Keyframe_Sampling_for_Long_Video_Understanding_CVPR_2025_paper.html)); BOLT found inverse transform sampling over query-frame similarity beats top-K and uniform ([arXiv 2503.21483](https://arxiv.org/html/2503.21483v1)); Q-Frame adds per-frame resolution choice and is one of few papers that runs on GPT-4o ([arXiv 2506.22139](https://arxiv.org/html/2506.22139v1)); QCA, FOCUS, MaxInfo, MarKey, NullTok and others followed in 2025 to 2026 ([QCA](https://arxiv.org/html/2607.00983v1), [FOCUS](https://arxiv.org/pdf/2510.27280), [MaxInfo](https://openaccess.thecvf.com/content/WACV2026/papers/Li_MaxInfo_A_Training-Free_Key-Frame_Selection_Method_Using_Maximum_Volume_for_WACV_2026_paper.pdf), [MarKey](https://arxiv.org/pdf/2609.15408)). A known failure mode: pure top-score selection collapses onto one narrow interval, which is why AKS and others enforce coverage ([RIDGE discussion](https://arxiv.org/pdf/2608.29958)). Selectors also pay a hidden cost: they decode and score a candidate pool much larger than the final budget ([RAPID](https://arxiv.org/abs/2611.30557)). An encode-once format amortizes that cost across all questions and budgets, which is a real, if modest, advantage.

**Token merging and pruning.** FastV prunes text-irrelevant tokens at shallow LLM layers; VisionZip reduces redundancy in the vision encoder; DyCoke merges tokens across frames and prunes the KV cache; FrameFusion merges and prunes across shallow layers; PruneVid clusters tokens and keeps query-relevant ones; LongVU uses cross-modal queries and inter-frame dependencies (descriptions from the [FastVID related work](https://arxiv.org/html/2503.11187v2); arXiv IDs 2403.06764, 2412.04467, 2411.15024, 2501.01986, 2412.16117, 2410.17434 were not opened individually in this session). Codec-structured variants are now common: VTC ([2608.28008](https://arxiv.org/html/2608.28008)), AdaCodec ([2606.02569](https://arxiv.org/html/2606.02569v1)), RESUME ([2609.39563](https://arxiv.org/pdf/2609.39563)), codec-guided pruning ([2610.12959](https://arxiv.org/html/2610.12959)), CodecSight ([2604.06036](https://arxiv.org/pdf/2604.06036)). **None of these is usable with a closed API**, because they act on visual tokens or KV cache inside the model. They matter here as evidence that I/P-frame style "send the keyframe, then only what changed" preserves accuracy: VTCdy keeps 98.3% of Qwen3-VL-8B accuracy at 25% of tokens ([VTC](https://arxiv.org/html/2608.28008)).

**Closed API models.** The only knobs are which images, at what resolution, in what order, with what text. Methods that fit: frame selection (Q-Frame, FOCUS, LVNet tested on GPT-4o), text side-channels (Video-RAG, LLoVi), agents (VideoAgent, Deep Video Discovery). The cost model per provider:

- Claude: an image costs `ceil(width/28) x ceil(height/28)` visual tokens; standard tier caps at 1,568 px long edge and 1,568 tokens, high-resolution tier (Claude 4.7 and later) at 2,576 px and 4,784 tokens; up to 600 images per request; no video input ([Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)). A 448 x 252 frame costs 16 x 9 = 144 tokens; a 1920 x 1080 frame costs 2,691 on the high-resolution tier.
- Gemini static mode: 1 fps by default, 258 tokens per frame (66 at low media resolution), about 300 tokens per second of video at default or about 100 at low, plus 32 tokens per second of audio; custom fps in (0, 24] and clipping ([Gemini video docs](https://aistudio.google.com/docs/video-understanding)). The media-resolution page gives different numbers for Gemini 3 and 4: 70 tokens per frame at low or medium, 280 at high (for OCR-heavy video), and 25 audio tokens per second ([Gemini media resolution](https://aistudio.google.com/docs/media-resolution)). Record the exact model and setting; the figures differ by model generation.
- Gemini 2.5 Pro: low media resolution scored 84.7% vs 85.2% on Video-MME, and fits about 6 hours of video in 2M tokens ([Google blog](https://developers.googleblog.com/en/gemini-2-5-video-understanding/)). **This is the most important single number for the project**: Gemini already loses only about half a point at roughly a quarter of the tokens, so "fewer tokens than Gemini default" is an easy bar and "fewer tokens than Gemini low" is the real one.

## 2. Replacing pixels with text

- **Video-MME subtitles** (Gemini 1.5 Pro, GPT-4o): overall 75.0 to 81.3 and 71.9 to 77.2; on long videos 67.4 to 77.4 and 65.3 to 72.1. Audio instead of subtitles gave Gemini 75.0 to 79.4. The paper says subtitles generally help more than raw audio ([Video-MME Table 4 and 5](https://arxiv.org/html/2405.21075v3)). Weaker models gain little or nothing (Qwen-VL-Max -0.1).
- **LongVideoBench** (interleaved subtitles): subtitles only 44.6 (GPT-4o) and 43.0 (Gemini 1.5 Pro); frames only 60.6 and 62.9; both 66.7 and 63.9. "Removing them and only using the subtitles lead to much worse results for all models" ([LongVideoBench Table 6](https://arxiv.org/html/2407.15754)).
- **Video-RAG**: about 2K tokens of retrieved OCR/ASR/detection text beats about 3K tokens of full subtitles on every one of seven open models; ASR drives general and long-video gains, DET drives counting and spatial, OCR drives text questions ([Video-RAG](https://arxiv.org/html/2411.13093v4)). This is the closest published analogue of the codec's text and speech tracks, and it is a mandatory comparison.
- **Caption-then-LLM** (LLoVi, VideoAgent, VideoTree): competitive on EgoSchema, with caption quality as the bottleneck; ground-truth captions add 10.8 points in LLoVi ([LLoVi](https://arxiv.org/html/2312.17235v3), [VideoAgent](https://arxiv.org/pdf/2403.10517)). These predate strong native-video API models.
- **How much is answerable without vision.** VBenchComp classifies questions as answerable from prior knowledge / semantic (survives shuffling) / temporal (fails when shuffled): Video-MME 31.2 / 30.0 / 13.7%, EgoSchema 26.6 / 36.4 / 9.0%, NExT-QA 34.8 / 37.6 / 8.8%, MLVU 28.6 / 29.6 / 17.6%, LongVideoBench 27.2 / 23.0 / 17.6% ([VBenchComp](https://arxiv.org/html/2505.14321v1)). Blind GPT-4-Turbo scored 30.8 on EgoSchema full against 20.0 random ([TOPA](https://arxiv.org/pdf/2405.13911)). On TVBench, text-only and single-frame GPT-4o and Gemini 1.5 Pro are at chance by design ([TVBench](https://arxiv.org/html/2410.07752v2)).
- **OCR in video is still weak.** Best model on MME-VideoOCR (Gemini 2.5 Pro) reaches 73.7%, with failures on cross-frame text integration ([MME-VideoOCR](https://arxiv.org/html/2505.21333v2)). This supports the codec's exact-text track.

Takeaway: a text track is worth roughly 5 to 10 points on speech-heavy, long videos for strong models, and nearly nothing on egocentric or silent video. Text alone is about 15 to 20 points worse than frames alone on LongVideoBench.

## 3. Crops and explicit timestamps

- **Crops.** Training-free crop-and-zoom is established for images: ViCrop uses the model's own attention to choose crops ([2502.17422](https://arxiv.org/html/2502.17422v1)); Zoom-Refine has the model predict a box and re-answer on the crop ([2506.21710](https://arxiv.org/html/2506.21710v2)); AdaFocus warns about redundancy from indiscriminate cropping (per the same search; not opened). For video, AdaAlloc splits budget between low-res global frames and high-res local evidence ([AdaAlloc](https://vision.cs.utexas.edu/projects/adaalloc/)), and Q-Frame varies per-frame resolution ([Q-Frame](https://arxiv.org/html/2506.22139v1)). I found no published method that sends *changed-region* crops (motion or pixel-difference driven) as separate images to a closed API model. The nearest are the token-level codec methods in section 1. Anthropic's guidance cautions against "cropping out key visual context solely to enlarge the text" ([Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)), which argues for always pairing a crop with a low-res parent keyframe and its box coordinates.
- **Timestamps.** NumPro overlays frame numbers and improves temporal grounding training-free, and found frame numbers beat timestamps on ActivityNet ([NumPro](https://arxiv.org/html/2411.10332v3), [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wu_Number_it_Temporal_CVPR_2025_supplemental.pdf)). TimeMarker inserts "Second{i}" text before each frame ([TimeMarker](https://arxiv.org/html/2411.18211v1)). Gemini's native path already adds a timestamp every second and supports MM:SS references ([Gemini docs](https://aistudio.google.com/docs/video-understanding)), so timestamps are an advantage over naive Claude frame lists, not over Gemini native.

## 4. Learned video tokenizers (context only)

Trained alternatives that a stage-1, training-free codec will not use: MAGVIT-v2's shared image/video tokenizer ([2310.05737](https://arxiv.org/html/2310.05737v2)); Matryoshka Multimodal Models' nested coarse-to-fine visual token sets, the learned version of "truncate anywhere" ([2405.17430](https://arxiv.org/html/2405.17430v2)); CoPE-VideoLM's learned codec-primitive delta tokens ([2602.13191](https://arxiv.org/abs/2602.13191)); LLaVA-OneVision-2's codec-stream tokenizer with adaptive GOPs and saliency-packed canvases ([2605.25979](https://arxiv.org/pdf/2605.25979)). Not opened this session: LLaMA-VID (2 tokens per frame, arXiv 2311.17043) and NVIDIA Cosmos Tokenizer (github.com/NVIDIA/Cosmos-Tokenizer); treat as unverified pointers. These show the ceiling: with training, 90%+ token reduction at equal accuracy is reported. Without model access, that headroom is not available.

## 5. Rate-distortion and codecs for machines

- **MPEG-AI VCM / FCM.** Video Coding for Machines (pixel domain, task-aware tools) and Feature Coding for Machines (intermediate features, split inference, packed into VVC) target bitrate on the wire for fixed downstream vision models such as detectors ([overview 2512.10230](https://arxiv.org/html/2512.10230v1), [FCM](https://arxiv.org/html/2512.09232v1), [ITU 2022 slides](https://www.itu.int/en/ITU-T/Workshops-and-Seminars/2022/0118/Documents/Yuan%20Zhang.pdf)). One early contribution reported 40.5% BD-rate gain over VVC on Cityscapes with Faster R-CNN (same slides).
- **How this project differs.** VCM's rate is bits and its distortion is a fixed task metric (mAP); the consumer is a fixed network. Here the rate is billed tokens of a general LLM, the distortion is open-ended QA accuracy, the payload mixes modalities (pixels and text), and the decoder is a closed model whose tokenizer you cannot change. The analogy to progressive image coding (embedded bitstream, truncate anywhere) is apt, and two 2026 papers already make the rate-distortion framing explicit inside open models: Memryoshka (Lagrangian price per bit, nested codes) and RDTok (query-independent RD allocation, cited as concurrent by Memryoshka; not opened) ([Memryoshka](https://arxiv.org/html/2611.35456)). Lembas uses water-filling, the classic RD allocation tool, over frames plus subtitles ([Lembas](https://arxiv.org/html/2611.32938v1)). MEC names the "one ranking, any budget" property ([MEC](https://arxiv.org/abs/2608.05707)).

## What is already known

- Uniform sampling is a strong baseline; training-free selectors beat it by about 1 to 6 points at matched budgets on open models, more at low budgets and on long videos ([NullTok](https://arxiv.org/html/2611.23881v1), [MEC](https://arxiv.org/abs/2608.05707), [Lembas](https://arxiv.org/html/2611.32938v1)).
- Query-aware selection helps most at tight budgets and on needle-style questions; naive question-embedding relevance can hurt badly; coverage matters ([2611.25537](https://arxiv.org/abs/2611.25537)).
- Closed models keep improving with more frames where open models saturate around 16 ([LongVideoBench](https://arxiv.org/html/2407.15754)), so for API models "fewer frames" has a real accuracy cost unless the frames are chosen well.
- Text (subtitles, ASR, OCR) adds 5 to 10 points on long, speech-heavy videos and is cheap: about 2 to 3K tokens per video in Video-RAG ([Video-RAG](https://arxiv.org/html/2411.13093v4)).
- A quarter to a third of popular benchmark questions do not need the video ([VBenchComp](https://arxiv.org/html/2505.14321v1)).
- Gemini native video is already token-efficient at low media resolution with almost no accuracy loss ([Google blog](https://developers.googleblog.com/en/gemini-2-5-video-understanding/)) and now has an agentic mode ([Gemini docs](https://aistudio.google.com/docs/video-understanding)).

## Where the gap is for this project

Be direct about novelty: **the progressive "one ranking, any budget" idea is published (MEC, Aug 2026), budgeted allocation across frames plus subtitles is published (Lembas, Nov 2026), RD-framed nested video memory is published (Memryoshka, Nov 2026), and OCR/ASR text side-channels are published (Video-RAG).** A reviewer who knows the area will name these.

What still appears open, as of this survey:

1. **Query-agnostic encode once.** MEC, Lembas, Q-Frame, AKS, BOLT all re-rank per question. A format that is ranked once at encode time, cached, and cut at render time without seeing the question is different in system terms (amortized cost, cacheable, shippable as a file). The 2611.25537 study suggests it will not be much worse than query-aware ranking at moderate budgets. That claim needs its own measurement.
2. **One ranking across modalities.** Published allocators handle frames, or frames plus subtitles. A single ranked stream mixing shot keyframes, changed-region crops, OCR lines, and ASR segments, each with a per-model token cost, is not something I found.
3. **Changed-region crops as first-class elements for closed APIs.** Codec-structured methods work inside open models. Sending only the changed patch at full resolution to Claude or Gemini, with its parent keyframe, is untested in what I found.
4. **A full accuracy-vs-billed-tokens curve against Gemini native (default, low, agentic) and Claude frames, at matched billed tokens.** Papers that test API models report one or two operating points (Q-Frame at 8 frames; Video-MME at fixed frames). Nobody I found publishes the curve, and nobody compares a client-side format to Gemini's own media-resolution and agentic settings.

Realistic framing: this is a systems and evaluation contribution (format, encoder, renderers, honest curves on closed models), not a new selection algorithm. That is still worth doing, and the write-up should cite MEC, Lembas, Memryoshka and Video-RAG up front.

## Design implications

**Ranking signals (query-agnostic, encode time).**

- Shot boundaries first: one keyframe per shot guarantees coverage, which the pruning study says to "preserve by default" ([2611.25537](https://arxiv.org/abs/2611.25537)). Order shots coarse to fine in time (e.g., bisection order) so any prefix covers the whole video, as MEC's later prefixes and AKS's bin splitting do ([MEC](https://arxiv.org/abs/2608.05707), [AKS](https://ar5iv.labs.arxiv.org/html/2502.21271)).
- Novelty or residual energy against what is already in the prefix (marginal gain, not absolute score), which is what VTC's residual criterion and MarKey's marginal utility capture ([VTC](https://arxiv.org/html/2608.28008), [MarKey](https://arxiv.org/pdf/2609.15408)).
- Text density and text novelty for OCR elements; speech is cheap per unit of information and should rank high on speech-heavy content (Video-MME long-video gains). Deduplicate OCR across frames (MME-VideoOCR failure mode).
- Redundancy penalty across modalities: a slide whose text is already in the OCR track needs less pixel budget; Lembas models exactly this diminishing value ([Lembas](https://arxiv.org/html/2611.32938v1)).
- Optional stage-2 query-aware re-rank (CLIP or SigLIP similarity, with query decomposition rather than raw question embedding, per [2611.25537](https://arxiv.org/abs/2611.25537)) to measure what encode-once gives up.

**Rendering.**

- Put a text timestamp before every element (TimeMarker style) and consider a burned-in frame number on images (NumPro style); test both.
- Always send a crop with its parent keyframe at low resolution and its box, per Anthropic's guidance on context.
- Count tokens with the provider's own formula (Claude: ceil(w/28) x ceil(h/28); Gemini: per-frame plus per-second audio), and report billed input tokens from the API response, not estimates.

**Baselines a reviewer will demand, at matched billed tokens.**

1. Uniform frames on Claude, sweeping both frame count and resolution (the budget can be spent on more small frames or fewer large ones).
2. Uniform frames plus full ASR transcript (the "just add subtitles" baseline that captures most text gains).
3. Gemini native video at default and low media resolution, with custom fps to hit the same token count; plus Gemini agentic mode.
4. The same codec rendering sent to Gemini, to separate format effects from model effects.
5. One query-aware frame selector at the same budget (Q-Frame or AKS-style CLIP scoring; both training-free and API-compatible).
6. Video-RAG-style retrieved OCR/ASR text plus uniform frames.
7. Blind (question only) and text-only (transcript plus OCR, no images) floors.

**Mandatory comparisons and controls.**

- Accuracy-vs-tokens curves with confidence intervals, and area under the curve over a stated token range; the claim is "beats X at budget B", so show where the curves cross.
- Ablations by track: drop keyframes, crops, OCR, ASR, timestamps one at a time.
- Report on the VBenchComp-style subsets (prior-knowledge, semantic, temporal) or at least subtract a blind baseline, so gains are not language prior.
- Use your own ASR for all arms. Video-MME's "with subtitles" setting uses provided subtitles; mixing them with Whisper output confounds the comparison.
- Include at least one benchmark with little speech (EgoSchema) and one OCR-heavy one (MME-VideoOCR), so the result is not only a transcript effect.
- Report encode cost (wall time, local compute) and amortize it per question.

## Expected-accuracy reference numbers

| Benchmark | Model and setting | Accuracy | Source |
|---|---|---|---|
| Video-MME overall, no subs / subs | Gemini 1.5 Pro (1 fps; 0.5 fps long) | 75.0 / 81.3 | [Video-MME](https://arxiv.org/html/2405.21075v3) |
| Video-MME overall, no subs / subs | GPT-4o (384 frames) | 71.9 / 77.2 | same |
| Video-MME long, no subs / subs | Gemini 1.5 Pro; GPT-4o | 67.4 / 77.4; 65.3 / 72.1 | same |
| Video-MME overall, with audio | Gemini 1.5 Pro | 79.4 | same |
| Video-MME | Gemini 2.5 Pro, low vs default media resolution | 84.7 vs 85.2 | [Google blog](https://developers.googleblog.com/en/gemini-2-5-video-understanding/) |
| Video-MME, no subs / subs | GPT-4o, 8 uniform frames to 8 Q-Frame frames | 61.9 to 63.8 / 64.5 to 66.5 | [Q-Frame](https://arxiv.org/html/2506.22139v1) |
| Video-MME | LLaVA-Video-72B + Video-RAG (64 frames) | 77.4 | [Video-RAG](https://arxiv.org/html/2411.13093v4) |
| LongVideoBench val, frames 8 / 16 / 32 / 64 / 128 / 256 | GPT-4o | 53.3 / 58.0 / 58.5 / 62.0 / 63.5 / 66.7 | [LongVideoBench Table 5](https://arxiv.org/html/2407.15754) |
| same | Gemini 1.5 Pro | 51.0 / 52.7 / 55.2 / 58.6 / 61.9 / 64.0 | same |
| LongVideoBench val, subs only / frames only / both | GPT-4o | 44.6 / 60.6 / 66.7 | [LongVideoBench Table 6](https://arxiv.org/html/2407.15754) |
| same | Gemini 1.5 Pro | 43.0 / 62.9 / 63.9 | same |
| LongVideoBench | GPT-4o, 8 frames uniform to Q-Frame | 53.3 to 58.6 | [Q-Frame](https://arxiv.org/html/2506.22139v1) |
| Video-MME / LVB / MLVU, 64 frame-equivalents | Qwen3-VL-8B uniform | 66.6 / 61.9 / 68.6 | [NullTok](https://arxiv.org/html/2611.23881v1) |
| EgoSchema full | VideoAgent (8.4 frames avg); LLoVi | 54.1; 50.3 | [VideoAgent](https://arxiv.org/pdf/2403.10517), [LLoVi](https://arxiv.org/html/2312.17235v3) |
| EgoSchema full | Blind GPT-4-Turbo; random | 30.8; 20.0 | [TOPA](https://arxiv.org/pdf/2405.13911) |
| EgoSchema | GPT-4o | 72.2 (self-reported, unverified aggregator) | [llm-stats](https://llm-stats.com/benchmarks/egoschema) |
| EgoSchema | Gemini 1.5 Pro, single central frame | 51 (third-party, unverified snippet; likely EgoTempo) | [EgoTempo](https://arxiv.org/html/2503.13646v1) |
| LVBench | Deep Video Discovery; with transcripts | 74.2; 76.0 | [DVD](https://arxiv.org/abs/2505.18079) |
| LvBench (different benchmark), frames 10 / 100 / 384 | GPT-4o | 52.8 / 62.5 / 67.3 (unverified snippet) | [LvBench](https://arxiv.org/pdf/2312.04817) |
| MME-VideoOCR | Gemini 2.5 Pro (best of 18) | 73.7 | [MME-VideoOCR](https://arxiv.org/html/2505.21333v2) |
| NExT-QA | GPT-4o zero-shot | Not found; do not cite a number | n/a |
| Any benchmark | Claude, native video | Not applicable: Claude takes images and text only | [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision) |

Frame-count behavior on other benchmarks: on EgoTempo the largest gain is from 1 to several frames, with weaker models plateauing around 16 to 32 frames while Gemini keeps improving ([EgoTempo](https://arxiv.org/pdf/2503.13646)); VideoZeroBench saw peaks at 96 frames (secondary, unverified; [2604.01569](https://arxiv.org/pdf/2604.01569)).

Implication for the hypothesis: on LongVideoBench, GPT-4o gains 13 points from 8 to 256 frames. A codec that gets most of that gain at the token cost of about 16 to 32 frames, on a modern Claude model, would be a meaningful result. Beating Gemini 2.5 or later at its low media resolution (roughly 66 to 70 tokens per frame at 1 fps) is the harder test, and the honest outcome may be "wins on text-heavy and long videos at low budgets, loses or ties elsewhere".

## Not verified in this session

- BOLT exact numbers (arXiv and CVPR abstracts disagree on baseline).
- QCA, FOCUS, AdaFocus, LvBench and VideoZeroBench figures came from search snippets.
- MEC's evaluated models and benchmarks (abstract only; full text not retrieved).
- FastV, VisionZip, DyCoke, FrameFusion, PruneVid, LongVU, LLaMA-VID, Cosmos Tokenizer, RDTok: arXiv IDs or descriptions came from secondary sources; primary pages not opened.
- GPT-4o EgoSchema 72.2 is self-reported on an aggregator.
- Gemini per-frame token counts differ between two Google doc pages (258/66 vs 70/280) by model generation; confirm against the model actually used.
