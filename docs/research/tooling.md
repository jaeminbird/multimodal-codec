# Tooling research: model-native video codec on Windows 11 + RTX 2080

Date: 2026-12-01. Scope: what runs on this machine for the encoder, the local VLM eval tier, and packaging. Investigation only; nothing was installed.

Conventions: "Verified" means read from a primary source (model card, paper table, official docs, PyPI/PyTorch index) on 2026-12-01. "Unverified" means plausible but not confirmed against a primary source, or a number that must be measured on this machine. No throughput numbers for this GPU were found; all speed figures below are either from other hardware (labelled) or marked "measure".

---

## 1. Machine inventory (observed 2026-12-01)

| Item | Finding | How checked |
|---|---|---|
| Default Python | 3.14.6 (`C:\Python314`) | `python --version` |
| Other interpreters | uv-managed CPython 3.10.22, 3.11.17, 3.13.17, 3.14.7, 3.15.2; Astral 3.12.15; miniconda 3.12.9 | `py -0`, `uv python list --only-installed` |
| uv | 0.13.5 (2026-10-21), on PATH | `uv --version` |
| GPU | GeForce RTX 2080, 8192 MiB, WDDM, 710 MiB already used by the desktop (Steam, Edge WebView, NVIDIA overlay) | `nvidia-smi` |
| Driver | 610.88, CUDA UMD 13.3 (driver supports CUDA 13.x runtimes up to 13.3; 12.x runtimes also run) | `nvidia-smi` |
| CUDA toolkit (nvcc) | Not installed (no `nvcc`, no `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA`) | `nvcc --version` |
| ffmpeg | 7.0.2 essentials build (gyan.dev) at `C:\Tools\ffmpeg\bin`; built with libx264/x265, libwebp, libvmaf, nvdec/nvenc/cuvid | `ffmpeg -version` |
| torch | Not installed in the default interpreter | `import torch` fails |
| Relevant packages present (default interpreter) | numpy 2.5.1, pillow 12.3.0, matplotlib 3.11.2, scikit-learn 1.9.0. No opencv, av, transformers, anthropic, google-genai, faster-whisper, onnxruntime | `pip list` |
| PDF tools | `pdftotext` (mingw64), PyMuPDF importable | incidental |
| Disk E: | 466 GB total, 384 GB used, **83 GB free** (83% used) | `df -h /e` |
| WSL2 | Only `docker-desktop` and `Containerlab` distros (both stopped). **No Ubuntu distro installed**, so "WSL2 with CUDA" would need `wsl --install -d Ubuntu-24.04` first | `wsl -l -v` |

Implications:
- 8 GB minus ~0.7 GB desktop use leaves roughly 7.3 GB for a model. Close Steam/overlays during eval runs.
- No CUDA toolkit is needed for anything recommended below: PyTorch, CTranslate2, onnxruntime-gpu and the llama.cpp release zips all ship or download their own CUDA runtime DLLs. A toolkit is only needed for source builds (llama-cpp-python, bitsandbytes from source).
- 83 GB free on E: is enough for models (each recommended GGUF is 3-6 GB) but not for a careless Video-MME download plus intermediate frames. Video-MME videos total is large (unverified exact size; check the dataset card before downloading); budget disk explicitly and write intermediates as WebP.

---

## 2. Local VLM for the scale tier

### 2.1 Candidates and reported video scores

All numbers are as reported by the model authors (not reproduced). Video-MME is "w/o subtitles" unless noted. Frame counts and eval settings differ between reports, so cross-row comparison is approximate.

| Model | Params | Video-MME (w/o sub) | MVBench | Source | Fits 8 GB on Turing? |
|---|---|---|---|---|---|
| Qwen3.5-4B (Feb/Mar 2026) | 4B LM (5B incl. vision per safetensors) | 76.9 (w/ sub 83.5) | 71.2 | [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) | GGUF Q4/Q8 yes; HF fp16 8.4 GB no |
| Qwen3.5-9B | 9B | 78.4 (w/ sub 84.5) | 74.4 | [same card](https://huggingface.co/Qwen/Qwen3.5-4B) | Q4 only, tight; unverified |
| **Qwen3-VL-4B-Instruct** | 4B | **69.3** | **68.9** | [Qwen3-VL tech report, Table 4](https://arxiv.org/abs/2511.21631) | Yes (GGUF Q8_0 4.28 GB / Q4_K_M 2.5 GB) |
| Qwen3-VL-8B-Instruct | 8B | 71.4 | 68.7 | [Table 4](https://arxiv.org/abs/2511.21631) | Q4_K_M 5.03 GB + mmproj 0.75-1.16 GB: tight, little room for KV |
| Qwen3-VL-2B-Instruct | 2B | 61.9 | 61.7 | [Table 4](https://arxiv.org/abs/2511.21631) | Yes, even fp16 |
| InternVL3.5-4B | 4B | 65.4 (w/ sub 68.6) | 71.2 | [InternVL3.5 paper, Table 9](https://arxiv.org/html/2508.18265v2) | Yes with quantization |
| InternVL3.5-2B | 2B | 58.4 | 65.9 | [Table 9](https://arxiv.org/html/2508.18265v2) | Yes |
| InternVL3.5-8B | 8B | 66.0 | 72.1 | [Table 9](https://arxiv.org/html/2508.18265v2) | Q4 only |
| Qwen2.5-VL-3B-Instruct | 3B | 61.5 (w/ sub 67.6) | 67.0 | [model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | Yes |
| Qwen2.5-VL-7B-Instruct | 7B | 65.1 (w/ sub 71.6) | 69.6 | [InternVL3.5 Table 9 comparison row](https://arxiv.org/html/2508.18265v2) | Q4 only |
| SmolVLM2-2.2B-Instruct | 2.2B | 52.1 | 46.3 | [model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct), [paper](https://arxiv.org/abs/2504.05299) | Yes, fp16 |
| Gemma 4 E2B / E4B | 2.3B / 4.5B effective | Not reported on the main card | Not reported | [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4) | Unverified; note the Turing shared-memory failure in vLLM below |
| LLaVA-OneVision 0.5B/7B, Phi-4-multimodal, Gemma 3 4B | - | Not checked in this pass (unverified) | - | - | - |

Read of the table:
- At the size that comfortably fits, the 2025-2026 Qwen generations lead. Qwen3.5-4B reports the highest numbers, but the card says thinking mode is the default and does not say which mode produced the table; for thousands of MCQ items you want non-thinking, so expect lower than the card (unverified by how much).
- SmolVLM2 is far behind; only useful as a fast smoke-test model.

### 2.2 Serving options on Windows + Turing

| Route | Status on this machine | Notes |
|---|---|---|
| **llama.cpp `llama-server` (prebuilt Windows CUDA zip)** | Works natively, no compiler, no toolkit | Release b12910 ships `llama-...-bin-win-cuda-12.4-x64.zip` and `...-cuda-13.5-x64.zip` plus matching `cudart-...zip` DLL bundles ([releases](https://github.com/ggml-org/llama.cpp/releases)). Driver reports CUDA 13.3, so **use the CUDA 12.4 build** (13.5 is newer than the driver's 13.3; CUDA minor-version compatibility may still run it, unverified). Qwen3-VL support merged in [PR #16780](https://github.com/ggml-org/llama.cpp/pull/16780) (late Oct 2025). OpenAI-compatible `/v1/chat/completions` accepts `image_url` as base64 data URI, URL, or `file://` path with `--media-path` ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). Multimodal in the server is labelled experimental. `--image-min-tokens` / `--image-max-tokens` control per-image token budget for dynamic-resolution models. |
| llama-cpp-python | Not recommended | PyPI ships only an sdist for 0.3.38 (no Windows wheel), so it compiles locally and needs the CUDA toolkit + MSVC. Vision chat-handler coverage lags the C++ server (unverified for Qwen3-VL). |
| transformers + bitsandbytes 4-bit | Works, slower and fussier | bitsandbytes 0.50.2 ships Windows x86-64 wheels with CUDA 13.0-13.2 targets including sm75 ([install docs](https://huggingface.co/docs/bitsandbytes/en/installation)). Caveats: Turing has no bf16 tensor cores and FlashAttention 2 needs sm80+, so you run fp16 + SDPA; Qwen-VL models have documented fp16 inf/NaN and empty-output failures ([Qwen2-VL fp16 NaN](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/discussions/20), [T4 empty output with AWQ fp16](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/discussions/2)). The Qwen3-VL card recommends flash_attention_2 for multi-image, which is unavailable here ([card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)). Qwen3.5 uses Gated DeltaNet linear attention ([card](https://huggingface.co/Qwen/Qwen3.5-4B)); its fast kernels are Triton-based, which is awkward on native Windows (unverified). |
| AWQ (AutoAWQ) | Not recommended | Same fp16-on-T4 empty-output report as above; AutoAWQ Windows support not checked (unverified). |
| vLLM | WSL2 only | "vLLM does not support Windows natively"; needs compute capability 7.5+ (Turing qualifies); 0.33+ wheels are CUDA 13.0 only; Linux Python 3.11-3.14 ([vLLM GPU install](https://docs.vllm.ai/getting_started/installation/gpu.html)). No FlashAttention on sm75, so it falls back to Triton/other attention backends; a reported Turing failure: models with head_dim 512 (Gemma 4) exceed sm75's 64 KB shared memory in the Triton kernel ([vLLM forum](https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990)). Requires installing an Ubuntu WSL distro first (none present). Batching would raise throughput, but 8 GB leaves little KV room for concurrent multi-image requests. |

**WSL2 verdict:** not the better route for stage 1. llama-server runs natively, avoids a 2nd OS, and keeps the eval single-process-per-GPU. Revisit vLLM in WSL2 only if measured llama-server throughput is the bottleneck.

### 2.3 Recommendation

**Primary: Qwen3-VL-4B-Instruct, official GGUF (`Qwen3VL-4B-Instruct-Q8_0.gguf` 4.28 GB + `mmproj-Qwen3VL-4B-Instruct-F16.gguf` 836 MB), served by llama.cpp `llama-server` Windows CUDA 12.4 build, called over HTTP with the `openai` Python client.** ([GGUF repo](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF), Apache-2.0, no gating.)

Why:
- Best verified video score among models that fit with room for a multi-image context: 69.3 Video-MME / 68.9 MVBench, close to the 8B (71.4 / 68.7) at half the memory ([Table 4](https://arxiv.org/abs/2511.21631)).
- It is an Instruct (non-thinking) checkpoint, so answers are short and cheap; good for thousands of MCQ items.
- Official quantized GGUF from the model authors, no fp16-overflow path through PyTorch, no FA2 dependency, no compiler.
- Same HTTP interface as the cloud renderers, so the bench harness treats "local" as one more OpenAI-style endpoint.

**Challenger to A/B in week 1: Qwen3.5-4B (non-thinking), unsloth GGUF** (`Qwen3.5-4B-Q8_0.gguf` 4.48 GB + `mmproj-F16.gguf` 672 MB, [repo](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)). Higher reported numbers, but: thinking is default (pass `chat_template_kwargs: {"enable_thinking": false}`), llama.cpp vision support for the small Qwen3.5 sizes was not confirmed from a primary source (larger Qwen3.5 sizes are reported working with mmproj on CUDA, [issue 20081](https://github.com/ggml-org/llama.cpp/issues/20081)), and it is a community quantization. Switch only if it wins on a 200-question pilot.

**Fallbacks:** Qwen3-VL-2B (fastest, 61.9), Qwen3-VL-8B Q4_K_M (only with short contexts).

Memory budget (computed, unverified until measured). Qwen3-VL uses 16 px patches with 2x2 merge, so one visual token covers 32x32 px ([preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/preprocessor_config.json)):

| Frame size | Tokens per image (approx.) | 16 frames | 32 frames | 64 frames |
|---|---|---|---|---|
| 448x252 | ~112 | ~1.8k | ~3.6k | ~7.2k |
| 640x360 | ~220 | ~3.5k | ~7k | ~14k |

Note: images sent as separate `image_url` parts are each encoded independently, so they do not get the 2-frame temporal merge that the native video path uses (consequence of `temporal_patch_size: 2`; how llama.cpp handles it is unverified). With Q8_0 weights + F16 mmproj (~5.1 GB) there is ~2 GB left for KV and compute buffers; use `-fa on -ctk q8_0 -ctv q8_0` and `-c 16384`, drop to Q4_K_M if you need 64 frames at 640 px.

Throughput: **no published llama.cpp numbers for an RTX 2080 + Qwen3-VL were found. Measure** prompt-eval tok/s and per-image encode ms with `llama-bench` / server timings on a 20-question pilot, then extrapolate. Two design levers that matter more than the model choice:
1. Put the frames first and the question last in every request, and send all questions for one video consecutively, so the server can reuse the image prefix from its prompt cache (`cache_prompt` is on by default for the server; reuse with multimodal prefixes is unverified, and a multimodal slot-reuse assert has been reported in [issue 22582](https://github.com/ggml-org/llama.cpp/issues/22582)). If reuse fails, batch all MCQs for one video into a single prompt that returns a JSON list of answers.
2. Request `max_tokens` around 8 with `temperature: 0` and parse a single letter; generation cost then becomes negligible next to prefill.

### 2.4 Setup and snippet

Server (PowerShell, after downloading and unzipping both `llama-<tag>-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` into the same folder, e.g. `E:\tools\llama.cpp`):

```powershell
# downloads ~5.1 GB to the HF cache on first run; set HF_HOME to a folder on E: first
$env:HF_HOME = "E:\hf-cache"
E:\tools\llama.cpp\llama-server.exe `
  -hf Qwen/Qwen3-VL-4B-Instruct-GGUF:Q8_0 `
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 `
  --image-max-tokens 256 `
  --host 127.0.0.1 --port 8080 -np 1
```

Recent model cards show the command as `llama serve -hf ...` ([GGUF card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)); check which binary name the release zip ships and run `--help` to confirm flag names (unverified for the current tag).

Client (`pip install "openai>=3.60" pillow`):

```python
import base64, io, re
from pathlib import Path
from PIL import Image
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

def as_data_uri(path: Path, max_side: int = 640, quality: int = 80) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def ask_mcq(frames: list[Path], question: str, options: list[str]) -> str:
    content = [{"type": "image_url", "image_url": {"url": as_data_uri(f)}} for f in frames]
    letters = "ABCDEFGH"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(options))
    content.append({"type": "text", "text":
        f"These are {len(frames)} frames from one video, in time order.\n"
        f"{question}\n{opts}\nAnswer with the option letter only."})
    resp = client.chat.completions.create(
        model="local", messages=[{"role": "user", "content": content}],
        temperature=0, max_tokens=8)
    m = re.search(r"[A-H]", resp.choices[0].message.content or "")
    return m.group(0) if m else "?"
```

Multiple `image_url` parts in one message is the standard OpenAI shape and the path the server's multimodal code is built for, but the server README does not state a per-message image limit (unverified; confirm with a 64-frame request in the pilot).

Transformers fallback (only if you need logits or the native video path). Use fp16 + SDPA, never `flash_attention_2` on this GPU, and check outputs for empty strings / NaNs:

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
mid = "Qwen/Qwen3-VL-4B-Instruct"
model = AutoModelForImageTextToText.from_pretrained(
    mid, device_map="cuda", attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))
proc = AutoProcessor.from_pretrained(mid)
msgs = [{"role": "user", "content": [*({"type": "image", "image": str(p)} for p in frames),
                                     {"type": "text", "text": prompt}]}]
inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
print(proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

(`AutoModelForImageTextToText` and `apply_chat_template(..., return_dict=True)` follow the [Qwen3-VL card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) pattern; the 4-bit + fp16-compute combination on sm75 is unverified for this model.)

---

## 3. Encoder tooling

Python 3.13 assumed (see section 4). Versions are current PyPI releases on 2026-12-01.

| Component | Choice | Why | Install | Gotchas on Windows / Turing |
|---|---|---|---|---|
| Frame decoding | **PyAV** (`av` 19.0.2) | Direct FFmpeg bindings, exact PTS timestamps, seek, audio decode in the same library; abi3 Windows wheel (`cp312-abi3-win_amd64`) bundles its own FFmpeg ([PyPI](https://pypi.org/project/av/)). faster-whisper already uses it for audio ([README](https://github.com/SYSTRAN/faster-whisper)). | `uv add av` | Bundled FFmpeg is separate from your system ffmpeg 7.0.2; that is fine. CPU decode only; enough for keyframe sampling. |
| Decoding alternatives | ffmpeg subprocess: keep for bulk `-vf fps=..,scale=..` extraction and as a debugging oracle. TorchCodec 0.17 has Windows CUDA wheels on the cu132 index (beta per [releases](https://github.com/meta-pytorch/torchcodec/releases)), only worth it if decode is the bottleneck. **Avoid decord** (last release 0.6.0 in 2021, CPU-only Windows wheel, [PyPI](https://pypi.org/project/decord/)) and **torchvision video IO** (deprecated from 0.22, scheduled for removal, [docs](https://docs.pytorch.org/vision/0.23/_sources/io.rst.txt)). | - | `uv add torchcodec` with the cu132 index | TorchCodec requires matching torch build. |
| Shot / scene detection | **PySceneDetect 0.7.3**, `AdaptiveDetector` primary, `ContentDetector` as baseline | Pure Python, CPU, mature; 0.7 adds exact VFR timestamps; `detect(..., backend="pyav")` available since 0.7.1 ([changelog](https://www.scenedetect.com/changelog)). | `uv add "scenedetect>=0.7.3" opencv-python-headless` | 0.7 is a breaking release vs 0.6 (module moves, `FrameTimecode` in detector APIs); most online examples are 0.6. Default backend is still OpenCV. HashDetector/HistogramDetector defaults changed in 0.7.2, so pin thresholds explicitly. |
| Learned shot detection (optional) | TransNetV2 via `transnetv2-pytorch` 1.0.5 | Better on gradual transitions than threshold detectors (claim from the original paper; not re-checked here). | `uv add transnetv2-pytorch` (needs CUDA torch) | Third-party port; the 1.0.0 listing has placeholder metadata ([PyPI](https://pypi.org/project/transnetv2-pytorch/1.0.3/)). Treat as stage 2. |
| Perceptual dedup | **imagehash** 4.3.2 (`phash` for dedup, `dhash` as a fast pre-filter) + **scikit-image** 0.26 `structural_similarity` to confirm near-duplicates | Hash distance is cheap and order-independent; SSIM on downscaled grayscale catches the cases hash misses. | `uv add imagehash scikit-image` | imagehash has not released since Feb 2025 but is pure Python ([PyPI](https://pypi.org/project/ImageHash/)). Run SSIM at e.g. 256 px wide to keep it fast. |
| Changed-region detection | **OpenCV**: `absdiff` on blurred grayscale, threshold, `morphologyEx` close, `connectedComponentsWithStats` (or `findContours`) for boxes | Standard, CPU, fast. | `uv add opencv-python-headless` | Current PyPI release is 5.1.0.95 (OpenCV 5). The core functions above are long-standing, but OpenCV 5 API changes were not reviewed here (unverified); pin `<6`. Use the headless wheel to avoid Qt DLL clashes. |
| OCR | **RapidOCR 3.10** with onnxruntime (CPU) | PaddleOCR models exported to ONNX, no PaddlePaddle install, pure-Python package plus onnxruntime wheel ([repo](https://github.com/RapidAI/RapidOCR)). Engines: ONNX Runtime CPU/GPU, OpenVINO, Paddle, PyTorch. | `uv add rapidocr onnxruntime` | Only third-party Windows timing found: 60 small text-line images (1180x92) in ~18 s with RapidOCR 3.8.1 on the OpenVINO backend vs ~63 s PaddleOCR on a Core Ultra 9 285K ([cnblogs](https://www.cnblogs.com/luoht/p/20026520)); different hardware and backend, so **measure per-frame cost here**. Run OCR only on frames/regions the change detector flags. `onnxruntime` and `onnxruntime-gpu` cannot both be installed in one env. |
| OCR alternatives | PaddleOCR 3.7 (best accuracy but `paddlepaddle` wheels stop at cp313 on Windows, heavy install); EasyOCR 1.7.2 (torch-based, last release Sep 2024); Tesseract via `pytesseract` (needs the separate UB-Mannheim Windows installer, weaker on scene text); docTR 1.2 (torch, fine on Windows); Florence-2 (transformers, OCR + region captions, GPU memory competes with the VLM). Speed per frame for each: unverified. | - | - | - |
| ASR | **faster-whisper 1.2.1** on CUDA, `compute_type="int8_float16"` (or `"float16"`) with `large-v3-turbo`; `distil-large-v3` for English-only | CTranslate2 on compute capability 7.x supports `float16` and `int8_float16` natively; `bfloat16` falls back to float32 below CC 8.0 ([CT2 quantization](https://opennmt.net/CTranslate2/quantization.html)). | `uv add faster-whisper` | CTranslate2 4.9.1 Windows wheels support GPU but need **CUDA 12** cuBLAS DLLs at runtime ([CT2 install](https://opennmt.net/CTranslate2/installation.html)); cuDNN became optional in 4.7 ([releases](https://github.com/OpenNMT/CTranslate2/releases)). Torch cu132 ships CUDA 13 DLLs, which do not satisfy this. Options: `uv add nvidia-cublas-cu12` and `os.add_dll_directory(<site-packages>/nvidia/cublas/bin)` before import (unverified on Windows; faster-whisper documents the pip route for Linux only), or the [Purfview whisper-standalone-win](https://github.com/Purfview/whisper-standalone-win/releases) DLL bundle on PATH (the route faster-whisper's README suggests for Windows). Reference speed (other GPU): large-v2, 13 min audio, RTX 3070 Ti 8 GB: fp16 1m03s / 4.5 GB; int8 59s / 2.9 GB; batched int8 16s / 4.5 GB ([README](https://github.com/SYSTRAN/faster-whisper)). Do not run ASR and the VLM on the GPU at the same time. |
| Image encoding | **Pillow 13**: WebP (`quality=70-80, method=4`) for stored keyframes, JPEG q80 for anything sent to APIs or llama-server | WebP is smaller at equal quality; JPEG is the safest common denominator for VLM inputs (llama.cpp decodes via stb_image, which does **not** list WebP: jpeg/png/tga/bmp/gif per the [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). | already present (12.3); `uv add "pillow>=12"` | Re-encode WebP to JPEG before sending to llama-server. Check that Anthropic/Gemini accept your chosen format (both accept JPEG). |

---

## 4. Packaging

**Use uv** (0.13.5 already installed) with a project-local `.venv` on E:, pinned to **Python 3.13**.

- uv handles the PyTorch CUDA index cleanly with an explicit index plus `tool.uv.sources`, so `torch` never silently resolves to the CPU-only PyPI wheel ([uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)); pip needs a hand-typed `--index-url` every time.
- `uv.lock` gives reproducible bench runs, which matters for a codec eval.
- Python 3.13 over 3.14: everything recommended has 3.14 wheels except `paddlepaddle` (Windows wheels stop at cp313, [PyPI](https://pypi.org/project/paddlepaddle/)) and `torchvision` excludes 3.14.1 specifically; 3.13 keeps every OCR fallback open at no cost. 3.13.17 is already present in uv's cache. `google-genai` needs >= 3.11 and `numpy` 2.5 needs >= 3.12 ([PyPI](https://pypi.org/project/google-genai/)).
- PyTorch: latest is 2.15.0, Windows CUDA wheels on the **cu132** index for cp312-cp315; CUDA 13.x builds still support Turing sm75 (pre-Turing was dropped) ([PyTorch notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)). Driver 610.88 / CUDA 13.3 covers cu132. torch is only needed for the optional transformers fallback and TransNetV2, so it is an extra, not a core dependency.

Proposed `pyproject.toml` (minimum versions = current releases checked on PyPI 2026-12-01, except where an older floor is clearly enough):

```toml
[project]
name = "video-codec"            # placeholder; name with the readme-and-naming playbook
version = "0.1.0"
requires-python = ">=3.12,<3.14"
dependencies = [
  # encoder
  "av>=19.0",
  "numpy>=2.2",
  "pillow>=12.0",
  "opencv-python-headless>=4.10,<6",
  "scenedetect>=0.7.3",
  "imagehash>=4.3.2",
  "scikit-image>=0.25",
  "rapidocr>=3.10",
  "onnxruntime>=1.22",
  "faster-whisper>=1.2.1",
  "ctranslate2>=4.7",          # cuDNN optional from 4.7
  # renderers
  "anthropic>=2.16",
  "google-genai>=3.6",
  # bench (local VLM via llama-server's OpenAI-compatible API)
  "openai>=3.60",
  "httpx>=0.28",
  "pydantic>=2.11",
  "huggingface-hub>=1.0",      # dataset + GGUF downloads
  "tqdm>=4.67",
  # report
  "matplotlib>=3.10",
  "pandas>=2.3",
]

[project.optional-dependencies]
cuda-asr = ["nvidia-cublas-cu12>=12.4"]     # CUDA 12 cuBLAS for CTranslate2 on Windows (unverified route)
torch = [
  "torch>=2.15",
  "transformers>=5.0",
  "accelerate>=1.10",
  "bitsandbytes>=0.50",
  "transnetv2-pytorch>=1.0.5",
]

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu132" }]

[dependency-groups]
dev = ["pytest>=8.4", "ruff>=0.12"]
```

Bootstrap:

```powershell
cd E:\<repo>
uv python pin 3.13
uv sync                       # core
uv sync --extra torch         # only when the transformers fallback or TransNetV2 is needed
```

Latest versions seen on PyPI for reference: anthropic 2.16.0, google-genai 3.6.1, openai 3.62.0, av 19.0.2, opencv-python-headless 5.1.0.95, scenedetect 0.7.3, imagehash 4.3.2, scikit-image 0.26.0, rapidocr 3.10.0, onnxruntime 1.32.0, faster-whisper 1.2.1, ctranslate2 4.9.1, pillow 13.0.0, numpy 2.5.5, matplotlib 3.11.2, pandas 3.1.2, torch 2.15.0 (+cu132 on the PyTorch index), transformers 5.25.0, accelerate 1.16.0, bitsandbytes 0.50.2, vllm 0.34.0 (Linux only), llama-cpp-python 0.3.38 (sdist only). Pull current values with `https://pypi.org/pypi/<name>/json`. Before pinning the renderer SDKs, check model IDs and API surface against the current Anthropic and Gemini docs; this report did not review those SDKs' APIs.

---

## 5. Open items and what the human must do

1. **Download llama.cpp** Windows CUDA 12.4 zip + matching cudart zip from [releases](https://github.com/ggml-org/llama.cpp/releases) into e.g. `E:\tools\llama.cpp` (about a few hundred MB; size unverified).
2. **Set `HF_HOME` to a folder on E:** before pulling GGUFs (~5.1 GB for the primary model, ~5.2 GB for the Qwen3.5-4B challenger). No license acceptance needed for Qwen (Apache-2.0). Gemma models would need the Gemma terms accepted on Hugging Face if added later.
3. **Video-MME / MVBench data**: check each dataset card for license/access terms and download size before pulling; Video-MME may require a request/agreement (unverified). Watch the 83 GB free on E:.
4. **CUDA 12 cuBLAS for faster-whisper on Windows**: choose the pip `nvidia-cublas-cu12` route or the Purfview DLL bundle. No full CUDA toolkit install is needed for the recommended stack.
5. **Close GPU-using apps** (Steam, NVIDIA overlay) during eval runs to recover ~0.7 GB VRAM.
6. **Only if vLLM is wanted later**: `wsl --install -d Ubuntu-24.04` (no Ubuntu distro exists today).
7. **Pilot measurements** to replace every "measure" above: llama-server prompt tok/s and image-encode ms at 16/32/64 frames; whether multimodal prompt-prefix reuse works across questions; max images per request; RapidOCR ms/frame; faster-whisper real-time factor on this GPU; Qwen3-VL-4B vs Qwen3.5-4B (non-thinking) accuracy on 200 questions.

## Sources

- Qwen3-VL Technical Report (Table 4, small-model video rows): https://arxiv.org/abs/2511.21631
- Qwen3-VL-4B-Instruct card: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct ; preprocessor config: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/preprocessor_config.json
- Qwen3-VL GGUF repos: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF , https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF
- Qwen3.5-4B card: https://huggingface.co/Qwen/Qwen3.5-4B ; GGUF: https://huggingface.co/unsloth/Qwen3.5-4B-GGUF
- InternVL3.5 paper (Table 9): https://arxiv.org/html/2508.18265v2
- Qwen2.5-VL-3B card: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- SmolVLM2: https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct , https://arxiv.org/abs/2504.05299
- Gemma 4 model card: https://ai.google.dev/gemma/docs/core/model_card_4
- llama.cpp multimodal docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md ; server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md ; releases: https://github.com/ggml-org/llama.cpp/releases ; Qwen3-VL PR: https://github.com/ggml-org/llama.cpp/pull/16780 ; issues: https://github.com/ggml-org/llama.cpp/issues/20081 , https://github.com/ggml-org/llama.cpp/issues/22582
- vLLM GPU install: https://docs.vllm.ai/getting_started/installation/gpu.html ; Turing shared-memory report: https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990
- fp16 issues: https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/discussions/20 , https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/discussions/2
- bitsandbytes install: https://huggingface.co/docs/bitsandbytes/en/installation
- PyTorch CUDA/arch notice: https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432 ; wheel index: https://download.pytorch.org/whl/cu132/torch/
- uv + PyTorch: https://docs.astral.sh/uv/guides/integration/pytorch/
- faster-whisper: https://github.com/SYSTRAN/faster-whisper ; CTranslate2 quantization: https://opennmt.net/CTranslate2/quantization.html ; install: https://opennmt.net/CTranslate2/installation.html ; releases: https://github.com/OpenNMT/CTranslate2/releases ; Purfview: https://github.com/Purfview/whisper-standalone-win/releases
- PySceneDetect changelog: https://www.scenedetect.com/changelog
- TorchCodec: https://github.com/meta-pytorch/torchcodec/releases ; torchvision IO deprecation: https://docs.pytorch.org/vision/0.23/_sources/io.rst.txt
- RapidOCR: https://github.com/RapidAI/RapidOCR ; Windows benchmark post: https://www.cnblogs.com/luoht/p/20026520
- TransNetV2 PyTorch: https://pypi.org/project/transnetv2-pytorch/1.0.3/
- PyPI JSON for all version numbers: https://pypi.org/pypi/<package>/json (queried 2026-12-01)
