"""Encode a video into a .vcf: run every analyzer independently, rank, write, cache by settings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from pathlib import Path

from codec import __version__
from codec.analyzers.dedup import dedup
from codec.analyzers.ocr import create_ocr_engine, ocr_text_elements
from codec.analyzers.patches import patches
from codec.analyzers.shots import detect_shots, keyframes
from codec.analyzers.speech import load_whisper_with_fallback, transcribe
from codec.container import read_manifest, write_vcf
from codec.elements import MANIFEST_VERSION, Element, Manifest
from codec.imaging import fit_within
from codec.rank import DEFAULT_RANK_RULES, rank
from codec.video import extract_audio_wav, iter_frames, probe

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodeSettings:
    analysis_fps: float = 1.0
    analysis_max_side: int = 1280
    keyframe_max_side: int = 1280
    shot_threshold: float = 27.0
    dedup_max_phash_distance: int = 6
    dedup_ssim_min: float = 0.95
    dedup_max_changed_fraction: float = 0.002
    patch_diff_threshold: int = 25
    patch_min_area_fraction: float = 0.001
    enable_ocr: bool = True
    ocr_min_confidence: float = 0.6
    ocr_min_alnum: int = 2
    ocr_det_max_side: int = 960
    ocr_min_interval_s: float = 1.0
    enable_speech: bool = True
    whisper_model: str = "large-v3-turbo"
    whisper_device: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def settings_hash(self) -> str:
        payload = json.dumps({"encoder_version": __version__, **self.to_dict()}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


DEFAULT_ENCODE_SETTINGS = EncodeSettings()


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _record_failure(
    failures: dict[str, str], analyzer: str, error: Exception, video_path: Path
) -> None:
    failures[analyzer] = _describe(error)
    logger.warning("%s: analyzer %s failed: %s", video_path.name, analyzer, failures[analyzer],
                   exc_info=True)


def _cached_manifest(video_path: Path, out_path: Path, settings: EncodeSettings) -> Manifest | None:
    """Return the cached manifest only if it is current: same settings, same source, no failures."""
    if not out_path.exists():
        return None
    cached = read_manifest(out_path)
    if cached.settings.get("hash") != settings.settings_hash():
        return None
    if cached.failures:
        return None
    if cached.source.get("size_bytes") != video_path.stat().st_size:
        return None
    return cached


def _thin_for_ocr(frames: Sequence, min_interval_s: float) -> list:
    """Keep the first frame, then only frames at least min_interval_s after the last kept one."""
    thinned: list = []
    for frame in frames:
        if not thinned or frame[0] - thinned[-1][0] >= min_interval_s:
            thinned.append(frame)
    return thinned


def _transcribe_video(video_path: Path, speech_model, settings: EncodeSettings) -> list[Element]:
    with tempfile.TemporaryDirectory() as work_dir:
        wav_path = extract_audio_wav(video_path, Path(work_dir) / "audio.wav")
        return transcribe(wav_path, model=speech_model, model_size=settings.whisper_model)


def encode(
    video_path: str | Path,
    out_path: str | Path,
    settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS,
    *,
    force: bool = False,
    speech_model=None,
    ocr_engine=None,
    speech_elements: list[Element] | None = None,
    speech_runtime: dict | None = None,
    speech_failure: str | None = None,
    speech_seconds: float | None = None,
) -> Manifest:
    """Encode one video.

    Speech normally runs here. Callers that transcribe elsewhere (encode_directory with workers > 1
    does it once in the parent) pass `speech_elements` and `speech_runtime`, or `speech_failure`
    (a "Type: message" string) when that transcription failed, plus the `speech_seconds` that
    transcription took.

    stats["encode_seconds"] is the analysis time excluding speech; stats["speech_seconds"] is
    the transcription time (measured here, or the caller's `speech_seconds`; 0 when there was
    no transcription). Their sum is the full encode time.
    """
    video_path, out_path = Path(video_path), Path(out_path)
    if not force:
        cached = _cached_manifest(video_path, out_path, settings)
        if cached is not None:
            return cached
    started = time.perf_counter()
    speech_seconds = speech_seconds or 0.0
    transcribed_here_s = 0.0
    info = probe(video_path)
    analysis_width, analysis_height = fit_within(info.width, info.height, settings.analysis_max_side)
    failures: dict[str, str] = {}
    if speech_failure is not None:
        failures["speech"] = speech_failure
    elements: list[Element] = []
    images = {}

    try:
        shots = detect_shots(video_path, settings.shot_threshold)
        keyframe_elements, keyframe_images = keyframes(video_path, shots, settings.keyframe_max_side)
        elements += keyframe_elements
        images.update(keyframe_images)
    except Exception as error:
        _record_failure(failures, "shots", error, video_path)

    kept = []
    try:
        kept = dedup(
            iter_frames(video_path, settings.analysis_fps, settings.analysis_max_side),
            settings.dedup_max_phash_distance,
            settings.dedup_ssim_min,
            settings.dedup_max_changed_fraction,
        )
    except Exception as error:
        _record_failure(failures, "dedup", error, video_path)

    if "dedup" in failures:
        failures["patches"] = "skipped: dedup failed"
    else:
        try:
            patch_elements, patch_images = patches(
                kept, settings.patch_diff_threshold, settings.patch_min_area_fraction
            )
            elements += patch_elements
            images.update(patch_images)
        except Exception as error:
            _record_failure(failures, "patches", error, video_path)

    if settings.enable_ocr:
        if "dedup" in failures:
            failures["ocr"] = "skipped: dedup failed"
        else:
            try:
                if ocr_engine is None:
                    ocr_engine = create_ocr_engine(settings.ocr_det_max_side)
                elements += ocr_text_elements(
                    _thin_for_ocr(kept, settings.ocr_min_interval_s),
                    settings.ocr_min_confidence,
                    engine=ocr_engine,
                    end_time=info.duration_s,
                    min_alnum=settings.ocr_min_alnum,
                )
            except Exception as error:
                _record_failure(failures, "ocr", error, video_path)

    if speech_elements is not None:
        elements += speech_elements
    elif settings.enable_speech and info.has_audio and speech_failure is None:
        try:
            if speech_model is None:
                speech_model = load_whisper_with_fallback(
                    settings.whisper_model, device=settings.whisper_device
                )
            speech_runtime = getattr(speech_model, "codec_runtime", None)
            speech_started = time.perf_counter()
            try:
                elements += _transcribe_video(video_path, speech_model, settings)
            finally:
                transcribed_here_s = time.perf_counter() - speech_started
                speech_seconds += transcribed_here_s
        except Exception as error:
            _record_failure(failures, "speech", error, video_path)

    manifest = Manifest(
        version=MANIFEST_VERSION,
        source={
            "file": video_path.name,
            "size_bytes": video_path.stat().st_size,
            "duration_s": info.duration_s,
            "fps": info.fps,
            "width": info.width,
            "height": info.height,
            "has_audio": info.has_audio,
            "analysis_width": analysis_width,
            "analysis_height": analysis_height,
        },
        settings={
            **settings.to_dict(),
            "hash": settings.settings_hash(),
            "encoder_version": __version__,
            **({"speech_runtime": speech_runtime} if speech_runtime is not None else {}),
        },
        failures=failures,
        elements=rank(elements, info.duration_s, DEFAULT_RANK_RULES),
        stats={"encode_seconds": round(time.perf_counter() - started - transcribed_here_s, 3),
               "speech_seconds": round(speech_seconds, 3), "kept_frames": len(kept)},
    )
    write_vcf(out_path, manifest, images)
    return manifest


_WORKER: dict = {}


def _init_worker(settings: EncodeSettings, workers: int, ocr_factory=None) -> None:
    """Load this process's OCR engine once. Workers never load Whisper."""
    _WORKER["settings"] = settings
    _WORKER["ocr_engine"] = _load_ocr(settings, max(1, (os.cpu_count() or 1) // workers), ocr_factory)


def _encode_in_worker(video: str, out_path: str, speech: dict) -> dict:
    manifest = encode(video, out_path, _WORKER["settings"], ocr_engine=_WORKER["ocr_engine"], **speech)
    return _stats_row(Path(video), manifest)


def _load_speech(settings: EncodeSettings):
    if not settings.enable_speech:
        return None
    return load_whisper_with_fallback(settings.whisper_model, device=settings.whisper_device)


def _load_ocr(settings: EncodeSettings, threads: int | None = None, factory=None):
    """Build the OCR engine; `factory(det_max_side, threads)` replaces create_ocr_engine (tests)."""
    if not settings.enable_ocr:
        return None
    return (factory or create_ocr_engine)(settings.ocr_det_max_side, threads)


def _stats_row(video: Path, manifest: Manifest) -> dict:
    return {
        "video": video.stem,
        "duration_s": manifest.duration_s,
        "encode_seconds": manifest.stats["encode_seconds"],
        "speech_seconds": manifest.stats.get("speech_seconds", 0.0),
        "failures": dict(manifest.failures),
    }


def _error_row(video: Path, error: BaseException, encode_seconds: float | None = None,
               speech_seconds: float | None = None) -> dict:
    logger.error("%s: encode failed: %s", video.name, _describe(error), exc_info=error)
    return {
        "video": video.stem,
        "duration_s": None,
        "encode_seconds": encode_seconds,
        "speech_seconds": speech_seconds,
        "failures": {"encode": _describe(error)},
        "error": _describe(error),
    }


def _append_stats(stats_path: Path, row: dict) -> None:
    with stats_path.open("a", encoding="utf-8") as stats_file:
        stats_file.write(json.dumps(row) + "\n")


def _parent_speech(pending: list[Path], settings: EncodeSettings) -> Iterator[tuple[Path, dict]]:
    """Yield (video, encode kwargs) one video at a time, transcribing in this process.

    Whisper loads lazily, once, when the first video with audio needs it. A load failure or a
    transcription failure is recorded as that video's "speech" failure and the rest continue.
    A video that was transcribed (or failed while transcribing) also gets "speech_seconds",
    the transcription time excluding the model load.
    """
    model = None
    runtime = None
    load_failure: str | None = None
    loaded = False
    for video in pending:
        speech_started = None
        if not settings.enable_speech:
            yield video, {}
            continue
        try:
            if not probe(video).has_audio:
                yield video, {"speech_elements": []}
                continue
            if not loaded:
                loaded = True
                try:
                    model = load_whisper_with_fallback(settings.whisper_model,
                                                       device=settings.whisper_device)
                    runtime = getattr(model, "codec_runtime", None)
                except Exception as error:
                    load_failure = _describe(error)
                    logger.warning("speech model failed to load: %s", load_failure, exc_info=True)
            if load_failure is not None:
                yield video, {"speech_elements": [], "speech_failure": load_failure}
                continue
            speech_started = time.perf_counter()
            elements = _transcribe_video(video, model, settings)
            yield video, {"speech_elements": elements, "speech_runtime": runtime,
                          "speech_seconds": round(time.perf_counter() - speech_started, 3)}
        except Exception as error:
            failures: dict[str, str] = {}
            _record_failure(failures, "speech", error, video)
            speech = {"speech_elements": [], "speech_runtime": runtime,
                      "speech_failure": failures["speech"]}
            if speech_started is not None:
                speech["speech_seconds"] = round(time.perf_counter() - speech_started, 3)
            yield video, speech


def encode_directory(
    videos_dir: str | Path,
    vcf_dir: str | Path,
    settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS,
    workers: int = 1,
    _ocr_factory=None,
) -> list[dict]:
    """Encode every .mp4 in videos_dir that is not already cached; return one stats row per video.

    `workers` parallelizes the CPU analyzers (OCR, shots, dedup, patches). Speech runs in the
    parent process on the GPU, one video at a time, and each video is handed to the worker pool as
    soon as its transcription is done, so GPU and CPU work overlap. Whisper loads once, lazily,
    when the first video with audio needs it; workers never load Whisper. Each worker uses about
    cpu_count / workers OCR threads.

    Rows are appended to encode_stats.jsonl as each video finishes (completion order when
    workers > 1). Every row has the keys video, duration_s, encode_seconds, speech_seconds and
    failures. In both paths encode_seconds is the analysis time excluding speech (shots, dedup,
    patches, OCR, ranking, writing) and speech_seconds is the transcription time (0 for a video
    with no transcription; the Whisper model load is excluded); the full encode time is their
    sum. A video whose encode raises gets duration_s None, failures {"encode": "<Type:
    message>"}, an extra "error" field with the same message, and encode_seconds set to the
    elapsed time (None in the parallel path, where it is not measured) and speech_seconds to
    the parent's transcription time (None in the sequential path); the others continue.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    videos_dir, vcf_dir = Path(videos_dir), Path(vcf_dir)
    vcf_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        video for video in sorted(videos_dir.glob("*.mp4"))
        if _cached_manifest(video, vcf_dir / f"{video.stem}.vcf", settings) is None
    ]
    if not pending:
        return []
    stats_path = vcf_dir / "encode_stats.jsonl"
    rows: list[dict] = []

    def finish(row: dict) -> None:
        _append_stats(stats_path, row)
        rows.append(row)
        if "error" in row:
            logger.info("failed %d/%d %s", len(rows), len(pending), row["video"])
        else:
            logger.info("encoded %d/%d %s in %.1f s", len(rows), len(pending), row["video"],
                        row["encode_seconds"])

    if workers > 1:
        pool_size = min(workers, len(pending))
        futures: dict = {}

        def collect(done) -> None:
            for future in done:
                video, speech_seconds = futures.pop(future)
                try:
                    finish(future.result())
                except BrokenProcessPool:
                    raise
                except Exception as error:
                    finish(_error_row(video, error, speech_seconds=speech_seconds))

        try:
            with ProcessPoolExecutor(
                max_workers=pool_size, initializer=_init_worker,
                initargs=(settings, pool_size, _ocr_factory),
            ) as pool:
                for video, speech in _parent_speech(pending, settings):
                    future = pool.submit(_encode_in_worker, str(video),
                                         str(vcf_dir / f"{video.stem}.vcf"), speech)
                    futures[future] = (video, speech.get("speech_seconds", 0.0))
                    collect(wait(list(futures), timeout=0).done)
                while futures:
                    collect(wait(list(futures), return_when=FIRST_COMPLETED).done)
        except BrokenProcessPool as error:
            raise RuntimeError(
                "a worker process died: often out of memory (try a lower --workers), or a worker "
                "initializer failed (for example the OCR model could not load)"
            ) from error
        return rows
    speech_model = _load_speech(settings)
    ocr_engine = _load_ocr(settings, None, _ocr_factory)
    for video in pending:
        started = time.perf_counter()
        try:
            manifest = encode(
                video, vcf_dir / f"{video.stem}.vcf", settings,
                speech_model=speech_model, ocr_engine=ocr_engine,
            )
            finish(_stats_row(video, manifest))
        except Exception as error:
            finish(_error_row(video, error, round(time.perf_counter() - started, 3)))
    return rows
