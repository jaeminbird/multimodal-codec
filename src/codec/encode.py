"""Encode a video into a .vcf: run every analyzer independently, rank, write, cache by settings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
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


def encode(
    video_path: str | Path,
    out_path: str | Path,
    settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS,
    *,
    force: bool = False,
    speech_model=None,
    ocr_engine=None,
) -> Manifest:
    video_path, out_path = Path(video_path), Path(out_path)
    if not force:
        cached = _cached_manifest(video_path, out_path, settings)
        if cached is not None:
            return cached
    started = time.perf_counter()
    info = probe(video_path)
    analysis_width, analysis_height = fit_within(info.width, info.height, settings.analysis_max_side)
    failures: dict[str, str] = {}
    speech_runtime = None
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
                )
            except Exception as error:
                _record_failure(failures, "ocr", error, video_path)

    if settings.enable_speech and info.has_audio:
        try:
            if speech_model is None:
                speech_model = load_whisper_with_fallback(
                    settings.whisper_model, device=settings.whisper_device
                )
            speech_runtime = getattr(speech_model, "codec_runtime", None)
            with tempfile.TemporaryDirectory() as work_dir:
                wav_path = extract_audio_wav(video_path, Path(work_dir) / "audio.wav")
                elements += transcribe(wav_path, model=speech_model, model_size=settings.whisper_model)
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
        stats={"encode_seconds": round(time.perf_counter() - started, 3), "kept_frames": len(kept)},
    )
    write_vcf(out_path, manifest, images)
    return manifest


_WORKER: dict = {}


def _init_worker(settings: EncodeSettings, workers: int) -> None:
    """Load this process's speech model and OCR engine once."""
    _WORKER["settings"] = settings
    _WORKER["speech_model"] = _load_speech(settings)
    _WORKER["ocr_engine"] = _load_ocr(settings, max(1, (os.cpu_count() or 1) // workers))


def _encode_in_worker(video: str, out_path: str) -> dict:
    manifest = encode(
        video, out_path, _WORKER["settings"],
        speech_model=_WORKER["speech_model"], ocr_engine=_WORKER["ocr_engine"],
    )
    return _stats_row(Path(video), manifest)


def _load_speech(settings: EncodeSettings):
    if not settings.enable_speech:
        return None
    return load_whisper_with_fallback(settings.whisper_model, device=settings.whisper_device)


def _load_ocr(settings: EncodeSettings, threads: int | None = None):
    if not settings.enable_ocr:
        return None
    return create_ocr_engine(settings.ocr_det_max_side, threads)


def _stats_row(video: Path, manifest: Manifest) -> dict:
    return {
        "video": video.stem,
        "duration_s": manifest.duration_s,
        "encode_seconds": manifest.stats["encode_seconds"],
        "failures": dict(manifest.failures),
    }


def _append_stats(stats_path: Path, row: dict) -> None:
    with stats_path.open("a", encoding="utf-8") as stats_file:
        stats_file.write(json.dumps(row) + "\n")


def encode_directory(
    videos_dir: str | Path,
    vcf_dir: str | Path,
    settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS,
    workers: int = 1,
) -> list[dict]:
    videos_dir, vcf_dir = Path(videos_dir), Path(vcf_dir)
    vcf_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        video for video in sorted(videos_dir.glob("*.mp4"))
        if _cached_manifest(video, vcf_dir / f"{video.stem}.vcf", settings) is None
    ]
    if not pending:
        return []
    stats_path = vcf_dir / "encode_stats.jsonl"
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(settings, workers)
        ) as pool:
            futures = [
                pool.submit(_encode_in_worker, str(video), str(vcf_dir / f"{video.stem}.vcf"))
                for video in pending
            ]
            for index, future in enumerate(futures, start=1):
                row = future.result()
                _append_stats(stats_path, row)
                rows.append(row)
                logger.info("encoded %d/%d %s in %.1f s", index, len(pending), row["video"],
                            row["encode_seconds"])
        return rows
    speech_model = _load_speech(settings)
    ocr_engine = _load_ocr(settings)
    for index, video in enumerate(pending, start=1):
        manifest = encode(
            video, vcf_dir / f"{video.stem}.vcf", settings,
            speech_model=speech_model, ocr_engine=ocr_engine,
        )
        row = _stats_row(video, manifest)
        _append_stats(stats_path, row)
        rows.append(row)
        logger.info("encoded %d/%d %s in %.1f s", index, len(pending), video.stem,
                    row["encode_seconds"])
    return rows
