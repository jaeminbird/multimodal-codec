"""Video access through PyAV (decoding) and the ffmpeg CLI (audio extraction)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from codec.imaging import fit_within


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration_s: float
    fps: float
    width: int
    height: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream")
        stream = container.streams.video[0]
        if container.duration is not None:
            duration_s = container.duration / av.time_base
        elif stream.duration is not None:
            duration_s = float(stream.duration * stream.time_base)
        else:
            raise ValueError(f"{path}: duration is unknown")
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        return VideoInfo(
            path=path,
            duration_s=float(duration_s),
            fps=fps,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            has_audio=len(container.streams.audio) > 0,
        )


def _frame_seconds(frame: av.VideoFrame, stream: av.video.stream.VideoStream) -> float:
    if frame.time is not None:
        return float(frame.time)
    return float(frame.pts * stream.time_base)


def _frame_to_array(frame: av.VideoFrame, max_side: int | None) -> np.ndarray:
    width, height = fit_within(frame.width, frame.height, max_side)
    return frame.reformat(width=width, height=height, format="rgb24").to_ndarray()


def iter_frames(
    path: str | Path, fps: float, max_side: int | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, RGB frame) at about `fps` samples per second, by presentation time."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    interval = 1.0 / fps
    next_time = 0.0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            seconds = _frame_seconds(frame, stream)
            if seconds + 1e-6 < next_time:
                continue
            yield seconds, _frame_to_array(frame, max_side)
            while next_time <= seconds + 1e-6:
                next_time += interval


def frames_at(
    path: str | Path, times: Sequence[float], max_side: int | None = None
) -> list[np.ndarray]:
    """One frame per requested time: the first frame at or after it, or the last frame decoded.

    Seeks to the keyframe before each time, so cost grows with len(times), not video length.
    """
    results: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for target in times:
            offset = max(0, int(target / stream.time_base)) + (stream.start_time or 0)
            container.seek(offset, stream=stream, backward=True, any_frame=False)
            chosen = None
            for frame in container.decode(stream):
                chosen = frame
                if _frame_seconds(frame, stream) + 1e-6 >= target:
                    break
            if chosen is None:
                raise ValueError(f"{path}: no frame decoded near {target:.2f} s")
            results.append(_frame_to_array(chosen, max_side))
    return results


def extract_audio_wav(path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> Path:
    # Absolute paths only: a name such as "-ApL8d6tX5U.mp4" would otherwise be read by ffmpeg as an option.
    source = Path(path).resolve()
    out_wav = Path(out_wav).resolve()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg could not extract audio from {source}: {completed.stderr.strip()}")
    return out_wav
