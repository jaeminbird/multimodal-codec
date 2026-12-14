"""Pull single videos out of the remote Video-MME zips with HTTP Range requests.

Tested approach from docs/research/benchmarks.md section 5.2: read the zip central
directory, then stream one member, so a slice costs only its own bytes.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from codec.data.videomme import VIDEOMME_REPO, VIDEOMME_REVISION

logger = logging.getLogger(__name__)

VIDEOMME_BASE_URL = (
    f"https://huggingface.co/datasets/{VIDEOMME_REPO}/resolve/{VIDEOMME_REVISION}/"
)
VIDEOMME_CHUNKS = tuple(f"videos_chunked_{index:02d}.zip" for index in range(1, 21))
VIDEOMME_MEMBER_TEMPLATE = "data/{video_id}.mp4"
COPY_BLOCK_BYTES = 16 << 20
HTTP_TIMEOUT_S = 60


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (follows the HF to CDN redirect once)."""

    def __init__(self, url: str):
        super().__init__()
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"),
                                    timeout=HTTP_TIMEOUT_S) as response:
            self.url = response.geturl()
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        if size == 0 or self.position >= self.size:
            return b""
        end = min(self.position + size, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            if response.status != 206:
                raise OSError(f"{self.url}: server ignored the Range header (HTTP {response.status})")
            data = response.read()
        self.position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def index_chunks(base_url: str, chunk_names: Sequence[str]) -> dict[str, str]:
    where: dict[str, str] = {}
    for chunk_name in chunk_names:
        with zipfile.ZipFile(RangeFile(base_url + chunk_name)) as archive:
            for info in archive.infolist():
                if info.filename.endswith(".mp4"):
                    where[Path(info.filename).stem] = chunk_name
    return where


def load_or_build_chunk_index(
    index_path: Path, base_url: str, chunk_names: Sequence[str]
) -> dict[str, str]:
    index_path = Path(index_path)
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))
    where = index_chunks(base_url, chunk_names)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(where, indent=1, sort_keys=True), encoding="utf-8")
    return where


def fetch(
    video_ids: Iterable[str],
    out_dir: str | Path,
    where: Mapping[str, str],
    base_url: str,
    member_template: str = VIDEOMME_MEMBER_TEMPLATE,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_ids = list(video_ids)
    missing = [video_id for video_id in video_ids if video_id not in where]
    if missing:
        raise KeyError(f"videos not found in any chunk: {missing[:5]}")
    by_chunk: dict[str, list[str]] = {}
    for video_id in video_ids:
        if not (out_dir / f"{video_id}.mp4").exists():
            by_chunk.setdefault(where[video_id], []).append(video_id)
    written: list[Path] = []
    for chunk_name, chunk_video_ids in sorted(by_chunk.items()):
        # Reopen per chunk: the signed CDN URL behind the redirect expires.
        with zipfile.ZipFile(RangeFile(base_url + chunk_name)) as archive:
            for video_id in chunk_video_ids:
                destination = out_dir / f"{video_id}.mp4"
                partial = destination.with_suffix(".part")
                member = member_template.format(video_id=video_id)
                with archive.open(member) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target, COPY_BLOCK_BYTES)
                partial.replace(destination)
                written.append(destination)
                logger.info("fetched %s (%d bytes)", destination.name, destination.stat().st_size)
    return written
