import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from codec.data.fetch import RangeFile, fetch, index_chunks, load_or_build_chunk_index


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Static files with HTTP Range support, which the standard handler lacks."""

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        header = self.headers.get("Range")
        if header is None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        start_text, end_text = header.removeprefix("bytes=").split("-")
        start = int(start_text)
        end = int(end_text) if end_text else len(data) - 1
        chunk = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


@pytest.fixture
def zip_server(tmp_path):
    root = tmp_path / "served"
    root.mkdir()
    payloads = {"alpha": b"a" * 70_000 + b"end-alpha", "beta": bytes(range(256)) * 300}
    with zipfile.ZipFile(root / "chunk_01.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in payloads.items():
            archive.writestr(f"data/{name}.mp4", payload)
        archive.writestr("data/readme.txt", b"not a video")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeRequestHandler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/", payloads
    server.shutdown()


def test_range_file_reads_slices(zip_server):
    base_url, _ = zip_server
    remote = RangeFile(base_url + "chunk_01.zip")
    assert remote.size > 0
    remote.seek(-4, 2)
    assert len(remote.read(10)) == 4
    remote.seek(0)
    assert remote.read(2) == b"PK"


def test_index_and_fetch_extract_single_members(zip_server, tmp_path):
    base_url, payloads = zip_server
    where = index_chunks(base_url, ["chunk_01.zip"])
    assert where == {"alpha": "chunk_01.zip", "beta": "chunk_01.zip"}
    out_dir = tmp_path / "videos"
    written = fetch(["beta", "alpha"], out_dir, where, base_url)
    assert sorted(path.name for path in written) == ["alpha.mp4", "beta.mp4"]
    assert (out_dir / "alpha.mp4").read_bytes() == payloads["alpha"]
    assert fetch(["alpha"], out_dir, where, base_url) == []
    assert not list(out_dir.glob("*.part"))


def test_unknown_video_is_an_error(zip_server, tmp_path):
    base_url, _ = zip_server
    with pytest.raises(KeyError, match="gamma"):
        fetch(["gamma"], tmp_path, {"alpha": "chunk_01.zip"}, base_url)


def test_chunk_index_is_cached(zip_server, tmp_path):
    base_url, _ = zip_server
    index_path = tmp_path / "index.json"
    first = load_or_build_chunk_index(index_path, base_url, ["chunk_01.zip"])
    assert index_path.exists()
    assert load_or_build_chunk_index(index_path, "http://127.0.0.1:9/", ["x.zip"]) == first


def test_every_urlopen_call_has_a_timeout(zip_server, monkeypatch):
    import urllib.request

    from codec.data import fetch as fetch_module

    real_urlopen = urllib.request.urlopen
    timeouts = []

    def recording_urlopen(request, *args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return real_urlopen(request, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", recording_urlopen)
    base_url, _ = zip_server
    remote = RangeFile(base_url + "chunk_01.zip")
    remote.read(2)
    assert timeouts == [fetch_module.HTTP_TIMEOUT_S] * 2
    assert fetch_module.HTTP_TIMEOUT_S == 60
