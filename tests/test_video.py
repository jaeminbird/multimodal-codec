import base64
import io
import shutil
import wave

import numpy as np
from PIL import Image

from codec.imaging import array_to_image, fit_within, jpeg_base64, resize_to_max_side
from codec.video import extract_audio_wav, frames_at, iter_frames, probe


def test_fit_within_preserves_aspect_and_leaves_small_sizes():
    assert fit_within(1920, 1080, 512) == (512, 288)
    assert fit_within(320, 240, 512) == (320, 240)
    assert fit_within(320, 240, None) == (320, 240)


def test_jpeg_base64_decodes_to_the_same_size():
    image = array_to_image(np.full((90, 160, 3), 128, dtype=np.uint8))
    decoded = Image.open(io.BytesIO(base64.b64decode(jpeg_base64(image, quality=80))))
    assert decoded.size == (160, 90)
    assert resize_to_max_side(image, 80).size == (80, 45)


def test_probe_reads_duration_size_and_audio(clips):
    info = probe(clips.cut)
    assert abs(info.duration_s - 8.0) < 0.2
    assert (info.width, info.height) == (320, 240)
    assert abs(info.fps - 25.0) < 0.1
    assert not info.has_audio
    assert probe(clips.tone).has_audio


def test_iter_frames_samples_by_time_and_scales(clips):
    frames = list(iter_frames(clips.cut, fps=2.0, max_side=160))
    times = [seconds for seconds, _ in frames]
    assert 15 <= len(frames) <= 17
    assert times == sorted(times)
    assert all(frame.shape == (120, 160, 3) and frame.dtype == np.uint8 for _, frame in frames)


def test_frames_at_returns_the_frame_at_each_time(clips):
    red_frame, blue_frame = frames_at(clips.cut, [1.0, 5.0])
    assert red_frame[..., 0].mean() > 200 and red_frame[..., 2].mean() < 60
    assert blue_frame[..., 2].mean() > 200 and blue_frame[..., 0].mean() < 60


def test_extract_audio_wav_writes_mono_16k(clips, tmp_path):
    wav_path = extract_audio_wav(clips.tone, tmp_path / "audio.wav")
    with wave.open(str(wav_path)) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getframerate() == 16000
        assert abs(wav_file.getnframes() / 16000 - 4.0) < 0.2


def test_extract_audio_wav_accepts_a_name_starting_with_dash(clips, tmp_path, monkeypatch):
    # Video-MME file names are YouTube IDs and can start with "-", which ffmpeg would read as an option.
    dash_video = tmp_path / "-dash.mp4"
    shutil.copyfile(clips.tone, dash_video)
    monkeypatch.chdir(tmp_path)
    wav_path = extract_audio_wav("-dash.mp4", "-out.wav")
    assert wav_path == (tmp_path / "-out.wav").resolve()
    assert wav_path.exists() and wav_path.stat().st_size > 0
    with wave.open(str(wav_path)) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getframerate() == 16000
