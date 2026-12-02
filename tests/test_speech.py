import logging
import subprocess
import sys
from types import SimpleNamespace

import pytest

from codec.analyzers import speech
from codec.analyzers.speech import load_whisper_with_fallback, segments_to_elements, transcribe
from codec.elements import ElementKind

PHRASE = "the codec test phrase"


def test_segments_become_speech_elements():
    segments = [
        SimpleNamespace(start=0.5, end=1.5, text=" hello there "),
        SimpleNamespace(start=1.5, end=1.6, text="   "),
        SimpleNamespace(start=2.0, end=3.0, text="general kenobi"),
    ]
    elements = segments_to_elements(segments)
    assert [(e.id, e.text, e.t_start, e.t_end, e.score) for e in elements] == [
        ("sp0000", "hello there", 0.5, 1.5, 2.0),
        ("sp0001", "general kenobi", 2.0, 3.0, 2.0),
    ]
    assert all(element.kind is ElementKind.SPEECH for element in elements)


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel; records constructions, fails CUDA as configured."""

    calls: list[tuple[str, str, str]] = []
    cuda_error: Exception = RuntimeError("cuda unavailable")

    def __init__(self, model_size, device, compute_type):
        type(self).calls.append((model_size, device, compute_type))
        if device == "cuda":
            raise type(self).cuda_error
        self.device = device

    def transcribe(self, *args, **kwargs):
        return iter(()), None


@pytest.fixture
def fake_whisper(monkeypatch):
    import faster_whisper

    FakeWhisper.calls = []
    FakeWhisper.cuda_error = RuntimeError("cuda unavailable")
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisper)
    monkeypatch.delenv("CODEC_WHISPER_DEVICE", raising=False)
    return FakeWhisper


def test_auto_falls_back_to_cpu_with_warning(fake_whisper, caplog):
    with caplog.at_level(logging.WARNING, logger=speech.logger.name):
        model = load_whisper_with_fallback("tiny.en", device="auto")
    assert model.device == "cpu"
    assert "cuda unavailable" in caplog.text
    runtime = model.codec_runtime
    assert runtime["device"] == "cpu" and runtime["compute_type"] == "int8"
    assert runtime["model_size"] == "tiny.en"
    assert runtime["faster_whisper"] and runtime["ctranslate2"]


def test_strict_cuda_raises_with_original_error(fake_whisper):
    with pytest.raises(RuntimeError, match="cuda unavailable"):
        load_whisper_with_fallback("tiny.en", device="cuda")
    assert [call[1] for call in fake_whisper.calls] == ["cuda"]


def test_env_selects_cpu_without_trying_cuda(fake_whisper, monkeypatch):
    monkeypatch.setenv("CODEC_WHISPER_DEVICE", "cpu")
    model = load_whisper_with_fallback("tiny.en")
    assert [call[1] for call in fake_whisper.calls] == ["cpu"]
    assert model.codec_runtime["device"] == "cpu"


def test_invalid_device_raises_value_error(fake_whisper):
    with pytest.raises(ValueError, match="gpu"):
        load_whisper_with_fallback("tiny.en", device="gpu")


def test_unexpected_cuda_error_propagates_in_auto_mode(fake_whisper):
    fake_whisper.cuda_error = KeyError("boom")
    with pytest.raises(KeyError):
        load_whisper_with_fallback("tiny.en", device="auto")


def test_silent_video_returns_empty_without_calling_model(clips):
    class ExplodingModel:
        def transcribe(self, *args, **kwargs):
            raise AssertionError("model must not be called for a silent video")

    assert transcribe(clips.cut, model=ExplodingModel()) == []


@pytest.fixture(scope="module")
def spoken_wav(tmp_path_factory):
    if sys.platform != "win32":
        pytest.skip("speech fixture uses Windows SAPI")
    wav_path = tmp_path_factory.mktemp("speech") / "phrase.wav"
    command = (
        "Add-Type -AssemblyName System.Speech; "
        "$synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$synthesizer.SetOutputToWaveFile('{wav_path}'); "
        f"$synthesizer.Speak('{PHRASE}'); "
        "$synthesizer.Dispose()"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True
    )
    if completed.returncode != 0 or not wav_path.exists():
        pytest.skip(f"SAPI synthesis unavailable: {completed.stderr.strip()}")
    return wav_path


@pytest.mark.slow
def test_transcribe_recovers_the_spoken_phrase(spoken_wav):
    pytest.importorskip("faster_whisper")
    model = load_whisper_with_fallback("tiny.en")
    print("codec_runtime:", model.codec_runtime)
    elements = transcribe(spoken_wav, model=model)
    text = " ".join(element.text for element in elements).lower()
    assert "test" in text and "phrase" in text
    assert elements[0].t_start < 1.5
