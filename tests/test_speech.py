import subprocess
import sys
from types import SimpleNamespace

import pytest

from codec.analyzers.speech import segments_to_elements, transcribe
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
    elements = transcribe(spoken_wav, model_size="tiny.en")
    text = " ".join(element.text for element in elements).lower()
    assert "test" in text and "phrase" in text
    assert elements[0].t_start < 1.5
