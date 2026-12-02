import json
import shutil

import pytest

from codec import encode as encode_module
from codec.cli import main
from codec.container import read_vcf
from codec.elements import ElementKind
from codec.encode import EncodeSettings, encode, encode_directory

FAST = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                      enable_ocr=False, enable_speech=False)


def test_encode_cut_clip_produces_ranked_keyframes(clips, tmp_path):
    out_path = tmp_path / "cut.vcf"
    manifest = encode(clips.cut, out_path, FAST)
    assert out_path.exists()
    assert manifest.failures == {}
    keyframes = [e for e in manifest.elements if e.kind is ElementKind.KEYFRAME]
    assert len(keyframes) == 2
    assert all(element.priority is not None for element in manifest.elements)
    assert manifest.source["analysis_width"] == 320
    assert manifest.settings["hash"] == FAST.settings_hash()
    assert manifest.stats["kept_frames"] >= 2
    restored, load_image = read_vcf(out_path)
    assert restored == manifest
    assert load_image(keyframes[0].id).size == (320, 240)


def test_encode_box_clip_has_patches(clips, tmp_path):
    manifest = encode(clips.moving_box, tmp_path / "box.vcf", FAST)
    assert any(e.kind is ElementKind.PATCH for e in manifest.elements)


def test_cached_encode_is_reused_and_force_rewrites(clips, tmp_path):
    out_path = tmp_path / "cut.vcf"
    encode(clips.cut, out_path, FAST)
    first_mtime = out_path.stat().st_mtime_ns
    encode(clips.cut, out_path, FAST)
    assert out_path.stat().st_mtime_ns == first_mtime
    encode(clips.cut, out_path, FAST, force=True)
    assert out_path.stat().st_mtime_ns != first_mtime


def test_settings_hash_changes_with_settings():
    assert FAST.settings_hash() != EncodeSettings().settings_hash()
    assert len(FAST.settings_hash()) == 16


def test_a_failing_analyzer_is_recorded_and_the_encode_succeeds(clips, tmp_path, monkeypatch):
    def broken_detect_shots(*args, **kwargs):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(encode_module, "detect_shots", broken_detect_shots)
    manifest = encode(clips.cut, tmp_path / "cut.vcf", FAST)
    assert manifest.failures == {"shots": "RuntimeError: detector exploded"}
    assert not any(e.kind is ElementKind.KEYFRAME for e in manifest.elements)


def test_speech_failure_is_recorded(clips, tmp_path, monkeypatch):
    def broken_transcribe(*args, **kwargs):
        raise OSError("no audio device")

    monkeypatch.setattr(encode_module, "transcribe", broken_transcribe)
    settings = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                              enable_ocr=False, enable_speech=True)
    manifest = encode(clips.tone, tmp_path / "tone.vcf", settings, speech_model=object())
    assert manifest.failures["speech"] == "OSError: no audio device"
    assert manifest.source["has_audio"] is True


def test_encode_directory_writes_stats_once(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    shutil.copyfile(clips.moving_box, videos / "vidB.mp4")
    vcf_dir = tmp_path / "vcf"
    rows = encode_directory(videos, vcf_dir, FAST)
    assert [row["video"] for row in rows] == ["vidA", "vidB"]
    assert (vcf_dir / "vidA.vcf").exists() and (vcf_dir / "vidB.vcf").exists()
    assert encode_directory(videos, vcf_dir, FAST) == []
    lines = (vcf_dir / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert set(json.loads(lines[0])) == {"video", "duration_s", "encode_seconds", "failures"}


def test_cli_encode(clips, tmp_path, capsys):
    out_path = tmp_path / "cli.vcf"
    assert main(["encode", str(clips.cut), str(out_path), "--no-ocr", "--no-speech"]) == 0
    assert out_path.exists()
    assert "elements" in capsys.readouterr().out


@pytest.mark.slow
def test_full_encode_with_ocr_and_speech(clips, tmp_path):
    manifest = encode(clips.text, tmp_path / "text.vcf", EncodeSettings(whisper_model="tiny"))
    assert "ocr" not in manifest.failures
    assert any(e.kind is ElementKind.TEXT for e in manifest.elements)


class FakeSpeechModel:
    codec_runtime = {"model_size": "tiny", "device": "cpu", "compute_type": "int8"}


def test_speech_runtime_is_recorded_in_the_manifest(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(encode_module, "transcribe", lambda *args, **kwargs: [])
    settings = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                              enable_ocr=False, enable_speech=True)
    manifest = encode(clips.tone, tmp_path / "tone.vcf", settings, speech_model=FakeSpeechModel())
    assert manifest.failures == {}
    assert manifest.settings["speech_runtime"] == FakeSpeechModel.codec_runtime


def test_whisper_device_is_passed_to_the_loader_and_changes_the_hash(clips, tmp_path, monkeypatch):
    seen = {}

    def fake_loader(model_size, *, device=None):
        seen["args"] = (model_size, device)
        return FakeSpeechModel()

    monkeypatch.setattr(encode_module, "load_whisper_with_fallback", fake_loader)
    monkeypatch.setattr(encode_module, "transcribe", lambda *args, **kwargs: [])
    settings = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                              enable_ocr=False, enable_speech=True, whisper_model="tiny",
                              whisper_device="cpu")
    manifest = encode(clips.tone, tmp_path / "tone.vcf", settings)
    assert seen["args"] == ("tiny", "cpu")
    assert manifest.settings["whisper_device"] == "cpu"
    assert manifest.settings["speech_runtime"]["device"] == "cpu"
    assert settings.settings_hash() != EncodeSettings(whisper_model="tiny").settings_hash()
