import dataclasses
import json
import logging
import shutil

import numpy as np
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


def _alternative(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value * 2 + 1
    return "alternative" if value is None else f"{value}-alternative"


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(EncodeSettings)])
def test_settings_hash_depends_on_every_field(field):
    base = EncodeSettings()
    changed = dataclasses.replace(base, **{field: _alternative(getattr(base, field))})
    assert changed.settings_hash() != base.settings_hash()


def test_settings_hash_is_stable_and_short():
    assert FAST.settings_hash() == dataclasses.replace(FAST).settings_hash()
    assert len(FAST.settings_hash()) == 16


def test_changed_settings_rewrite_the_vcf_and_identical_settings_do_not(clips, tmp_path):
    out_path = tmp_path / "cut.vcf"
    encode(clips.cut, out_path, FAST)
    first_mtime = out_path.stat().st_mtime_ns
    changed = dataclasses.replace(FAST, keyframe_max_side=160)
    manifest = encode(clips.cut, out_path, changed)
    second_mtime = out_path.stat().st_mtime_ns
    assert second_mtime != first_mtime
    assert manifest.settings["keyframe_max_side"] == 160
    assert read_vcf(out_path)[0].settings["hash"] == changed.settings_hash()
    encode(clips.cut, out_path, changed)
    assert out_path.stat().st_mtime_ns == second_mtime


def test_cached_encode_with_failures_is_not_reused(clips, tmp_path, monkeypatch):
    out_path = tmp_path / "cut.vcf"
    with monkeypatch.context() as patch:
        patch.setattr(encode_module, "detect_shots", _raiser(RuntimeError("detector exploded")))
        broken = encode(clips.cut, out_path, FAST)
    assert "shots" in broken.failures
    broken_mtime = out_path.stat().st_mtime_ns
    healed = encode(clips.cut, out_path, FAST)
    assert out_path.stat().st_mtime_ns != broken_mtime
    assert healed.failures == {}
    assert any(e.kind is ElementKind.KEYFRAME for e in healed.elements)


def test_replaced_source_file_makes_the_cache_stale(clips, tmp_path):
    video = tmp_path / "video.mp4"
    out_path = tmp_path / "video.vcf"
    shutil.copyfile(clips.cut, video)
    first = encode(video, out_path, FAST)
    assert first.source["size_bytes"] == clips.cut.stat().st_size
    first_mtime = out_path.stat().st_mtime_ns
    encode(video, out_path, FAST)
    assert out_path.stat().st_mtime_ns == first_mtime
    shutil.copyfile(clips.moving_box, video)
    second = encode(video, out_path, FAST)
    assert out_path.stat().st_mtime_ns != first_mtime
    assert second.source["size_bytes"] == clips.moving_box.stat().st_size


def _raiser(error):
    def raiser(*args, **kwargs):
        raise error

    return raiser


def test_a_failing_analyzer_is_recorded_and_the_encode_succeeds(clips, tmp_path, monkeypatch):
    def broken_detect_shots(*args, **kwargs):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(encode_module, "detect_shots", broken_detect_shots)
    manifest = encode(clips.cut, tmp_path / "cut.vcf", FAST)
    assert manifest.failures == {"shots": "RuntimeError: detector exploded"}
    assert not any(e.kind is ElementKind.KEYFRAME for e in manifest.elements)
    assert manifest.stats["kept_frames"] >= 2
    assert any(e.kind is ElementKind.PATCH for e in encode(
        clips.moving_box, tmp_path / "box.vcf", FAST).elements)


def test_failure_is_logged_with_traceback(clips, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(encode_module, "detect_shots", _raiser(RuntimeError("detector exploded")))
    with caplog.at_level(logging.WARNING, logger="codec.encode"):
        encode(clips.cut, tmp_path / "cut.vcf", FAST)
    record = next(r for r in caplog.records if "shots" in r.getMessage())
    assert record.exc_info is not None


def test_dedup_failure_skips_dependents_but_keeps_keyframes(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(encode_module, "dedup", _raiser(RuntimeError("dedup exploded")))
    manifest = encode(clips.moving_box, tmp_path / "box.vcf", FAST)
    assert manifest.failures == {
        "dedup": "RuntimeError: dedup exploded",
        "patches": "skipped: dedup failed",
    }
    kinds = {e.kind for e in manifest.elements}
    assert ElementKind.KEYFRAME in kinds
    assert ElementKind.PATCH not in kinds


def test_dedup_failure_also_skips_ocr(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(encode_module, "dedup", _raiser(RuntimeError("dedup exploded")))
    settings = dataclasses.replace(FAST, enable_ocr=True)
    manifest = encode(clips.cut, tmp_path / "cut.vcf", settings, ocr_engine=object())
    assert manifest.failures["ocr"] == "skipped: dedup failed"
    assert any(e.kind is ElementKind.KEYFRAME for e in manifest.elements)


def test_ocr_failure_keeps_keyframes_and_patches(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(encode_module, "ocr_text_elements", _raiser(ValueError("ocr exploded")))
    settings = dataclasses.replace(FAST, enable_ocr=True)
    manifest = encode(clips.moving_box, tmp_path / "box.vcf", settings, ocr_engine=object())
    assert manifest.failures == {"ocr": "ValueError: ocr exploded"}
    kinds = {e.kind for e in manifest.elements}
    assert ElementKind.KEYFRAME in kinds and ElementKind.PATCH in kinds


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
    assert set(json.loads(lines[0])) == {"video", "duration_s", "encode_seconds", "speech_seconds", "failures"}


def test_encode_directory_stats_keep_failure_messages(clips, tmp_path, monkeypatch):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    monkeypatch.setattr(encode_module, "detect_shots", _raiser(RuntimeError("detector exploded")))
    rows = encode_directory(videos, tmp_path / "vcf", FAST)
    assert rows[0]["failures"] == {"shots": "RuntimeError: detector exploded"}
    line = (tmp_path / "vcf" / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(line)["failures"] == rows[0]["failures"]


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
    assert settings.settings_hash() != dataclasses.replace(settings, whisper_device=None).settings_hash()


def _ocr_settings():
    return dataclasses.replace(FAST, enable_ocr=True, ocr_min_interval_s=1.0)


def test_ocr_only_sees_frames_spaced_by_the_minimum_interval(clips, tmp_path, monkeypatch):
    times = [0.0, 0.3, 0.6, 1.1, 1.5, 2.4]
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(encode_module, "dedup", lambda *args, **kwargs: [(t, frame) for t in times])
    seen = {}

    def fake_ocr(frames, *args, **kwargs):
        seen["times"] = [seconds for seconds, _ in frames]
        seen["end_time"] = kwargs.get("end_time")
        return []

    monkeypatch.setattr(encode_module, "ocr_text_elements", fake_ocr)
    manifest = encode(clips.cut, tmp_path / "cut.vcf", _ocr_settings(), ocr_engine=object())
    assert seen["times"] == [0.0, 1.1, 2.4]
    assert seen["end_time"] == manifest.source["duration_s"]
    assert manifest.stats["kept_frames"] == len(times)


def test_thin_for_ocr_keeps_everything_when_interval_is_zero():
    frames = [(0.0, None), (0.1, None), (0.2, None)]
    assert encode_module._thin_for_ocr(frames, 0.0) == frames
    assert encode_module._thin_for_ocr([], 1.0) == []


def test_parallel_encode_directory_matches_sequential(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    shutil.copyfile(clips.moving_box, videos / "vidB.mp4")

    def run(workers):
        vcf_dir = tmp_path / f"vcf{workers}"
        rows = encode_directory(videos, vcf_dir, FAST, workers=workers)
        manifests = {
            name: [(e.id, e.kind) for e in read_vcf(vcf_dir / f"{name}.vcf")[0].elements]
            for name in ("vidA", "vidB")
        }
        lines = (vcf_dir / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()
        stat_keys = sorted((json.loads(line)["video"], json.dumps(json.loads(line)["failures"]))
                           for line in lines)
        return sorted(row["video"] for row in rows), manifests, stat_keys

    assert run(2) == run(1)


def test_cli_encode_dir_passes_workers(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(encode_module, "encode_directory",
                        lambda *args, **kwargs: seen.update(kwargs) or [])
    assert main(["encode-dir", str(tmp_path), str(tmp_path / "out"), "--workers", "3"]) == 0
    assert seen["workers"] == 3


def _speech_settings():
    return EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                          enable_ocr=False, enable_speech=True)


def _folder_with_tones(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.tone, videos / "vidA.mp4")
    shutil.copyfile(clips.tone, videos / "vidB.mp4")
    return videos


@pytest.mark.parametrize("workers", [1, 2])
def test_speech_runs_in_the_parent_and_reaches_every_manifest(clips, tmp_path, monkeypatch, workers):
    from codec.elements import Element

    loads = []

    def fake_loader(model_size, *, device=None):
        loads.append((model_size, device))
        return FakeSpeechModel()

    def fake_transcribe(wav_path, model=None, model_size=""):
        return [Element(id="sp0000", kind=ElementKind.SPEECH, t_start=0.0, t_end=1.0, score=2.0,
                        text="hello from the parent")]

    monkeypatch.setattr(encode_module, "load_whisper_with_fallback", fake_loader)
    monkeypatch.setattr(encode_module, "transcribe", fake_transcribe)
    videos = _folder_with_tones(clips, tmp_path)
    vcf_dir = tmp_path / "vcf"
    rows = encode_directory(videos, vcf_dir, _speech_settings(), workers=workers)
    assert len(loads) == 1
    assert all(row["failures"] == {} for row in rows)
    for name in ("vidA", "vidB"):
        manifest = read_vcf(vcf_dir / f"{name}.vcf")[0]
        speech = [e for e in manifest.elements if e.kind is ElementKind.SPEECH]
        assert [e.text for e in speech] == ["hello from the parent"]
        assert manifest.settings["speech_runtime"] == FakeSpeechModel.codec_runtime


def test_parent_speech_failure_is_recorded_per_video_and_others_continue(clips, tmp_path, monkeypatch):
    calls = []

    def flaky_transcribe(wav_path, model=None, model_size=""):
        calls.append(wav_path)
        if len(calls) == 1:
            raise OSError("no audio device")
        return []

    monkeypatch.setattr(encode_module, "load_whisper_with_fallback",
                        lambda *args, **kwargs: FakeSpeechModel())
    monkeypatch.setattr(encode_module, "transcribe", flaky_transcribe)
    videos = _folder_with_tones(clips, tmp_path)
    rows = encode_directory(videos, tmp_path / "vcf", _speech_settings(), workers=2)
    by_video = {row["video"]: row for row in rows}
    assert by_video["vidA"]["failures"] == {"speech": "OSError: no audio device"}
    assert by_video["vidB"]["failures"] == {}


@pytest.mark.parametrize("workers", [1, 2])
def test_a_video_that_raises_yields_an_error_row_and_the_rest_encode(clips, tmp_path, caplog, workers):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "good1.mp4")
    (videos / "broken.mp4").write_bytes(b"")
    shutil.copyfile(clips.moving_box, videos / "good2.mp4")
    vcf_dir = tmp_path / "vcf"
    with caplog.at_level(logging.ERROR, logger="codec.encode"):
        rows = encode_directory(videos, vcf_dir, FAST, workers=workers)
    by_video = {row["video"]: row for row in rows}
    assert set(by_video) == {"good1", "broken", "good2"}
    assert "error" in by_video["broken"] and by_video["broken"]["error"]
    assert "error" not in by_video["good1"] and "error" not in by_video["good2"]
    assert (vcf_dir / "good1.vcf").exists() and (vcf_dir / "good2.vcf").exists()
    assert not (vcf_dir / "broken.vcf").exists()
    lines = (vcf_dir / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert any(r.exc_info is not None for r in caplog.records if "broken" in r.getMessage())


def test_workers_must_be_positive(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    with pytest.raises(ValueError, match="workers"):
        encode_directory(videos, tmp_path / "vcf", FAST, workers=0)


def test_encode_uses_given_speech_elements_instead_of_transcribing(clips, tmp_path, monkeypatch):
    from codec.elements import Element

    monkeypatch.setattr(encode_module, "transcribe", _raiser(AssertionError("must not transcribe")))
    monkeypatch.setattr(encode_module, "load_whisper_with_fallback",
                        _raiser(AssertionError("must not load")))
    given = [Element(id="sp0000", kind=ElementKind.SPEECH, t_start=0.0, t_end=1.0, score=1.0, text="hi")]
    manifest = encode(clips.tone, tmp_path / "tone.vcf", _speech_settings(),
                      speech_elements=given, speech_runtime={"device": "cuda"})
    assert manifest.failures == {}
    assert [e.text for e in manifest.elements if e.kind is ElementKind.SPEECH] == ["hi"]
    assert manifest.settings["speech_runtime"] == {"device": "cuda"}


def _fake_ocr_factory(det_max_side, threads):
    from types import SimpleNamespace

    return lambda image: SimpleNamespace(txts=("HELLO FAKE",), scores=(0.99,))


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_workers_load_ocr_through_the_initializer(clips, tmp_path, workers):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    shutil.copyfile(clips.moving_box, videos / "vidB.mp4")
    settings = dataclasses.replace(FAST, enable_ocr=True)
    vcf_dir = tmp_path / "vcf"
    rows = encode_directory(videos, vcf_dir, settings, workers=workers, _ocr_factory=_fake_ocr_factory)
    assert all(row["failures"] == {} for row in rows)
    for name in ("vidA", "vidB"):
        manifest = read_vcf(vcf_dir / f"{name}.vcf")[0]
        assert [e.text for e in manifest.elements if e.kind is ElementKind.TEXT] == ["HELLO FAKE"]


def test_error_rows_share_the_success_row_keys(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "broken.mp4").write_bytes(b"")
    shutil.copyfile(clips.cut, videos / "good.mp4")
    rows = encode_directory(videos, tmp_path / "vcf", FAST)
    by_video = {row["video"]: row for row in rows}
    assert set(by_video["good"]) == {"video", "duration_s", "encode_seconds", "speech_seconds", "failures"}
    broken = by_video["broken"]
    assert set(broken) == {"video", "duration_s", "encode_seconds", "speech_seconds", "failures",
                          "error"}
    assert broken["duration_s"] is None
    assert broken["failures"] == {"encode": broken["error"]}


def test_parent_speech_is_lazy_and_skips_the_model_for_silent_videos(clips, tmp_path, monkeypatch):
    loads = []
    transcribed = []
    monkeypatch.setattr(encode_module, "load_whisper_with_fallback",
                        lambda *args, **kwargs: loads.append(1) or FakeSpeechModel())
    monkeypatch.setattr(encode_module, "transcribe",
                        lambda wav_path, **kwargs: transcribed.append(wav_path) or [])
    silent = tmp_path / "silent.mp4"
    shutil.copyfile(clips.cut, silent)
    tone_a, tone_b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    shutil.copyfile(clips.tone, tone_a)
    shutil.copyfile(clips.tone, tone_b)
    stream = encode_module._parent_speech([silent, tone_a, tone_b], _speech_settings())
    video, kwargs = next(stream)
    assert video == silent and kwargs == {"speech_elements": []} and loads == []
    video, kwargs = next(stream)
    assert video == tone_a and len(loads) == 1 and len(transcribed) == 1
    video, kwargs = next(stream)
    assert video == tone_b and len(loads) == 1 and len(transcribed) == 2


SPEECH_DELAY_S = 0.3


def _slow_transcribe(wav_path, model=None, model_size=""):
    import time

    time.sleep(SPEECH_DELAY_S)
    return []


def test_encode_reports_speech_time_separately_from_analysis(clips, tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(encode_module, "transcribe", _slow_transcribe)
    started = time.perf_counter()
    manifest = encode(clips.tone, tmp_path / "tone.vcf", _speech_settings(),
                      speech_model=FakeSpeechModel())
    wall_seconds = time.perf_counter() - started
    assert manifest.stats["speech_seconds"] >= SPEECH_DELAY_S
    # encode_seconds is the analysis time excluding speech.
    assert manifest.stats["encode_seconds"] <= wall_seconds - SPEECH_DELAY_S + 0.01


@pytest.mark.parametrize("workers", [1, 2])
def test_every_stats_row_has_speech_seconds_in_both_paths(clips, tmp_path, monkeypatch, workers):
    monkeypatch.setattr(encode_module, "load_whisper_with_fallback",
                        lambda *args, **kwargs: FakeSpeechModel())
    monkeypatch.setattr(encode_module, "transcribe", _slow_transcribe)
    videos = _folder_with_tones(clips, tmp_path)
    shutil.copyfile(clips.cut, videos / "silent.mp4")
    vcf_dir = tmp_path / "vcf"
    rows = encode_directory(videos, vcf_dir, _speech_settings(), workers=workers)
    by_video = {row["video"]: row for row in rows}
    assert by_video["vidA"]["speech_seconds"] >= SPEECH_DELAY_S
    assert by_video["vidB"]["speech_seconds"] >= SPEECH_DELAY_S
    assert by_video["silent"]["speech_seconds"] == 0.0
    lines = (vcf_dir / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()
    assert all("speech_seconds" in json.loads(line) for line in lines)
