import pytest

from codec.elements import (
    MANIFEST_VERSION,
    Element,
    ElementKind,
    Manifest,
    asset_name,
)


def make_manifest() -> Manifest:
    return Manifest(
        version=MANIFEST_VERSION,
        source={"file": "clip.mp4", "duration_s": 8.0, "fps": 25.0, "width": 320,
                "height": 240, "has_audio": False, "analysis_width": 320, "analysis_height": 240},
        settings={"hash": "abc"},
        failures={"ocr": "RuntimeError: model missing"},
        elements=[
            Element("kf0000", ElementKind.KEYFRAME, 0.0, 3.0, 1.0, width=320, height=240,
                    asset=asset_name("kf0000"), priority=1.0),
            Element("pt0000", ElementKind.PATCH, 2.0, 2.5, 0.01, width=40, height=40,
                    bbox=(280, 40, 40, 40), asset=asset_name("pt0000")),
            Element("tx0000", ElementKind.TEXT, 5.0, 8.0, 8.0, text="HELLO 42"),
            Element("sp0001", ElementKind.SPEECH, 4.0, 5.0, 3.0, text="second part"),
            Element("sp0000", ElementKind.SPEECH, 1.0, 2.0, 3.0, text="first part here"),
        ],
        stats={"encode_seconds": 1.5},
    )


def test_manifest_round_trips_through_json():
    manifest = make_manifest()
    restored = Manifest.from_json(manifest.to_json())
    assert restored == manifest
    assert restored.elements[1].bbox == (280, 40, 40, 40)
    assert restored.elements[0].kind is ElementKind.KEYFRAME


def test_asset_name_and_properties():
    keyframe = make_manifest().elements[0]
    assert asset_name("kf0000") == "assets/kf0000.webp"
    assert keyframe.is_image
    assert keyframe.midpoint == 1.5
    assert keyframe.display_time == 1.5
    text = make_manifest().elements[2]
    assert not text.is_image
    assert text.display_time == 5.0


def test_speech_elements_are_in_time_order():
    speech = make_manifest().speech_elements()
    assert [element.id for element in speech] == ["sp0000", "sp0001"]
    assert make_manifest().duration_s == 8.0


def test_end_before_start_is_rejected():
    with pytest.raises(ValueError, match="before t_start"):
        Element("tx0001", ElementKind.TEXT, 5.0, 4.0, 1.0, text="x")


def test_image_element_without_asset_is_rejected():
    with pytest.raises(ValueError, match="need asset"):
        Element("kf0001", ElementKind.KEYFRAME, 0.0, 1.0, 1.0)


def test_text_element_without_text_is_rejected():
    with pytest.raises(ValueError, match="need text"):
        Element("tx0002", ElementKind.TEXT, 0.0, 1.0, 1.0, text="")


def test_duplicate_ids_are_rejected():
    manifest = make_manifest()
    with pytest.raises(ValueError, match="duplicate"):
        Manifest(manifest.version, manifest.source, manifest.settings, manifest.failures,
                 manifest.elements + [manifest.elements[0]])


def test_unknown_version_is_rejected():
    text = make_manifest().to_json().replace('"version": 1', '"version": 99')
    with pytest.raises(ValueError, match="version"):
        Manifest.from_json(text)
