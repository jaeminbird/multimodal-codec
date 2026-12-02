"""The v1 format's data model: timestamped elements and the manifest that holds them."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import StrEnum

MANIFEST_VERSION = 1


class ElementKind(StrEnum):
    KEYFRAME = "keyframe"
    PATCH = "patch"
    TEXT = "text"
    SPEECH = "speech"


IMAGE_KINDS = frozenset({ElementKind.KEYFRAME, ElementKind.PATCH})


def asset_name(element_id: str) -> str:
    return f"assets/{element_id}.webp"


@dataclass(frozen=True)
class Element:
    id: str
    kind: ElementKind
    t_start: float
    t_end: float
    score: float
    width: int | None = None
    height: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    asset: str | None = None
    text: str | None = None
    priority: float | None = None

    def __post_init__(self) -> None:
        if self.t_end < self.t_start:
            raise ValueError(
                f"element {self.id}: t_end {self.t_end} is before t_start {self.t_start}"
            )
        if self.kind in IMAGE_KINDS:
            if self.asset is None or self.width is None or self.height is None:
                raise ValueError(f"element {self.id}: image elements need asset, width and height")
        elif not self.text:
            raise ValueError(f"element {self.id}: text and speech elements need text")

    @property
    def is_image(self) -> bool:
        return self.kind in IMAGE_KINDS

    @property
    def midpoint(self) -> float:
        return (self.t_start + self.t_end) / 2

    @property
    def display_time(self) -> float:
        """The moment shown in the label: a keyframe is taken at its shot's midpoint."""
        return self.midpoint if self.kind is ElementKind.KEYFRAME else self.t_start

    def to_dict(self) -> dict:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["bbox"] = list(self.bbox) if self.bbox is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Element:
        bbox = data.get("bbox")
        return cls(
            id=data["id"],
            kind=ElementKind(data["kind"]),
            t_start=float(data["t_start"]),
            t_end=float(data["t_end"]),
            score=float(data["score"]),
            width=data.get("width"),
            height=data.get("height"),
            bbox=tuple(bbox) if bbox is not None else None,
            asset=data.get("asset"),
            text=data.get("text"),
            priority=data.get("priority"),
        )


@dataclass
class Manifest:
    version: int
    source: dict
    settings: dict
    failures: dict[str, str]
    elements: list[Element]
    stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        duplicates = [key for key, count in Counter(e.id for e in self.elements).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate element ids: {duplicates[:5]}")

    @property
    def duration_s(self) -> float:
        return float(self.source["duration_s"])

    def speech_elements(self) -> list[Element]:
        speech = [e for e in self.elements if e.kind is ElementKind.SPEECH]
        return sorted(speech, key=lambda element: (element.t_start, element.id))

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "source": self.source,
                "settings": self.settings,
                "failures": self.failures,
                "stats": self.stats,
                "elements": [element.to_dict() for element in self.elements],
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        data = json.loads(text)
        if data["version"] != MANIFEST_VERSION:
            raise ValueError(
                f"manifest version {data['version']} is not supported (expected {MANIFEST_VERSION})"
            )
        return cls(
            version=data["version"],
            source=data["source"],
            settings=data["settings"],
            failures=data["failures"],
            elements=[Element.from_dict(item) for item in data["elements"]],
            stats=data.get("stats", {}),
        )
