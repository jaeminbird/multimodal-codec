import pandas as pd
import pytest

from codec.data import videomme
from codec.data.videomme import (
    HEADLINE_CSV,
    load_slice,
    questions_for_videos,
    slice_hash,
    stratified_videos,
)

DOMAINS = {"Knowledge": 9, "Life Record": 7, "Sports Competition": 5,
           "Film & Television": 4, "Multilingual": 1}


def fake_questions() -> pd.DataFrame:
    rows = []
    counter = 0
    for duration in ("short", "medium", "long"):
        for domain, count in DOMAINS.items():
            for index in range(count):
                counter += 1
                for number in range(1, 4):
                    rows.append({
                        "video_id": f"{counter:03d}", "duration": duration, "domain": domain,
                        "sub_category": f"{domain} {index % 2}", "url": "",
                        "videoID": f"yt{counter:03d}", "question_id": f"{counter:03d}-{number}",
                        "task_type": "Counting", "question": f"question {number}",
                        "options": ["A. a", "B. b", "C. c", "D. d"],
                        "answer": "ABCD"[(counter + number) % 4],
                    })
    return pd.DataFrame(rows)


def test_stratified_videos_allocates_by_domain_and_is_deterministic():
    questions = fake_questions()
    first = stratified_videos(questions, {"short": 10, "medium": 10, "long": 10}, seed=1)
    second = stratified_videos(questions, {"short": 10, "medium": 10, "long": 10}, seed=1)
    assert list(first.videoID) == list(second.videoID)
    assert first.groupby("duration").size().to_dict() == {"long": 10, "medium": 10, "short": 10}
    short_domains = first[first.duration == "short"].domain.value_counts().to_dict()
    assert short_domains == {"Knowledge": 3, "Life Record": 3, "Sports Competition": 2,
                             "Film & Television": 2}


def test_included_videos_are_forced_in():
    questions = fake_questions()
    chosen = stratified_videos(questions, {"short": 10}, seed=1, include=["yt026", "yt001"])
    assert {"yt026", "yt001"} <= set(chosen.videoID)
    assert (chosen.domain == "Knowledge").sum() == 3


def test_questions_for_videos_and_slice_hash():
    questions = fake_questions()
    selected = questions_for_videos(questions, ["yt002", "yt001"])
    assert list(selected.question_id) == ["001-1", "001-2", "001-3", "002-1", "002-2", "002-3"]
    assert slice_hash(selected) == slice_hash(selected.iloc[::-1])
    changed = selected.copy()
    changed.loc[0, "answer"] = "D" if changed.loc[0, "answer"] != "D" else "A"
    assert slice_hash(changed) != slice_hash(selected)
    assert len(slice_hash(selected)) == 16


def test_load_slice_pilot_and_headline(monkeypatch):
    questions = fake_questions()
    monkeypatch.setattr(videomme, "headline_video_ids",
                        lambda csv_path=HEADLINE_CSV: ["yt001", "yt002", "yt003", "yt027",
                                                       "yt028", "yt029", "yt053", "yt054", "yt055"])
    headline = load_slice("headline", questions)
    assert len(headline) == 27
    pilot = load_slice("pilot", questions)
    assert pilot.groupby("duration").size().to_dict() == {"long": 6, "medium": 7, "short": 7}
    with pytest.raises(ValueError, match="unknown slice"):
        load_slice("everything", questions)


def test_headline_csv_is_in_the_repo():
    frame = pd.read_csv(HEADLINE_CSV, dtype=str)
    assert len(frame) == 100
    assert frame.duration.value_counts().to_dict() == {"short": 34, "medium": 33, "long": 33}


@pytest.mark.live
def test_headline_csv_matches_the_sampler_on_real_questions():
    questions = videomme.load_questions()
    assert len(questions) == 2700
    chosen = stratified_videos(questions, {"short": 34, "medium": 33, "long": 33})
    assert set(chosen.videoID) == set(videomme.headline_video_ids())
