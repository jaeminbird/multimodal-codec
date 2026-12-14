"""Video-MME questions and the frozen slices (headline, scale, pilot)."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import pandas as pd

from codec.config import REPO_ROOT

VIDEOMME_REPO = "lmms-eval/Video-MME"
VIDEOMME_REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"
QUESTIONS_FILE = "videomme/test-00000-of-00001.parquet"
SLICE_SEED = 20261201
HEADLINE_CSV = REPO_ROOT / "docs" / "research" / "headline_100videos.csv"
DURATION_ORDER = ("short", "medium", "long")
SLICE_NAMES = ("pilot", "headline", "scale")
SCALE_VIDEOS_PER_BUCKET = 150
PILOT_QUESTIONS_PER_BUCKET = {"short": 7, "medium": 7, "long": 6}


def load_questions(revision: str = VIDEOMME_REVISION) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(VIDEOMME_REPO, QUESTIONS_FILE, repo_type="dataset", revision=revision)
    questions = pd.read_parquet(path)
    questions["options"] = questions["options"].map(list)
    return questions


def headline_video_ids(csv_path: Path = HEADLINE_CSV) -> list[str]:
    return pd.read_csv(csv_path, dtype=str)["videoID"].tolist()


def stratified_videos(
    questions: pd.DataFrame,
    per_bucket: Mapping[str, int],
    seed: int = SLICE_SEED,
    include: Collection[str] = (),
) -> pd.DataFrame:
    """Sampler from benchmarks.md 5.3: proportional by domain (largest remainder),
    round-robin over subcategories, extended so `include` videos are always taken."""
    videos = questions.drop_duplicates("videoID")[["videoID", "duration", "domain", "sub_category"]]
    share = videos[videos.duration == "short"].domain.value_counts(normalize=True)
    included = set(include)
    picks = []
    for duration, count in per_bucket.items():
        raw = share * count
        allocation = raw.astype(int)
        for domain in (raw - allocation).sort_values(ascending=False).index[: count - allocation.sum()]:
            allocation[domain] += 1
        for domain, wanted in allocation.items():
            bucket = videos[(videos.duration == duration) & (videos.domain == domain)]
            forced = bucket[bucket.videoID.isin(included)]
            pool = bucket[~bucket.videoID.isin(included)].sample(frac=1, random_state=seed)
            pool = pool.assign(r=pool.groupby("sub_category").cumcount()).sort_values("r")
            picks.append(forced)
            picks.append(pool.drop(columns="r").head(max(0, wanted - len(forced))))
    return pd.concat(picks, ignore_index=True)


def questions_for_videos(questions: pd.DataFrame, video_ids: Iterable[str]) -> pd.DataFrame:
    wanted = set(video_ids)
    selected = questions[questions.videoID.isin(wanted)]
    return selected.sort_values("question_id").reset_index(drop=True)


def load_slice(name: str, questions: pd.DataFrame) -> pd.DataFrame:
    if name not in SLICE_NAMES:
        raise ValueError(f"unknown slice {name!r}; expected one of {SLICE_NAMES}")
    headline = headline_video_ids()
    if name == "scale":
        per_bucket = {duration: SCALE_VIDEOS_PER_BUCKET for duration in DURATION_ORDER}
        videos = stratified_videos(questions, per_bucket, include=headline)
        return questions_for_videos(questions, videos.videoID)
    headline_questions = questions_for_videos(questions, headline)
    if name == "headline":
        return headline_questions
    parts = [
        headline_questions[headline_questions.duration == duration].head(count)
        for duration, count in PILOT_QUESTIONS_PER_BUCKET.items()
    ]
    return pd.concat(parts).sort_values("question_id").reset_index(drop=True)


def slice_hash(questions: pd.DataFrame) -> str:
    pairs = sorted(f"{qid}:{answer}" for qid, answer in zip(questions.question_id, questions.answer))
    return hashlib.sha256("\n".join(pairs).encode("utf-8")).hexdigest()[:16]
