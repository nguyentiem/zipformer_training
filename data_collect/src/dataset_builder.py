"""Speaker-disjoint train/dev/test splitting and Lhotse CutSet export."""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import SplitConfig
from .whisper_verifier import VerifiedClip

logger = logging.getLogger(__name__)


def split_clips(
    clips: list[VerifiedClip],
    cfg: SplitConfig,
) -> tuple[dict[str, list[VerifiedClip]], str]:
    """Split verified clips into train, dev, and test sets.

    Attempts speaker-disjoint splitting first (by speaker_id / YouTube channel_id).
    If fewer than 3 unique speakers exist, falls back to video-disjoint (if >=3 videos)
    or clip-level stratified split with a clear warning.

    Returns:
        (splits_dict, split_mode) where splits_dict has keys 'train', 'dev', 'test'
        and split_mode is one of 'speaker_disjoint', 'video_disjoint', 'clip_random'.
    """
    if not clips:
        return {"train": [], "dev": [], "test": []}, "empty"

    ratio_sum = cfg.train_ratio + cfg.dev_ratio + cfg.test_ratio
    ratios = {
        "train": cfg.train_ratio / ratio_sum,
        "dev": cfg.dev_ratio / ratio_sum,
        "test": cfg.test_ratio / ratio_sum,
    }
    rng = random.Random(cfg.seed)

    def _pack_groups(groups: dict[str, list[VerifiedClip]]) -> dict[str, list[VerifiedClip]]:
        total_dur = sum(c.duration for g in groups.values() for c in g)
        target_dur = {k: total_dur * r for k, r in ratios.items()}
        current_dur = {"train": 0.0, "dev": 0.0, "test": 0.0}
        result: dict[str, list[VerifiedClip]] = {"train": [], "dev": [], "test": []}

        # Sort groups by duration descending (deterministic shuffle first for ties)
        items = list(groups.items())
        rng.shuffle(items)
        items.sort(key=lambda kv: sum(c.duration for c in kv[1]), reverse=True)

        # Reserve the two smallest groups for dev and test if needed so they are never empty
        active_splits = [k for k, r in ratios.items() if r > 0]
        if len(items) >= len(active_splits):
            # Assign largest groups greedily by relative deficit, ensuring non-empty dev/test
            remaining = list(items)
            # First ensure every split with ratio > 0 gets at least one group:
            # pick largest for train, smallest suitable for dev & test
            if "train" in active_splits:
                grp_id, grp_clips = remaining.pop(0)
                result["train"].extend(grp_clips)
                current_dur["train"] += sum(c.duration for c in grp_clips)

            for small_split in ("dev", "test"):
                if small_split in active_splits and remaining:
                    # Pick the group whose duration is closest to target_dur[small_split]
                    best_i = min(
                        range(len(remaining)),
                        key=lambda idx: abs(
                            sum(c.duration for c in remaining[idx][1]) - target_dur[small_split]
                        ),
                    )
                    _, grp_clips = remaining.pop(best_i)
                    result[small_split].extend(grp_clips)
                    current_dur[small_split] += sum(c.duration for c in grp_clips)

            for _, grp_clips in remaining:
                grp_dur = sum(c.duration for c in grp_clips)
                # Choose split with largest relative deficit
                best_split = max(
                    active_splits,
                    key=lambda s: (target_dur[s] - current_dur[s]) / max(target_dur[s], 1e-6),
                )
                result[best_split].extend(grp_clips)
                current_dur[best_split] += grp_dur
        else:
            for _, grp_clips in items:
                result["train"].extend(grp_clips)

        return result

    if cfg.speaker_disjoint:
        by_speaker: dict[str, list[VerifiedClip]] = defaultdict(list)
        for c in clips:
            by_speaker[c.speaker_id].append(c)

        if len(by_speaker) >= 3:
            return _pack_groups(by_speaker), "speaker_disjoint"

        logger.warning(
            "Chỉ có %d speaker duy nhất (< 3), không thể chia 3 tập speaker-disjoint hoàn toàn. "
            "Thử fallback sang video-disjoint...",
            len(by_speaker),
        )
        by_video: dict[str, list[VerifiedClip]] = defaultdict(list)
        for c in clips:
            by_video[c.video_id].append(c)

        if len(by_video) >= 3:
            return _pack_groups(by_video), "video_disjoint"

        logger.warning(
            "Chỉ có %d video duy nhất (< 3), fallback sang chia ngẫu nhiên theo clip.",
            len(by_video),
        )

    # Clip-level deterministic split
    shuffled = list(clips)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_dev = max(1, round(n * ratios["dev"])) if n >= 3 and ratios["dev"] > 0 else 0
    n_test = max(1, round(n * ratios["test"])) if n >= 3 and ratios["test"] > 0 else 0
    n_train = max(0, n - n_dev - n_test)

    return (
        {
            "train": shuffled[:n_train],
            "dev": shuffled[n_train : n_train + n_dev],
            "test": shuffled[n_train + n_dev :],
        },
        "clip_random",
    )


def export_lhotse_cutsets(
    splits: dict[str, list[VerifiedClip]],
    output_dir: Path,
    language_name: str = "Vietnamese",
) -> dict[str, Path]:
    """Convert split clips into Lhotse CutSets: cuts_train.jsonl.gz, cuts_dev.jsonl.gz, cuts_test.jsonl.gz."""
    from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

    output_dir.mkdir(parents=True, exist_ok=True)
    exported_paths: dict[str, Path] = {}

    for split_name in ("train", "dev", "test"):
        split_items = splits.get(split_name, [])
        cuts: list[MonoCut] = []

        for clip in split_items:
            recording = Recording.from_file(clip.audio_path, recording_id=clip.clip_id)
            supervision = SupervisionSegment(
                id=clip.clip_id,
                recording_id=recording.id,
                start=0.0,
                duration=recording.duration,
                channel=0,
                text=clip.text,
                language=language_name,
                speaker=clip.speaker_id,
                custom={
                    "video_id": clip.video_id,
                    "cer": clip.cer,
                    "wer": clip.wer,
                    "subtitle_norm": clip.subtitle_norm,
                    "asr_norm": clip.asr_norm,
                    "transcript_source": clip.transcript_source,
                    "source_url": clip.source_url,
                    "channel_name": clip.channel_name,
                },
            )
            cut = MonoCut(
                id=clip.clip_id,
                start=0.0,
                duration=recording.duration,
                channel=0,
                recording=recording,
                supervisions=[supervision],
            )
            cuts.append(cut)

        cut_set = CutSet.from_cuts(cuts)
        out_path = output_dir / f"cuts_{split_name}.jsonl.gz"
        cut_set.to_file(out_path)
        exported_paths[split_name] = out_path
        logger.info(
            "Đã xuất %s: %d cuts (%.2f giờ)",
            out_path,
            len(cuts),
            sum(c.duration for c in cuts) / 3600.0,
        )

    return exported_paths


def save_dataset_summary(
    splits: dict[str, list[VerifiedClip]],
    split_mode: str,
    total_rejected: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Write human-readable JSON summary and per-split manifests."""
    output_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, Any] = {}
    speaker_sets: dict[str, set[str]] = {}

    for name in ("train", "dev", "test"):
        items = splits.get(name, [])
        durs = [c.duration for c in items]
        cers = [c.cer for c in items]
        spk = {c.speaker_id for c in items}
        speaker_sets[name] = spk
        split_stats[name] = {
            "num_clips": len(items),
            "num_speakers": len(spk),
            "total_seconds": round(sum(durs), 2),
            "total_hours": round(sum(durs) / 3600.0, 4),
            "min_duration": round(min(durs), 3) if durs else 0.0,
            "max_duration": round(max(durs), 3) if durs else 0.0,
            "avg_duration": round(sum(durs) / len(durs), 3) if durs else 0.0,
            "avg_cer": round(sum(cers) / len(cers), 4) if cers else 0.0,
        }

        manifest_path = output_dir / f"manifest_{name}.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    overlap_train_dev = speaker_sets["train"] & speaker_sets["dev"]
    overlap_train_test = speaker_sets["train"] & speaker_sets["test"]
    overlap_dev_test = speaker_sets["dev"] & speaker_sets["test"]

    summary = {
        "split_mode": split_mode,
        "speaker_disjoint_verified": not (
            overlap_train_dev or overlap_train_test or overlap_dev_test
        ),
        "total_verified_clips": sum(len(v) for v in splits.values()),
        "total_rejected_clips": total_rejected,
        "total_hours": round(
            sum(s["total_seconds"] for s in split_stats.values()) / 3600.0, 4
        ),
        "splits": split_stats,
    }

    summary_path = output_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary
