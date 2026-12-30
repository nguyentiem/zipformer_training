"""Silero VAD speech detection, subtitle timestamp alignment, and <20s clip splitting."""

from __future__ import annotations

import logging
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import AudioConfig, VadSplitConfig
from .downloader import SubtitleCue

logger = logging.getLogger(__name__)


@dataclass
class SpeechInterval:
    start: float
    end: float


@dataclass
class AlignedSegment:
    clip_id: str
    video_id: str
    speaker_id: str
    start: float
    end: float
    duration: float
    subtitle_text: str
    audio_path: Optional[str] = None


class SileroVadDetector:
    """Wrapper around Silero VAD (supports `silero-vad` pip package or `torch.hub`)."""

    def __init__(self, cfg: VadSplitConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._get_speech_timestamps = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            try:
                self._model = load_silero_vad(onnx=True)
                logger.info("Đã tải Silero VAD (ONNX Runtime) từ gói silero-vad.")
            except Exception:
                self._model = load_silero_vad(onnx=False)
                logger.info("Đã tải Silero VAD (PyTorch) từ gói silero-vad.")
            self._get_speech_timestamps = get_speech_timestamps
        except ImportError:
            import torch

            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self._model = model
            self._get_speech_timestamps = utils[0]
            logger.info("Đã tải Silero VAD từ torch.hub.")

    def detect_speech(self, wav_path: Path | str, sample_rate: int = 16000) -> list[SpeechInterval]:
        """Run Silero VAD on a 16kHz mono WAV file and return speech intervals in seconds."""
        self._load()
        import numpy as np
        import soundfile as sf
        import torch

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != sample_rate:
            raise ValueError(
                f"Silero VAD yêu cầu sample_rate={sample_rate}, nhưng nhận được {sr} từ {wav_path}"
            )

        wav_tensor = torch.from_numpy(np.ascontiguousarray(audio))
        timestamps = self._get_speech_timestamps(
            wav_tensor,
            self._model,
            threshold=self.cfg.threshold,
            sampling_rate=sample_rate,
            min_speech_duration_ms=self.cfg.min_speech_duration_ms,
            min_silence_duration_ms=self.cfg.min_silence_duration_ms,
            return_seconds=True,
        )
        return [SpeechInterval(start=float(t["start"]), end=float(t["end"])) for t in timestamps]


def _merge_close_cues(cues: list[SubtitleCue], cfg: VadSplitConfig) -> list[SubtitleCue]:
    """Merge adjacent subtitle cues separated by tiny gaps while staying <= soft_max_clip_duration."""
    if not cues:
        return []

    merged: list[SubtitleCue] = [
        SubtitleCue(
            start=cues[0].start,
            end=cues[0].end,
            raw_text=cues[0].raw_text,
            clean_text=cues[0].clean_text,
        )
    ]
    for cue in cues[1:]:
        prev = merged[-1]
        gap = cue.start - prev.end
        combined_dur = cue.end - prev.start
        if gap <= cfg.merge_gap_sec and combined_dur <= cfg.soft_max_clip_duration:
            prev.end = max(prev.end, cue.end)
            prev.raw_text = f"{prev.raw_text} {cue.raw_text}".strip()
            prev.clean_text = f"{prev.clean_text} {cue.clean_text}".strip()
        else:
            merged.append(
                SubtitleCue(
                    start=cue.start,
                    end=cue.end,
                    raw_text=cue.raw_text,
                    clean_text=cue.clean_text,
                )
            )
    return merged


def _split_long_segment_by_vad(
    start: float,
    end: float,
    text: str,
    vad_inside: list[SpeechInterval],
    cfg: VadSplitConfig,
) -> list[tuple[float, float, str]]:
    """Recursively split a segment exceeding hard_max_clip_duration at internal VAD pauses."""
    dur = end - start
    if dur <= cfg.hard_max_clip_duration:
        return [(start, end, text)]

    if len(vad_inside) < 2:
        # No internal VAD pause to split cleanly; drop oversized clip
        return []

    mid_time = (start + end) / 2.0
    best_idx = -1
    best_score = -1.0

    for idx in range(len(vad_inside) - 1):
        left_end = vad_inside[idx].end
        right_start = vad_inside[idx + 1].start
        pause_dur = right_start - left_end
        if pause_dur <= 0:
            continue
        split_t = (left_end + right_start) / 2.0
        # Ensure both halves make meaningful progress
        if split_t - start < cfg.min_clip_duration or end - split_t < cfg.min_clip_duration:
            continue
        # Prefer larger pauses closer to the midpoint
        closeness = 1.0 - abs(split_t - mid_time) / (dur / 2.0)
        score = pause_dur * (0.5 + 0.5 * max(0.0, closeness))
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return []

    left_vads = vad_inside[: best_idx + 1]
    right_vads = vad_inside[best_idx + 1 :]
    left_end = min(end, left_vads[-1].end + cfg.speech_pad_sec)
    right_start = max(start, right_vads[0].start - cfg.speech_pad_sec)
    if left_end > right_start:
        mid = (left_vads[-1].end + right_vads[0].start) / 2.0
        left_end = mid
        right_start = mid

    # Proportionally split text by speech duration ratio (verified later by Whisper CER)
    words = text.split()
    if len(words) < 2:
        return []
    ratio = (left_end - start) / max(dur, 1e-6)
    split_word_idx = max(1, min(len(words) - 1, round(len(words) * ratio)))
    left_text = " ".join(words[:split_word_idx])
    right_text = " ".join(words[split_word_idx:])

    return _split_long_segment_by_vad(start, left_end, left_text, left_vads, cfg) + (
        _split_long_segment_by_vad(right_start, end, right_text, right_vads, cfg)
    )


def align_and_split_cues(
    cues: list[SubtitleCue],
    speech_intervals: list[SpeechInterval],
    total_duration: float,
    video_id: str,
    speaker_id: str,
    cfg: VadSplitConfig,
) -> list[AlignedSegment]:
    """Align subtitle cues to Silero VAD speech boundaries, trim silence, and enforce <20s clips."""
    merged = _merge_close_cues(cues, cfg)
    results: list[AlignedSegment] = []
    clip_idx = 0

    for i, cue in enumerate(merged):
        # Compute safe non-overlapping search bounds using neighboring cues
        prev_end = merged[i - 1].end if i > 0 else 0.0
        next_start = merged[i + 1].start if i + 1 < len(merged) else total_duration

        left_limit = max(0.0, cue.start - cfg.max_alignment_shift_sec)
        if i > 0:
            left_limit = max(left_limit, (prev_end + cue.start) / 2.0 if cue.start >= prev_end else cue.start)

        right_limit = min(total_duration, cue.end + cfg.max_alignment_shift_sec)
        if i + 1 < len(merged):
            right_limit = min(
                right_limit,
                (cue.end + next_start) / 2.0 if next_start >= cue.end else cue.end,
            )

        # Find VAD intervals overlapping the cue (within shift window)
        overlapping: list[SpeechInterval] = []
        for sp in speech_intervals:
            if sp.end <= left_limit:
                continue
            if sp.start >= right_limit:
                break
            # Require overlap with the original cue or within shift window
            clipped_start = max(sp.start, left_limit)
            clipped_end = min(sp.end, right_limit)
            if clipped_end > clipped_start:
                overlapping.append(SpeechInterval(start=clipped_start, end=clipped_end))

        if not overlapping:
            continue

        aligned_start = max(left_limit, overlapping[0].start - cfg.speech_pad_sec)
        aligned_end = min(right_limit, overlapping[-1].end + cfg.speech_pad_sec)

        sub_segments = _split_long_segment_by_vad(
            aligned_start, aligned_end, cue.clean_text, overlapping, cfg
        )

        for seg_start, seg_end, seg_text in sub_segments:
            dur = seg_end - seg_start
            if dur < cfg.min_clip_duration or dur > cfg.hard_max_clip_duration:
                continue
            clip_idx += 1
            results.append(
                AlignedSegment(
                    clip_id=f"{video_id}_{clip_idx:05d}",
                    video_id=video_id,
                    speaker_id=speaker_id,
                    start=round(seg_start, 3),
                    end=round(seg_end, 3),
                    duration=round(dur, 3),
                    subtitle_text=seg_text,
                )
            )

    return results


def segment_by_vad_only(
    speech_intervals: list[SpeechInterval],
    total_duration: float,
    video_id: str,
    speaker_id: str,
    cfg: VadSplitConfig,
) -> list[AlignedSegment]:
    """Create <20s speech segments purely from Silero VAD intervals (used when video has no subtitles).

    Merges adjacent speech intervals separated by short pauses while keeping every clip
    <= soft_max_clip_duration (18s) and strictly < hard_max_clip_duration (19.9s).
    """
    if not speech_intervals:
        return []

    grouped: list[SpeechInterval] = []
    for sp in speech_intervals:
        if sp.end - sp.start > cfg.hard_max_clip_duration:
            # Skip single uninterrupted speech block > 20s to avoid mid-word cuts
            continue
        if not grouped:
            grouped.append(SpeechInterval(start=sp.start, end=sp.end))
            continue

        prev = grouped[-1]
        gap = sp.start - prev.end
        combined_dur = sp.end - prev.start
        if gap <= max(cfg.merge_gap_sec, 0.6) and combined_dur <= cfg.soft_max_clip_duration:
            prev.end = sp.end
        else:
            grouped.append(SpeechInterval(start=sp.start, end=sp.end))

    results: list[AlignedSegment] = []
    clip_idx = 0
    for i, grp in enumerate(grouped):
        prev_end = grouped[i - 1].end if i > 0 else 0.0
        next_start = grouped[i + 1].start if i + 1 < len(grouped) else total_duration

        start = max(0.0, grp.start - cfg.speech_pad_sec)
        if i > 0:
            start = max(start, (prev_end + grp.start) / 2.0)

        end = min(total_duration, grp.end + cfg.speech_pad_sec)
        if i + 1 < len(grouped):
            end = min(end, (grp.end + next_start) / 2.0)

        dur = end - start
        if dur < cfg.min_clip_duration or dur > cfg.hard_max_clip_duration:
            continue

        clip_idx += 1
        results.append(
            AlignedSegment(
                clip_id=f"{video_id}_{clip_idx:05d}",
                video_id=video_id,
                speaker_id=speaker_id,
                start=round(start, 3),
                end=round(end, 3),
                duration=round(dur, 3),
                subtitle_text="",
            )
        )

    return results


def export_clips_wav(
    vocals_wav: Path | str,
    segments: list[AlignedSegment],
    clips_dir: Path,
    audio_cfg: AudioConfig,
) -> list[AlignedSegment]:
    """Slice vocals_16k_mono.wav into individual 16kHz Mono 16-bit PCM WAV clips."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    exported: list[AlignedSegment] = []

    with wave.open(str(vocals_wav), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()

        if sr != audio_cfg.sample_rate or nch != audio_cfg.channels or sw != 2:
            raise ValueError(
                f"File {vocals_wav} không đúng chuẩn 16kHz/Mono/16-bit PCM "
                f"(nhận được sr={sr}, ch={nch}, sampwidth={sw})."
            )

        for seg in segments:
            start_frame = max(0, int(round(seg.start * sr)))
            end_frame = min(total_frames, int(round(seg.end * sr)))
            n_frames = end_frame - start_frame
            if n_frames <= 0:
                continue

            wf.setpos(start_frame)
            frames = wf.readframes(n_frames)

            out_wav = clips_dir / f"{seg.clip_id}.wav"
            with wave.open(str(out_wav), "wb") as out_f:
                out_f.setnchannels(audio_cfg.channels)
                out_f.setsampwidth(2)  # 16-bit PCM
                out_f.setframerate(audio_cfg.sample_rate)
                out_f.writeframes(frames)

            seg.audio_path = str(out_wav.resolve())
            seg.duration = round(n_frames / sr, 3)
            exported.append(seg)

    return exported


def get_wav_duration(wav_path: Path | str) -> float:
    """Return duration of a WAV file in seconds using stdlib wave."""
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())
