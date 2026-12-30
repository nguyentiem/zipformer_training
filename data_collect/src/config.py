"""Configuration dataclasses and YAML loader for the YouTube Vietnamese ASR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DownloadConfig:
    language: str = "vi"
    allow_auto_captions: bool = False
    fallback_asr_if_no_sub: bool = True
    strict_original_language: bool = True
    cookies_from_browser: Optional[str] = None
    cookies_file: Optional[str] = None
    max_retries: int = 3


@dataclass
class DemucsConfig:
    enabled: bool = True
    model: str = "htdemucs"
    two_stems: str = "vocals"
    device: str = "auto"
    segment: Optional[int] = None
    jobs: int = 2


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    subtype: str = "PCM_16"


@dataclass
class VadSplitConfig:
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 250
    speech_pad_sec: float = 0.12
    min_clip_duration: float = 1.0
    soft_max_clip_duration: float = 18.0
    hard_max_clip_duration: float = 19.9
    max_alignment_shift_sec: float = 1.5
    merge_gap_sec: float = 0.4


@dataclass
class VerifierConfig:
    enabled: bool = True
    backend: str = "sherpa_onnx"  # "sherpa_onnx" or "faster_whisper"

    # sherpa-onnx (Zipformer-30M-RNNT) options
    sherpa_model_dir: str = "models/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
    sherpa_auto_download: bool = True
    sherpa_download_url: str = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2"
    )
    sherpa_prefer_int8: bool = True
    sherpa_num_threads: int = 4
    sherpa_decoding_method: str = "greedy_search"
    sherpa_batch_size: int = 16

    # faster-whisper options
    model_size: str = "large-v3-turbo"
    language: str = "vi"
    device: str = "auto"
    compute_type: str = "auto"
    beam_size: int = 5

    # Shared CER filtering options
    max_cer: float = 0.15
    min_text_chars: int = 3
    min_chars_per_sec: float = 2.0
    max_chars_per_sec: float = 30.0
    preferred_transcript: str = "subtitle"


# Backward-compatible alias
WhisperConfig = VerifierConfig


@dataclass
class SplitConfig:
    train_ratio: float = 0.90
    dev_ratio: float = 0.05
    test_ratio: float = 0.05
    seed: int = 42
    speaker_disjoint: bool = True


@dataclass
class PipelineConfig:
    download: DownloadConfig = field(default_factory=DownloadConfig)
    demucs: DemucsConfig = field(default_factory=DemucsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad_split: VadSplitConfig = field(default_factory=VadSplitConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    @property
    def whisper(self) -> VerifierConfig:
        """Backward-compatible alias for verifier config."""
        return self.verifier

    @classmethod
    def from_yaml(cls, path: Path | str) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        def _build(dc_cls, *keys: str):
            section: dict[str, Any] = {}
            for key in keys:
                if raw.get(key):
                    section = raw[key]
                    break
            valid = {k: v for k, v in section.items() if hasattr(dc_cls, k)}
            return dc_cls(**valid)

        return cls(
            download=_build(DownloadConfig, "download"),
            demucs=_build(DemucsConfig, "demucs"),
            audio=_build(AudioConfig, "audio"),
            vad_split=_build(VadSplitConfig, "vad_split"),
            verifier=_build(VerifierConfig, "verifier", "whisper"),
            split=_build(SplitConfig, "split"),
        )


def resolve_device(device: str) -> str:
    """Resolve 'auto' to 'cuda' if PyTorch CUDA is available, else 'cpu'."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
