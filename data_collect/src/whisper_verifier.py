"""Cross-verification of YouTube clips using sherpa-onnx (Zipformer-30M-RNNT) or faster-whisper."""

from __future__ import annotations

import logging
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import VerifierConfig, resolve_device
from .vad_splitter import AlignedSegment
from .vi_text_norm import normalize_vi_text

logger = logging.getLogger(__name__)


@dataclass
class VerifiedClip:
    clip_id: str
    video_id: str
    speaker_id: str
    audio_path: str
    start: float
    end: float
    duration: float
    text: str  # Final normalized transcript
    subtitle_norm: str
    asr_norm: str
    cer: float
    wer: float
    transcript_source: str = "subtitle_verified"  # "subtitle_verified" or "asr_generated"
    source_url: str = ""
    channel_name: str = ""

    @property
    def whisper_norm(self) -> str:
        """Backward-compatible alias for asr_norm."""
        return self.asr_norm


@dataclass
class RejectedClip:
    clip_id: str
    video_id: str
    reason: str
    subtitle_norm: str
    asr_norm: str
    cer: float
    duration: float


def _levenshtein(seq1: list[str] | str, seq2: list[str] | str) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    len1, len2 = len(seq1), len(seq2)
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1

    prev = list(range(len2 + 1))
    for i in range(1, len1 + 1):
        curr = [i] + [0] * len2
        c1 = seq1[i - 1]
        for j in range(1, len2 + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len2]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) between two normalized strings."""
    ref = reference.strip()
    hyp = hypothesis.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) between two normalized strings."""
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def resolve_sherpa_model_files(
    model_dir: Path | str,
    prefer_int8: bool = True,
) -> dict[str, Path]:
    """Locate encoder, decoder, joiner ONNX files and tokens.txt in a sherpa-onnx model folder.

    Supports both short names (`encoder.int8.onnx`) and epoch names (`encoder-epoch-20-avg-10.int8.onnx`).
    """
    root = Path(model_dir)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục model sherpa-onnx: {root}")

    def _pick_onnx(role: str) -> Path:
        candidates = sorted(root.glob(f"*{role}*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"Không tìm thấy file *{role}*.onnx trong {root}")
        int8_files = [p for p in candidates if ".int8." in p.name.lower()]
        fp32_files = [p for p in candidates if ".int8." not in p.name.lower()]
        if prefer_int8 and int8_files:
            return int8_files[0]
        if not prefer_int8 and fp32_files:
            return fp32_files[0]
        return candidates[0]

    tokens_path = root / "tokens.txt"
    if not tokens_path.exists():
        token_matches = sorted(root.glob("*tokens*.txt"))
        if not token_matches:
            raise FileNotFoundError(f"Không tìm thấy tokens.txt trong {root}")
        tokens_path = token_matches[0]

    return {
        "encoder": _pick_onnx("encoder"),
        "decoder": _pick_onnx("decoder"),
        "joiner": _pick_onnx("joiner"),
        "tokens": tokens_path,
    }


def ensure_sherpa_model_downloaded(cfg: VerifierConfig) -> Path:
    """Ensure the sherpa-onnx Zipformer model directory exists, downloading if configured."""
    model_dir = Path(cfg.sherpa_model_dir)
    if model_dir.exists() and any(model_dir.glob("*encoder*.onnx")):
        return model_dir

    if not cfg.sherpa_auto_download:
        raise FileNotFoundError(
            f"Không tìm thấy model sherpa-onnx tại {model_dir}. "
            "Hãy tải model hoặc bật sherpa_auto_download: true."
        )

    parent_dir = model_dir.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    archive_name = Path(cfg.sherpa_download_url).name or "sherpa_model.tar.bz2"
    archive_path = parent_dir / archive_name

    logger.info("Đang tải model sherpa-onnx Zipformer từ %s ...", cfg.sherpa_download_url)
    urllib.request.urlretrieve(cfg.sherpa_download_url, archive_path)

    logger.info("Đang giải nén %s vào %s ...", archive_path.name, parent_dir)
    with tarfile.open(archive_path, "r:*") as tar:
        tar.extractall(path=parent_dir)

    try:
        archive_path.unlink()
    except OSError:
        pass

    if model_dir.exists() and any(model_dir.glob("*encoder*.onnx")):
        return model_dir

    # In case tarball extracted into a slightly different folder name under parent_dir
    for sub in sorted(parent_dir.iterdir()):
        if sub.is_dir() and any(sub.glob("*encoder*.onnx")):
            return sub

    raise FileNotFoundError(
        f"Đã giải nén {archive_name} nhưng không tìm thấy file *encoder*.onnx trong {parent_dir}"
    )


class BaseVerifier:
    """Base ASR cross-verifier with shared Vietnamese text normalization & CER filtering."""

    def __init__(self, cfg: VerifierConfig) -> None:
        self.cfg = cfg

    def transcribe_batch(self, audio_paths: list[str]) -> list[str]:
        raise NotImplementedError

    def verify_segments(
        self,
        segments: list[AlignedSegment],
        source_url: str = "",
        channel_name: str = "",
    ) -> tuple[list[VerifiedClip], list[RejectedClip]]:
        """Normalize transcripts, cross-check with ASR backend, and keep only low-CER clips."""
        verified: list[VerifiedClip] = []
        rejected: list[RejectedClip] = []

        # Pre-filter by text length & speaking rate before running ASR
        candidates: list[tuple[AlignedSegment, str]] = []
        for seg in segments:
            if not seg.audio_path:
                continue

            sub_norm = normalize_vi_text(seg.subtitle_text, clean_subtitles=True)
            if len(sub_norm) < self.cfg.min_text_chars:
                rejected.append(
                    RejectedClip(
                        clip_id=seg.clip_id,
                        video_id=seg.video_id,
                        reason="text_too_short",
                        subtitle_norm=sub_norm,
                        asr_norm="",
                        cer=1.0,
                        duration=seg.duration,
                    )
                )
                continue

            chars_per_sec = len(sub_norm) / max(seg.duration, 1e-3)
            if (
                chars_per_sec < self.cfg.min_chars_per_sec
                or chars_per_sec > self.cfg.max_chars_per_sec
            ):
                rejected.append(
                    RejectedClip(
                        clip_id=seg.clip_id,
                        video_id=seg.video_id,
                        reason=f"abnormal_speaking_rate ({chars_per_sec:.1f} chars/s)",
                        subtitle_norm=sub_norm,
                        asr_norm="",
                        cer=1.0,
                        duration=seg.duration,
                    )
                )
                continue

            candidates.append((seg, sub_norm))

        if not candidates:
            return verified, rejected

        if self.cfg.enabled:
            audio_paths = [seg.audio_path for seg, _ in candidates if seg.audio_path]
            raw_hyps = self.transcribe_batch(audio_paths)
        else:
            raw_hyps = [sub_norm for _, sub_norm in candidates]

        for (seg, sub_norm), raw_hyp in zip(candidates, raw_hyps):
            hyp_norm = (
                normalize_vi_text(raw_hyp, clean_subtitles=False)
                if self.cfg.enabled
                else sub_norm
            )
            cer = compute_cer(sub_norm, hyp_norm) if self.cfg.enabled else 0.0
            wer = compute_wer(sub_norm, hyp_norm) if self.cfg.enabled else 0.0

            if self.cfg.enabled and cer > self.cfg.max_cer:
                rejected.append(
                    RejectedClip(
                        clip_id=seg.clip_id,
                        video_id=seg.video_id,
                        reason=f"high_cer ({cer:.3f} > {self.cfg.max_cer})",
                        subtitle_norm=sub_norm,
                        asr_norm=hyp_norm,
                        cer=round(cer, 4),
                        duration=seg.duration,
                    )
                )
                continue

            use_asr = self.cfg.preferred_transcript in ("asr", "whisper")
            final_text = hyp_norm if (use_asr and hyp_norm) else sub_norm

            verified.append(
                VerifiedClip(
                    clip_id=seg.clip_id,
                    video_id=seg.video_id,
                    speaker_id=seg.speaker_id,
                    audio_path=str(seg.audio_path),
                    start=seg.start,
                    end=seg.end,
                    duration=seg.duration,
                    text=final_text,
                    subtitle_norm=sub_norm,
                    asr_norm=hyp_norm,
                    cer=round(cer, 4),
                    wer=round(wer, 4),
                    transcript_source="asr_verified" if (use_asr and hyp_norm) else "subtitle_verified",
                    source_url=source_url,
                    channel_name=channel_name,
                )
            )

        return verified, rejected

    def transcribe_segments_as_pseudo_labels(
        self,
        segments: list[AlignedSegment],
        source_url: str = "",
        channel_name: str = "",
    ) -> tuple[list[VerifiedClip], list[RejectedClip]]:
        """Generate normalized Vietnamese transcripts directly via ASR when a video has no subtitles."""
        verified: list[VerifiedClip] = []
        rejected: list[RejectedClip] = []

        valid_segs = [seg for seg in segments if seg.audio_path]
        if not valid_segs:
            return verified, rejected

        if not self.cfg.enabled:
            logger.warning("ASR verifier đang bị tắt, không thể tự tạo transcript cho video không có sub.")
            return verified, rejected

        audio_paths = [str(seg.audio_path) for seg in valid_segs]
        raw_hyps = self.transcribe_batch(audio_paths)

        for seg, raw_hyp in zip(valid_segs, raw_hyps):
            hyp_norm = normalize_vi_text(raw_hyp, clean_subtitles=False)
            if len(hyp_norm) < self.cfg.min_text_chars:
                rejected.append(
                    RejectedClip(
                        clip_id=seg.clip_id,
                        video_id=seg.video_id,
                        reason="asr_text_too_short",
                        subtitle_norm="",
                        asr_norm=hyp_norm,
                        cer=0.0,
                        duration=seg.duration,
                    )
                )
                continue

            chars_per_sec = len(hyp_norm) / max(seg.duration, 1e-3)
            if (
                chars_per_sec < self.cfg.min_chars_per_sec
                or chars_per_sec > self.cfg.max_chars_per_sec
            ):
                rejected.append(
                    RejectedClip(
                        clip_id=seg.clip_id,
                        video_id=seg.video_id,
                        reason=f"abnormal_speaking_rate ({chars_per_sec:.1f} chars/s)",
                        subtitle_norm="",
                        asr_norm=hyp_norm,
                        cer=0.0,
                        duration=seg.duration,
                    )
                )
                continue

            verified.append(
                VerifiedClip(
                    clip_id=seg.clip_id,
                    video_id=seg.video_id,
                    speaker_id=seg.speaker_id,
                    audio_path=str(seg.audio_path),
                    start=seg.start,
                    end=seg.end,
                    duration=seg.duration,
                    text=hyp_norm,
                    subtitle_norm="",
                    asr_norm=hyp_norm,
                    cer=0.0,
                    wer=0.0,
                    transcript_source="asr_generated",
                    source_url=source_url,
                    channel_name=channel_name,
                )
            )

        return verified, rejected


class SherpaOnnxVerifier(BaseVerifier):
    """Fast, lightweight Zipformer-30M-RNNT verifier powered by sherpa-onnx (ONNX Runtime)."""

    def __init__(self, cfg: VerifierConfig) -> None:
        super().__init__(cfg)
        self._recognizer = None

    def _load(self) -> None:
        if self._recognizer is not None or not self.cfg.enabled:
            return
        import sherpa_onnx

        model_dir = ensure_sherpa_model_downloaded(self.cfg)
        files = resolve_sherpa_model_files(model_dir, prefer_int8=self.cfg.sherpa_prefer_int8)
        provider = resolve_device(self.cfg.device)

        logger.info(
            "Đang tải sherpa-onnx Zipformer RNNT từ %s (encoder=%s, provider=%s, threads=%d)...",
            model_dir,
            files["encoder"].name,
            provider,
            self.cfg.sherpa_num_threads,
        )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            tokens=str(files["tokens"]),
            num_threads=self.cfg.sherpa_num_threads,
            decoding_method=self.cfg.sherpa_decoding_method,
            provider=provider,
        )

    def transcribe_batch(self, audio_paths: list[str]) -> list[str]:
        self._load()
        import soundfile as sf

        results: list[str] = []
        batch_size = max(1, self.cfg.sherpa_batch_size)

        for i in range(0, len(audio_paths), batch_size):
            batch_paths = audio_paths[i : i + batch_size]
            streams = []
            for path in batch_paths:
                samples, sr = sf.read(path, dtype="float32")
                if samples.ndim > 1:
                    samples = samples[:, 0]
                stream = self._recognizer.create_stream()
                stream.accept_waveform(sr, samples)
                streams.append(stream)

            self._recognizer.decode_streams(streams)
            results.extend(s.result.text.strip() for s in streams)

        return results


class WhisperVerifier(BaseVerifier):
    """Cross-verifier using faster-whisper (large-v3-turbo / medium / small / etc.)."""

    def __init__(self, cfg: VerifierConfig) -> None:
        super().__init__(cfg)
        self._model = None

    def _load(self) -> None:
        if self._model is not None or not self.cfg.enabled:
            return
        from faster_whisper import WhisperModel

        device = resolve_device(self.cfg.device)
        compute_type = self.cfg.compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        logger.info(
            "Đang tải faster-whisper model='%s' (device=%s, compute_type=%s)...",
            self.cfg.model_size,
            device,
            compute_type,
        )
        self._model = WhisperModel(
            self.cfg.model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe_clip(self, audio_path: str) -> str:
        self._load()
        segments, _info = self._model.transcribe(
            audio_path,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def transcribe_batch(self, audio_paths: list[str]) -> list[str]:
        return [self.transcribe_clip(p) for p in audio_paths]


def create_verifier(cfg: VerifierConfig) -> BaseVerifier:
    """Factory that returns the configured ASR cross-verifier."""
    backend = cfg.backend.lower().strip()
    if backend in ("sherpa_onnx", "sherpa-onnx", "zipformer"):
        return SherpaOnnxVerifier(cfg)
    if backend in ("faster_whisper", "faster-whisper", "whisper"):
        return WhisperVerifier(cfg)
    raise ValueError(
        f"Verifier backend không hợp lệ: '{cfg.backend}'. "
        "Hỗ trợ: 'sherpa_onnx' hoặc 'faster_whisper'."
    )
