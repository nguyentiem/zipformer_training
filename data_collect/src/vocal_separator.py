"""Vocal separation with Demucs (htdemucs, --two-stems=vocals) and WAV standardization."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from .config import AudioConfig, DemucsConfig, resolve_device

logger = logging.getLogger(__name__)


def standardize_audio_ffmpeg(
    input_wav: Path,
    output_wav: Path,
    audio_cfg: AudioConfig,
) -> Path:
    """Convert any audio file to standard .wav: 16kHz, Mono (1ch), 16-bit PCM."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_wav),
        "-ac",
        str(audio_cfg.channels),
        "-ar",
        str(audio_cfg.sample_rate),
        "-acodec",
        "pcm_s16le",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True)
    return output_wav


def separate_vocals(
    audio_path: Path | str,
    video_id: str,
    work_dir: Path,
    demucs_cfg: DemucsConfig,
    audio_cfg: AudioConfig,
    overwrite: bool = False,
) -> Path:
    """Run Demucs (htdemucs, --two-stems=vocals) to remove BGM/SFX, then export 16kHz Mono 16-bit WAV.

    If demucs_cfg.enabled is False, directly standardizes the original audio to 16kHz Mono 16-bit WAV.
    """
    audio_path = Path(audio_path)
    out_dir = work_dir / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    final_vocals_wav = out_dir / "vocals_16k_mono.wav"

    if final_vocals_wav.exists() and not overwrite:
        logger.info("Đã có file vocals chuẩn hóa cho %s, bỏ qua Demucs.", video_id)
        return final_vocals_wav

    if not demucs_cfg.enabled:
        logger.info("Demucs đang tắt — chuẩn hóa trực tiếp audio gốc cho %s.", video_id)
        return standardize_audio_ffmpeg(audio_path, final_vocals_wav, audio_cfg)

    device = resolve_device(demucs_cfg.device)
    demucs_out = out_dir / "demucs_raw"
    demucs_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        demucs_cfg.model,
        f"--two-stems={demucs_cfg.two_stems}",
        "-d",
        device,
        "-j",
        str(demucs_cfg.jobs),
        "-o",
        str(demucs_out),
    ]
    if demucs_cfg.segment is not None:
        cmd.extend(["--segment", str(demucs_cfg.segment)])
    cmd.append(str(audio_path))

    logger.info(
        "Chạy Demucs (%s, --two-stems=%s, device=%s) cho %s...",
        demucs_cfg.model,
        demucs_cfg.two_stems,
        device,
        video_id,
    )
    subprocess.run(cmd, check=True)

    # Demucs writes to: <demucs_out>/<model>/<audio_stem>/vocals.wav
    expected_vocals = demucs_out / demucs_cfg.model / audio_path.stem / "vocals.wav"
    if not expected_vocals.exists():
        # Fallback search in case stem naming differs
        matches = list(demucs_out.rglob("vocals.wav"))
        if not matches:
            raise FileNotFoundError(
                f"Không tìm thấy vocals.wav sau khi chạy Demucs trong {demucs_out}"
            )
        expected_vocals = matches[0]

    standardize_audio_ffmpeg(expected_vocals, final_vocals_wav, audio_cfg)
    logger.info("Đã tách vocals & chuẩn hóa 16kHz Mono PCM_16: %s", final_vocals_wav)
    return final_vocals_wav
