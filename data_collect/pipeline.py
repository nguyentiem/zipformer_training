#!/usr/bin/env python3
"""End-to-end Vietnamese ASR dataset collection pipeline from YouTube -> Lhotse CutSet.

Pipeline stages:
1. Download audio + same-language Vietnamese subtitles via yt-dlp.
2. Separate vocals from BGM/SFX via Demucs (htdemucs, --two-stems=vocals)
   and standardize audio to 16kHz, Mono, 16-bit PCM WAV.
3. Detect speech boundaries with Silero VAD, align & trim subtitle timestamps,
   and split clips so every clip is < 20s (target <= 18s).
4. Normalize Vietnamese text (lowercase, verbalize numbers/dates/units, strip punctuation)
   and cross-check every clip with faster-whisper (large-v3-turbo), keeping low-CER clips.
5. Split dataset into speaker-disjoint train / dev / test sets.
6. Export Lhotse CutSets: cuts_train.jsonl.gz, cuts_dev.jsonl.gz, cuts_test.jsonl.gz.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from src.config import PipelineConfig
from src.dataset_builder import export_lhotse_cutsets, save_dataset_summary, split_clips
from src.downloader import download_video, expand_urls, parse_subtitle_file
from src.vad_splitter import (
    SileroVadDetector,
    align_and_split_cues,
    export_clips_wav,
    get_wav_duration,
    segment_by_vad_only,
)
from src.vocal_separator import separate_vocals
from src.whisper_verifier import RejectedClip, VerifiedClip, create_verifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tải và tiền xử lý dữ liệu ASR tiếng Việt từ YouTube -> Lhotse CutSet (<20s)."
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        default=[],
        help="Danh sách URL YouTube (video, playlist hoặc channel).",
    )
    parser.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="File .txt chứa danh sách URL YouTube (mỗi dòng 1 link).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Đường dẫn file cấu hình YAML (mặc định: config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset_out"),
        help="Thư mục lưu dữ liệu trung gian và đầu ra Lhotse CutSet.",
    )
    parser.add_argument(
        "--allow-auto-captions",
        action="store_true",
        help="Cho phép lấy phụ đề tự động gốc tiếng Việt nếu video không có phụ đề thủ công.",
    )
    parser.add_argument(
        "--no-asr-fallback",
        action="store_true",
        help="Không tự dùng model ASR tạo transcript khi video không có phụ đề (bỏ qua video không có sub).",
    )
    parser.add_argument(
        "--no-demucs",
        action="store_true",
        help="Bỏ qua bước tách vocals bằng Demucs (chỉ dùng nếu audio đã sạch không có BGM).",
    )
    parser.add_argument(
        "--no-verify",
        "--no-whisper",
        dest="no_verify",
        action="store_true",
        help="Bỏ qua bước đối chiếu chéo ASR (không khuyến khích cho train).",
    )
    parser.add_argument(
        "--verifier-backend",
        type=str,
        default=None,
        choices=["sherpa_onnx", "faster_whisper"],
        help="Backend verify: sherpa_onnx (Zipformer-30M-RNNT, mặc định) hoặc faster_whisper.",
    )
    parser.add_argument(
        "--sherpa-model-dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục model sherpa-onnx Zipformer (chứa encoder/decoder/joiner .onnx và tokens.txt).",
    )
    parser.add_argument(
        "--sherpa-threads",
        type=int,
        default=None,
        help="Số luồng CPU cho sherpa-onnx (mặc định: 4).",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Model faster-whisper để verify (vd: tiny, base, small, medium, large-v3-turbo).",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default=None,
        help="Kiểu tính toán faster-whisper (auto, int8, int8_float16, float16, float32).",
    )
    parser.add_argument(
        "--max-cer",
        type=float,
        default=None,
        help="Ghi đè ngưỡng CER tối đa để giữ lại clip (ví dụ: 0.15).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Thiết bị chạy Demucs & faster-whisper (auto / cuda / cpu).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Chạy lại và ghi đè cache của các bước đã hoàn thành trước đó.",
    )
    parser.add_argument(
        "--no-merge-existing",
        action="store_true",
        help="Chỉ xuất dữ liệu của các URL trong lần chạy hiện tại, không gộp các video đã xử lý trước đó trong thư mục đầu ra.",
    )
    return parser.parse_args()


def load_all_cached_verified(verified_dir: Path) -> tuple[list[VerifiedClip], int]:
    """Load and deduplicate all previously verified clips from 04_verified/*_verified.json."""
    by_clip_id: dict[str, VerifiedClip] = {}
    for p in sorted(verified_dir.glob("*_verified.json")):
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Không thể đọc file cache %s: %s", p.name, exc)
            continue
        for item in items:
            clip = VerifiedClip(**item)
            if Path(clip.audio_path).exists():
                by_clip_id[clip.clip_id] = clip

    total_rejected = 0
    for p in sorted(verified_dir.glob("*_rejected.json")):
        try:
            total_rejected += len(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass

    return list(by_clip_id.values()), total_rejected


def collect_input_urls(args: argparse.Namespace) -> list[str]:
    urls: list[str] = list(args.urls)
    if args.urls_file is not None:
        if not args.urls_file.exists():
            raise FileNotFoundError(f"Không tìm thấy file URL: {args.urls_file}")
        for line in args.urls_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig.from_yaml(args.config) if args.config.exists() else PipelineConfig()

    # Apply CLI overrides
    if args.allow_auto_captions:
        cfg.download.allow_auto_captions = True
    if args.no_asr_fallback:
        cfg.download.fallback_asr_if_no_sub = False
    if args.no_demucs:
        cfg.demucs.enabled = False
    if args.no_verify:
        cfg.verifier.enabled = False
    if args.verifier_backend is not None:
        cfg.verifier.backend = args.verifier_backend
    if args.sherpa_model_dir is not None:
        cfg.verifier.sherpa_model_dir = args.sherpa_model_dir
    if args.sherpa_threads is not None:
        cfg.verifier.sherpa_num_threads = args.sherpa_threads
    if args.whisper_model is not None:
        cfg.verifier.model_size = args.whisper_model
    if args.compute_type is not None:
        cfg.verifier.compute_type = args.compute_type
    if args.max_cer is not None:
        cfg.verifier.max_cer = args.max_cer
    if args.device is not None:
        cfg.demucs.device = args.device
        cfg.verifier.device = args.device

    raw_urls = collect_input_urls(args)
    if not raw_urls:
        logger.error("Vui lòng cung cấp ít nhất 1 URL qua --urls hoặc --urls-file.")
        return 1

    out_root = args.output_dir.resolve()
    raw_dir = out_root / "01_raw"
    vocals_dir = out_root / "02_vocals"
    clips_root = out_root / "03_clips"
    verified_dir = out_root / "04_verified"
    lhotse_dir = out_root / "05_lhotse"
    verified_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Mở rộng danh sách %d URL đầu vào...", len(raw_urls))
    video_urls = expand_urls(raw_urls, cfg.download)
    logger.info("Tìm thấy %d video để xử lý.", len(video_urls))
    if not video_urls:
        logger.error("Không tìm thấy video hợp lệ nào.")
        return 1

    vad_detector = SileroVadDetector(cfg.vad_split)
    asr_verifier = create_verifier(cfg.verifier)

    all_verified: list[VerifiedClip] = []
    all_rejected: list[RejectedClip] = []

    for idx, url in enumerate(video_urls, start=1):
        logger.info("=== [%d/%d] Xử lý: %s ===", idx, len(video_urls), url)
        dl = download_video(url, raw_dir, cfg.download, overwrite=args.overwrite)
        if dl is None:
            continue

        video_verified_cache = verified_dir / f"{dl.video_id}_verified.json"
        video_rejected_cache = verified_dir / f"{dl.video_id}_rejected.json"

        if video_verified_cache.exists() and not args.overwrite:
            logger.info("Đọc kết quả đã verify sẵn cho video %s.", dl.video_id)
            cached_v = json.loads(video_verified_cache.read_text(encoding="utf-8"))
            all_verified.extend(VerifiedClip(**item) for item in cached_v)
            if video_rejected_cache.exists():
                cached_r = json.loads(video_rejected_cache.read_text(encoding="utf-8"))
                all_rejected.extend(RejectedClip(**item) for item in cached_r)
            continue

        # Step 2: Demucs vocal separation + 16kHz Mono 16-bit PCM standardization
        vocals_wav = separate_vocals(
            audio_path=dl.audio_path,
            video_id=dl.video_id,
            work_dir=vocals_dir,
            demucs_cfg=cfg.demucs,
            audio_cfg=cfg.audio,
            overwrite=args.overwrite,
        )

        # Step 3: Run Silero VAD and split (< 20s) — with subtitles or VAD-only fallback
        total_dur = get_wav_duration(vocals_wav)
        speech_intervals = vad_detector.detect_speech(vocals_wav, sample_rate=cfg.audio.sample_rate)

        has_subtitle = dl.subtitle_type != "none" and bool(dl.subtitle_path)
        if has_subtitle:
            cues = parse_subtitle_file(dl.subtitle_path)
            if not cues and cfg.download.fallback_asr_if_no_sub:
                logger.warning(
                    "Phụ đề video %s rỗng sau khi làm sạch — chuyển sang tự tạo transcript bằng ASR.",
                    dl.video_id,
                )
                has_subtitle = False
            elif not cues:
                logger.warning("Phụ đề video %s rỗng sau khi làm sạch.", dl.video_id)
                continue

        if has_subtitle:
            aligned_segments = align_and_split_cues(
                cues=cues,
                speech_intervals=speech_intervals,
                total_duration=total_dur,
                video_id=dl.video_id,
                speaker_id=dl.speaker_id,
                cfg=cfg.vad_split,
            )
            logger.info(
                "Video %s: %d cues -> %d clips sau khi căn chỉnh Silero VAD (< %.1fs).",
                dl.video_id,
                len(cues),
                len(aligned_segments),
                cfg.vad_split.hard_max_clip_duration,
            )
        else:
            aligned_segments = segment_by_vad_only(
                speech_intervals=speech_intervals,
                total_duration=total_dur,
                video_id=dl.video_id,
                speaker_id=dl.speaker_id,
                cfg=cfg.vad_split,
            )
            logger.info(
                "Video %s (không có phụ đề): cắt được %d clips bằng Silero VAD (< %.1fs).",
                dl.video_id,
                len(aligned_segments),
                cfg.vad_split.hard_max_clip_duration,
            )

        video_clips_dir = clips_root / dl.video_id
        exported_segments = export_clips_wav(
            vocals_wav=vocals_wav,
            segments=aligned_segments,
            clips_dir=video_clips_dir,
            audio_cfg=cfg.audio,
        )

        # Step 4: Cross-check with ASR (if subtitle exists) OR generate transcript directly via ASR
        if has_subtitle:
            verified, rejected = asr_verifier.verify_segments(
                segments=exported_segments,
                source_url=dl.url,
                channel_name=dl.channel_name,
            )
            logger.info(
                "Video %s: giữ lại %d clip (CER <= %.2f), loại bỏ %d clip.",
                dl.video_id,
                len(verified),
                cfg.verifier.max_cer,
                len(rejected),
            )
        else:
            verified, rejected = asr_verifier.transcribe_segments_as_pseudo_labels(
                segments=exported_segments,
                source_url=dl.url,
                channel_name=dl.channel_name,
            )
            logger.info(
                "Video %s (ASR tự tạo script): giữ lại %d clip, loại bỏ %d clip.",
                dl.video_id,
                len(verified),
                len(rejected),
            )

        video_verified_cache.write_text(
            json.dumps([asdict(v) for v in verified], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        video_rejected_cache.write_text(
            json.dumps([asdict(r) for r in rejected], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        all_verified.extend(verified)
        all_rejected.extend(rejected)

    if not args.no_merge_existing:
        merged_verified, merged_rejected_count = load_all_cached_verified(verified_dir)
        logger.info(
            "Tổng hợp toàn bộ dữ liệu trong %s: %d clip từ tất cả các video đã xử lý.",
            verified_dir,
            len(merged_verified),
        )
        final_verified = merged_verified
        final_rejected_count = merged_rejected_count
    else:
        final_verified = all_verified
        final_rejected_count = len(all_rejected)

    if not final_verified:
        logger.warning("Không có clip hợp lệ nào sau khi lọc. Kết thúc pipeline.")
        return 1

    # Step 5: Speaker-disjoint train / dev / test split
    splits, split_mode = split_clips(final_verified, cfg.split)
    summary = save_dataset_summary(
        splits=splits,
        split_mode=split_mode,
        total_rejected=final_rejected_count,
        output_dir=lhotse_dir,
    )

    # Step 6: Export Lhotse CutSets
    export_lhotse_cutsets(splits=splits, output_dir=lhotse_dir)

    logger.info("=== HOÀN TẤT PIPELINE ===")
    logger.info(
        "Tổng clip giữ lại: %d (%.2f giờ) | Bị loại: %d | Chế độ chia tập: %s (speaker-disjoint=%s)",
        summary["total_verified_clips"],
        summary["total_hours"],
        summary["total_rejected_clips"],
        summary["split_mode"],
        summary["speaker_disjoint_verified"],
    )
    logger.info("CutSets đầu ra nằm tại: %s", lhotse_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
