"""Unit tests for core pure-Python components of the YouTube Vietnamese ASR pipeline."""

from __future__ import annotations

from dataclasses import asdict
import json
import tempfile
import unittest
import wave
from pathlib import Path

from pipeline import load_all_cached_verified

from src.config import AudioConfig, SplitConfig, VadSplitConfig, VerifierConfig
from src.dataset_builder import split_clips
from src.downloader import SubtitleCue, parse_subtitle_file
from src.vad_splitter import SpeechInterval, align_and_split_cues, export_clips_wav, segment_by_vad_only
from src.vi_text_norm import clean_subtitle_text, int_to_vi_words, normalize_vi_text
from src.whisper_verifier import (
    SherpaOnnxVerifier,
    VerifiedClip,
    WhisperVerifier,
    compute_cer,
    compute_wer,
    create_verifier,
    resolve_sherpa_model_files,
)


class TestViTextNorm(unittest.TestCase):
    def test_year_2026(self) -> None:
        self.assertEqual(int_to_vi_words(2026), "hai nghìn không trăm hai mươi sáu")
        self.assertEqual(
            normalize_vi_text("Năm 2026!"),
            "năm hai nghìn không trăm hai mươi sáu",
        )

    def test_subtitle_cleaning(self) -> None:
        raw = "[âm nhạc]\n- Xin chào (cười) mọi người ♪\nMC: Hôm nay thế nào?"
        cleaned = clean_subtitle_text(raw)
        self.assertNotIn("âm nhạc", cleaned)
        self.assertNotIn("cười", cleaned)
        self.assertNotIn("♪", cleaned)
        self.assertEqual(
            normalize_vi_text(raw),
            "xin chào mọi người hôm nay thế nào",
        )

    def test_dates_times_units_currency(self) -> None:
        self.assertEqual(
            normalize_vi_text("Ngày 30/12/2026 lúc 14:30."),
            "ngày ba mươi tháng mười hai năm hai nghìn không trăm hai mươi sáu lúc mười bốn giờ ba mươi phút",
        )
        self.assertEqual(
            normalize_vi_text("Tăng 15% đạt 100km/h và giá 500k."),
            "tăng mười lăm phần trăm đạt một trăm ki lô mét trên giờ và giá năm trăm nghìn",
        )
        self.assertEqual(
            normalize_vi_text("Nặng 2,5kg, giá 100.000đ!"),
            "nặng hai phẩy năm ki lô gam giá một trăm nghìn đồng",
        )

    def test_punctuation_and_diacritics(self) -> None:
        text = 'Xin chào, "Thế giới" (Việt Nam)! Bạn khỏe không?;:[]{}'
        self.assertEqual(
            normalize_vi_text(text),
            "xin chào thế giới việt nam bạn khỏe không",
        )


class TestSubtitleParser(unittest.TestCase):
    def test_parse_vtt_and_dedup_rolling(self) -> None:
        vtt = (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.000\n"
            "[âm nhạc]\n"
            "- Xin chào các bạn\n\n"
            "00:00:03.000 --> 00:00:05.000\n"
            "Xin chào các bạn hôm nay trời đẹp\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.vtt"
            p.write_text(vtt, encoding="utf-8")
            cues = parse_subtitle_file(p)

        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].clean_text, "Xin chào các bạn")
        self.assertEqual(cues[1].clean_text, "hôm nay trời đẹp")


class TestVadAlignmentAndSplitting(unittest.TestCase):
    def test_trim_silence_and_split_over_20s(self) -> None:
        cfg = VadSplitConfig(
            speech_pad_sec=0.1,
            min_clip_duration=1.0,
            soft_max_clip_duration=18.0,
            hard_max_clip_duration=19.9,
            max_alignment_shift_sec=1.5,
        )
        # Cue 1 has 1.5s leading silence; Cue 2 spans 26s with an internal VAD pause at 13s-14s
        cues = [
            SubtitleCue(0.0, 5.0, "Câu một rất ngắn", "Câu một rất ngắn"),
            SubtitleCue(
                10.0,
                36.0,
                "Đây là một đoạn nói rất dài vượt quá hai mươi giây cần được tách đôi",
                "Đây là một đoạn nói rất dài vượt quá hai mươi giây cần được tách đôi",
            ),
        ]
        vads = [
            SpeechInterval(1.5, 4.0),
            SpeechInterval(10.2, 22.0),
            SpeechInterval(23.2, 35.5),
        ]
        aligned = align_and_split_cues(
            cues=cues,
            speech_intervals=vads,
            total_duration=40.0,
            video_id="vid1",
            speaker_id="spk1",
            cfg=cfg,
        )
        self.assertEqual(len(aligned), 3)
        # Cue 1 trimmed close to [1.4, 4.1]
        self.assertAlmostEqual(aligned[0].start, 1.4, places=1)
        self.assertAlmostEqual(aligned[0].end, 4.1, places=1)
        # All clips strictly < 20s
        for seg in aligned:
            self.assertLess(seg.duration, 20.0)
            self.assertGreaterEqual(seg.duration, 1.0)

    def test_export_clips_pcm16_16k_mono(self) -> None:
        audio_cfg = AudioConfig(sample_rate=16000, channels=1, subtype="PCM_16")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_wav = tmp_path / "vocals_16k_mono.wav"
            with wave.open(str(src_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 5))  # 5 seconds silence

            cues = [SubtitleCue(1.0, 3.0, "xin chào", "xin chào")]
            vads = [SpeechInterval(1.0, 3.0)]
            segs = align_and_split_cues(cues, vads, 5.0, "v1", "s1", VadSplitConfig())
            exported = export_clips_wav(src_wav, segs, tmp_path / "clips", audio_cfg)
            self.assertEqual(len(exported), 1)
            with wave.open(exported[0].audio_path, "rb") as out_wf:
                self.assertEqual(out_wf.getframerate(), 16000)
                self.assertEqual(out_wf.getnchannels(), 1)
                self.assertEqual(out_wf.getsampwidth(), 2)

    def test_segment_by_vad_only_no_sub(self) -> None:
        cfg = VadSplitConfig(
            speech_pad_sec=0.1,
            min_clip_duration=1.0,
            soft_max_clip_duration=18.0,
            hard_max_clip_duration=19.9,
            merge_gap_sec=0.4,
        )
        vads = [
            SpeechInterval(1.0, 4.0),
            SpeechInterval(4.3, 8.0),   # merges with previous (gap=0.3 <= 0.6)
            SpeechInterval(12.0, 17.0), # separate clip
            SpeechInterval(20.0, 45.0), # > 19.9s continuous -> skipped
        ]
        segs = segment_by_vad_only(vads, 50.0, "vid_nosub", "spk1", cfg)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start, 0.9, places=1)
        self.assertAlmostEqual(segs[0].end, 8.1, places=1)
        for seg in segs:
            self.assertLess(seg.duration, 20.0)
            self.assertEqual(seg.subtitle_text, "")


class TestCerAndSpeakerDisjointSplit(unittest.TestCase):
    def test_cer_wer(self) -> None:
        self.assertEqual(compute_cer("xin chào việt nam", "xin chào việt nam"), 0.0)
        self.assertLess(compute_cer("xin chào việt nam", "xin chào viêt nam"), 0.1)
        self.assertGreater(compute_wer("xin chào", "tạm biệt"), 0.5)

    def test_speaker_disjoint(self) -> None:
        clips = []
        for spk_i in range(6):
            for c_i in range(5):
                clips.append(
                    VerifiedClip(
                        clip_id=f"s{spk_i}_{c_i}",
                        video_id=f"v{spk_i}",
                        speaker_id=f"spk_{spk_i}",
                        audio_path=f"/tmp/s{spk_i}_{c_i}.wav",
                        start=0.0,
                        end=5.0,
                        duration=5.0,
                        text="xin chào",
                        subtitle_norm="xin chào",
                        asr_norm="xin chào",
                        cer=0.0,
                        wer=0.0,
                    )
                )
        splits, mode = split_clips(clips, SplitConfig(train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15))
        self.assertEqual(mode, "speaker_disjoint")
        spk_train = {c.speaker_id for c in splits["train"]}
        spk_dev = {c.speaker_id for c in splits["dev"]}
        spk_test = {c.speaker_id for c in splits["test"]}
        self.assertTrue(spk_train and spk_dev and spk_test)
        self.assertEqual(spk_train & spk_dev, set())
        self.assertEqual(spk_train & spk_test, set())
        self.assertEqual(spk_dev & spk_test, set())


class TestSherpaOnnxVerifier(unittest.TestCase):
    def test_resolve_sherpa_files_prefers_int8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for fname in [
                "encoder-epoch-20-avg-10.onnx",
                "encoder-epoch-20-avg-10.int8.onnx",
                "decoder-epoch-20-avg-10.onnx",
                "joiner-epoch-20-avg-10.onnx",
                "joiner-epoch-20-avg-10.int8.onnx",
                "tokens.txt",
            ]:
                (p / fname).write_bytes(b"")

            files_int8 = resolve_sherpa_model_files(p, prefer_int8=True)
            self.assertEqual(files_int8["encoder"].name, "encoder-epoch-20-avg-10.int8.onnx")
            self.assertEqual(files_int8["decoder"].name, "decoder-epoch-20-avg-10.onnx")
            self.assertEqual(files_int8["joiner"].name, "joiner-epoch-20-avg-10.int8.onnx")
            self.assertEqual(files_int8["tokens"].name, "tokens.txt")

            files_fp32 = resolve_sherpa_model_files(p, prefer_int8=False)
            self.assertEqual(files_fp32["encoder"].name, "encoder-epoch-20-avg-10.onnx")

    def test_factory_backends(self) -> None:
        self.assertIsInstance(create_verifier(VerifierConfig(backend="sherpa_onnx")), SherpaOnnxVerifier)
        self.assertIsInstance(create_verifier(VerifierConfig(backend="faster_whisper")), WhisperVerifier)

    def test_load_all_cached_verified_merges_multiple_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav1 = tmp_path / "v1_00001.wav"
            wav2 = tmp_path / "v2_00001.wav"
            wav1.write_bytes(b"RIFF")
            wav2.write_bytes(b"RIFF")

            c1 = VerifiedClip(
                clip_id="v1_00001", video_id="v1", speaker_id="s1", audio_path=str(wav1),
                start=0.0, end=2.0, duration=2.0, text="một", subtitle_norm="một",
                asr_norm="một", cer=0.0, wer=0.0,
            )
            c2 = VerifiedClip(
                clip_id="v2_00001", video_id="v2", speaker_id="s2", audio_path=str(wav2),
                start=0.0, end=3.0, duration=3.0, text="hai", subtitle_norm="hai",
                asr_norm="hai", cer=0.0, wer=0.0,
            )
            (tmp_path / "v1_verified.json").write_text(json.dumps([asdict(c1)]), encoding="utf-8")
            (tmp_path / "v2_verified.json").write_text(json.dumps([asdict(c2)]), encoding="utf-8")
            (tmp_path / "v1_rejected.json").write_text(json.dumps([{"clip_id": "x"}]), encoding="utf-8")

            merged, rej_count = load_all_cached_verified(tmp_path)
            self.assertEqual({c.clip_id for c in merged}, {"v1_00001", "v2_00001"})
            self.assertEqual(rej_count, 1)


if __name__ == "__main__":
    unittest.main()
