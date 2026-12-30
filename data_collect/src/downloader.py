"""YouTube audio + same-language Vietnamese subtitle downloader and VTT/SRT parser."""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .config import DownloadConfig
from .vi_text_norm import clean_subtitle_text

logger = logging.getLogger(__name__)


@dataclass
class SubtitleCue:
    start: float
    end: float
    raw_text: str
    clean_text: str


@dataclass
class DownloadedVideo:
    video_id: str
    title: str
    url: str
    speaker_id: str
    channel_name: str
    original_language: Optional[str]
    subtitle_type: str  # "manual" or "auto"
    subtitle_lang: str
    duration: float
    audio_path: str
    subtitle_path: str


def _lang_matches(lang_code: Optional[str], target: str) -> bool:
    """Check if a language code like 'vi', 'vi-VN', 'vi-orig' matches target 'vi'."""
    if not lang_code:
        return False
    lc = lang_code.lower().strip()
    t = target.lower().strip()
    return lc == t or lc.startswith(f"{t}-") or lc.startswith(f"{t}_")


def _is_translated_track(formats: list[dict[str, Any]]) -> bool:
    """Return True if all subtitle track URLs are auto-translated (contain tlang=)."""
    if not formats:
        return True
    for fmt in formats:
        url = str(fmt.get("url") or "")
        if url and "tlang=" not in url:
            return False
    return True


def _pick_matching_subtitle(
    info: dict[str, Any],
    cfg: DownloadConfig,
) -> Optional[tuple[str, str]]:
    """Select an original-language subtitle track: returns (subtitle_type, lang_key) or None.

    Enforces:
    1. Video original audio language matches cfg.language (if known, or required if strict).
    2. Prefer manual (human-written) subtitles matching cfg.language.
    3. Optionally allow non-translated automatic captions if cfg.allow_auto_captions is True.
    """
    orig_lang = info.get("language")
    if orig_lang and not _lang_matches(orig_lang, cfg.language):
        logger.info(
            "Bỏ qua video %s: ngôn ngữ gốc là '%s' (yêu cầu '%s').",
            info.get("id"),
            orig_lang,
            cfg.language,
        )
        return None

    if not orig_lang and cfg.strict_original_language:
        # Check if automatic_captions explicitly marks '<lang>-orig'
        auto_caps = info.get("automatic_captions") or {}
        has_orig_marker = any(
            k.lower() == f"{cfg.language.lower()}-orig" for k in auto_caps.keys()
        )
        if not has_orig_marker:
            logger.info(
                "Bỏ qua video %s: không xác định được ngôn ngữ gốc '%s' (strict_original_language=true).",
                info.get("id"),
                cfg.language,
            )
            return None

    # 1. Manual subtitles (preferred)
    subtitles = info.get("subtitles") or {}
    for lang_key, fmts in subtitles.items():
        if _lang_matches(lang_key, cfg.language) and not _is_translated_track(fmts):
            return ("manual", lang_key)

    # 2. Automatic captions (only if allowed and NOT auto-translated)
    if cfg.allow_auto_captions:
        auto_caps = info.get("automatic_captions") or {}
        # Prefer '<lang>-orig' if present
        orig_key = f"{cfg.language}-orig"
        if orig_key in auto_caps and not _is_translated_track(auto_caps[orig_key]):
            return ("auto", orig_key)
        for lang_key, fmts in auto_caps.items():
            if _lang_matches(lang_key, cfg.language) and not _is_translated_track(fmts):
                return ("auto", lang_key)

    logger.info(
        "Bỏ qua video %s: không có phụ đề gốc ngôn ngữ '%s' (allow_auto_captions=%s).",
        info.get("id"),
        cfg.language,
        cfg.allow_auto_captions,
    )
    return None


def _detect_js_runtimes() -> dict[str, dict[str, Any]]:
    """Detect installed JS runtimes (node, deno, bun) so yt-dlp can solve YouTube n-challenges."""
    runtimes: dict[str, dict[str, Any]] = {}
    for name in ("deno", "node", "bun"):
        exe = shutil.which(name)
        if exe:
            runtimes[name] = {"path": exe}
    return runtimes


def _base_ydl_opts(cfg: DownloadConfig) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "retries": cfg.max_retries,
        "ignoreerrors": True,
        "remote_components": ["ejs:github"],
    }
    js_runtimes = _detect_js_runtimes()
    if js_runtimes:
        opts["js_runtimes"] = js_runtimes
    if cfg.cookies_file:
        opts["cookiefile"] = cfg.cookies_file
    if cfg.cookies_from_browser:
        opts["cookiesfrombrowser"] = (cfg.cookies_from_browser,)
    return opts


def expand_urls(urls: list[str], cfg: DownloadConfig) -> list[str]:
    """Expand playlists/channels into individual video URLs using yt-dlp flat extraction."""
    import yt_dlp

    expanded: list[str] = []
    seen: set[str] = set()
    opts = _base_ydl_opts(cfg)
    opts["extract_flat"] = "in_playlist"

    with yt_dlp.YoutubeDL(opts) as ydl:
        for url in urls:
            url = url.strip()
            if not url or url.startswith("#"):
                continue
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as exc:
                logger.warning("Không thể đọc metadata URL %s: %s", url, exc)
                continue
            if not info:
                continue
            if "entries" in info and info["entries"]:
                for entry in info["entries"]:
                    if not entry:
                        continue
                    vid = entry.get("id")
                    vurl = entry.get("url") or (
                        f"https://www.youtube.com/watch?v={vid}" if vid else None
                    )
                    if vurl and not vurl.startswith("http"):
                        vurl = f"https://www.youtube.com/watch?v={vurl}"
                    if vurl and vurl not in seen:
                        seen.add(vurl)
                        expanded.append(vurl)
            else:
                vurl = info.get("webpage_url") or url
                if vurl not in seen:
                    seen.add(vurl)
                    expanded.append(vurl)

    return expanded


def download_video(
    url: str,
    raw_dir: Path,
    cfg: DownloadConfig,
    overwrite: bool = False,
) -> Optional[DownloadedVideo]:
    """Inspect and download a single YouTube video's audio + same-language Vietnamese subtitle."""
    import yt_dlp

    raw_dir.mkdir(parents=True, exist_ok=True)
    probe_opts = _base_ydl_opts(cfg)

    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as exc:
            logger.warning("Lỗi khi lấy thông tin %s: %s", url, exc)
            return None

    if not info or not info.get("id"):
        return None

    video_id = str(info["id"])
    video_dir = raw_dir / video_id
    meta_path = video_dir / "metadata.json"

    if meta_path.exists() and not overwrite:
        with open(meta_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        audio_ok = Path(cached["audio_path"]).exists()
        sub_ok = (cached.get("subtitle_type") == "none") or (
            bool(cached.get("subtitle_path")) and Path(cached["subtitle_path"]).exists()
        )
        if audio_ok and sub_ok:
            logger.info("Đã có dữ liệu tải sẵn cho %s, bỏ qua bước tải.", video_id)
            return DownloadedVideo(**cached)

    sub_choice = _pick_matching_subtitle(info, cfg)
    if sub_choice is None:
        orig_lang = info.get("language")
        if orig_lang and not _lang_matches(orig_lang, cfg.language):
            return None
        if not cfg.fallback_asr_if_no_sub:
            return None
        logger.info(
            "Video %s không có phụ đề phù hợp — tải audio và sẽ tự dùng model ASR tạo transcript.",
            video_id,
        )
        sub_type, sub_lang = ("none", cfg.language)
    else:
        sub_type, sub_lang = sub_choice

    video_dir.mkdir(parents=True, exist_ok=True)

    dl_opts = _base_ydl_opts(cfg)
    dl_opts.update(
        {
            "format": "bestaudio/best",
            "outtmpl": str(video_dir / "%(id)s.%(ext)s"),
            "writesubtitles": sub_type == "manual",
            "writeautomaticsub": sub_type == "auto",
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "0",
                }
            ],
        }
    )
    if sub_type in ("manual", "auto"):
        dl_opts["subtitleslangs"] = [sub_lang]
        dl_opts["subtitlesformat"] = "vtt/srt/best"

    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        try:
            ydl.download([url])
        except Exception as exc:
            logger.warning("Lỗi khi tải video %s: %s", video_id, exc)
            return None

    audio_path = video_dir / f"{video_id}.wav"
    if not audio_path.exists():
        logger.warning("Không tìm thấy file âm thanh sau khi tải: %s", audio_path)
        return None

    subtitle_path_str = ""
    if sub_type in ("manual", "auto"):
        sub_candidates = sorted(
            list(video_dir.glob(f"{video_id}*.vtt")) + list(video_dir.glob(f"{video_id}*.srt"))
        )
        if sub_candidates:
            subtitle_path_str = str(sub_candidates[0].resolve())
        elif cfg.fallback_asr_if_no_sub:
            logger.warning(
                "Không tải được file phụ đề cho %s — chuyển sang chế độ tự dùng model ASR tạo transcript.",
                video_id,
            )
            sub_type = "none"
        else:
            logger.warning("Không tìm thấy file phụ đề cho video %s.", video_id)
            return None

    speaker_id = str(
        info.get("channel_id")
        or info.get("uploader_id")
        or info.get("uploader")
        or f"unknown_{video_id}"
    )
    channel_name = str(info.get("channel") or info.get("uploader") or speaker_id)

    result = DownloadedVideo(
        video_id=video_id,
        title=str(info.get("title") or video_id),
        url=str(info.get("webpage_url") or url),
        speaker_id=speaker_id,
        channel_name=channel_name,
        original_language=info.get("language"),
        subtitle_type=sub_type,
        subtitle_lang=sub_lang,
        duration=float(info.get("duration") or 0.0),
        audio_path=str(audio_path.resolve()),
        subtitle_path=subtitle_path_str,
    )

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)

    logger.info(
        "Đã tải xong %s (%s, sub=%s:%s, speaker=%s)",
        video_id,
        result.title,
        sub_type,
        sub_lang,
        speaker_id,
    )
    return result


# ---------------------------------------------------------------------------
# VTT / SRT parser
# ---------------------------------------------------------------------------

_TIMESTAMP_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)


def _to_seconds(h: Optional[str], m: str, s: str, ms: str) -> float:
    hours = int(h) if h else 0
    return hours * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_subtitle_file(path: Path | str) -> list[SubtitleCue]:
    """Parse a .vtt or .srt file into cleaned SubtitleCues, deduplicating rolling captions."""
    content = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = content.splitlines()

    raw_cues: list[SubtitleCue] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        m = _TIMESTAMP_RE.search(line)
        if not m:
            i += 1
            continue

        start = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1

        text_lines: list[str] = []
        while i < n and lines[i].strip() != "":
            # Stop if the next line unexpectedly starts a new cue timestamp
            if _TIMESTAMP_RE.search(lines[i]):
                break
            text_lines.append(lines[i].strip())
            i += 1

        raw_text = "\n".join(text_lines).strip()
        clean = clean_subtitle_text(raw_text)
        if clean and end > start:
            raw_cues.append(
                SubtitleCue(start=start, end=end, raw_text=raw_text, clean_text=clean)
            )

    # Deduplicate rolling YouTube auto-captions where consecutive cues repeat identical text
    # or where the start of cue N duplicates the end of cue N-1.
    deduped: list[SubtitleCue] = []
    for cue in raw_cues:
        if not deduped:
            deduped.append(cue)
            continue

        prev = deduped[-1]
        if cue.clean_text == prev.clean_text and cue.start <= prev.end + 0.2:
            prev.end = max(prev.end, cue.end)
            continue

        # Strip duplicated prefix from rolling 2-line VTT captions
        if cue.clean_text.startswith(prev.clean_text) and len(cue.clean_text) > len(prev.clean_text):
            remainder = cue.clean_text[len(prev.clean_text) :].strip()
            if remainder:
                deduped.append(
                    SubtitleCue(
                        start=max(cue.start, prev.end),
                        end=max(cue.end, max(cue.start, prev.end) + 0.05),
                        raw_text=cue.raw_text,
                        clean_text=remainder,
                    )
                )
            continue

        deduped.append(cue)

    return deduped
