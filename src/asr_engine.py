"""
asr_engine.py — 阶段1：WhisperX 语音识别模块
输出带词级时间戳的 SRT 和 JSON 格式字幕
"""

import json
import os
import whisperx
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class SubtitleSegment:
    start: float       # 起始时间（秒）
    end: float         # 结束时间（秒）
    text: str          # 识别文本
    char_count: int    # 汉字数量
    duration: float    # 时间窗口长度

    def to_dict(self) -> dict:
        return asdict(self)


def _count_chinese_chars(text: str) -> int:
    """仅统计中文字符数量"""
    return sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf')


class ASREngine:
    """WhisperX 语音识别引擎"""

    def __init__(self, cfg):
        self.cfg = cfg
        self._model = None
        self._align_model = None
        self._metadata = None

    def _load_models(self):
        if self._model is None:
            print(f"  加载 Whisper 模型: {self.cfg.model} ({self.cfg.device}/{self.cfg.compute_type})")
            self._model = whisperx.load_model(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type
            )
        if self._align_model is None:
            print(f"  加载对齐模型: {self.cfg.language}")
            self._align_model, self._metadata = whisperx.load_align_model(
                language_code=self.cfg.language,
                device=self.cfg.device
            )

    def transcribe(self, video_path: str) -> list[SubtitleSegment]:
        self._load_models()

        audio_path = video_path
        if video_path.lower().endswith(('.mp4', '.mkv', '.avi', '.mov', '.webm')):
            audio_path = self._extract_audio(video_path)

        print(f"  加载音频: {audio_path}")
        audio = whisperx.load_audio(audio_path)

        print("  执行语音识别...")
        result = self._model.transcribe(
            audio,
            language=self.cfg.language,
            batch_size=self.cfg.batch_size,
            vad_filter=self.cfg.vad_filter
        )

        print("  词级时间戳对齐...")
        aligned = whisperx.align(
            result["segments"],
            self._align_model,
            self._metadata,
            audio,
            self.cfg.device
        )

        segments = []
        for seg in aligned["segments"]:
            text = seg["text"].strip()
            if not text:
                continue
            char_count = _count_chinese_chars(text)
            duration = round(seg["end"] - seg["start"], 3)
            segments.append(SubtitleSegment(
                start=round(seg["start"], 3),
                end=round(seg["end"], 3),
                text=text,
                char_count=char_count,
                duration=duration
            ))

        print(f"  识别完成: {len(segments)} 个片段")
        return segments

    def _extract_audio(self, video_path: str) -> str:
        """从视频提取音轨为 wav"""
        wav_path = video_path.rsplit(".", 1)[0] + "_temp.wav"
        print(f"  提取音轨: {wav_path}")
        os.system(
            f'ffmpeg -y -i "{video_path}" '
            f'-ac 1 -ar 16000 -sample_fmt s16 '
            f'"{wav_path}" 2>/dev/null'
        )
        return wav_path

    def export(self, segments: list[SubtitleSegment], output_dir: Path):
        """导出 SRT 和 JSON 格式"""
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON
        json_path = output_dir / "subtitles_raw.json"
        data = [s.to_dict() for s in segments]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # SRT
        srt_path = output_dir / "subtitles_raw.srt"
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                f.write(f"{i}\n")
                f.write(f"{_fmt_time(seg.start)} --> {_fmt_time(seg.end)}\n")
                f.write(f"{seg.text}\n\n")

        print(f"  字幕已导出: {json_path}, {srt_path}")


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
