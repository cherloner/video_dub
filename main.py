#!/usr/bin/env python3
"""
main.py — 视频转录优化流水线入口

完整流程：
  阶段1: ASR识别  →  WhisperX 语音识别 + 词级时间戳
  阶段2: 文案优化 →  LLM 逐段优化（字数预算约束）
  阶段3: TTS合成  →  ChatTTS 固定种子均匀语速合成
  阶段4: 视频合并 →  FFmpeg 音频拼接 + 替换原音轨

使用方式:
  python main.py input.mp4                  # 使用默认配置
  python main.py input.mp4 -o output.mp4    # 指定输出路径
  python main.py input.mp4 -c custom.yaml   # 使用自定义配置
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, PipelineConfig
from src.asr_engine import ASREngine
from src.llm_optimizer import LLMOptimizer
from src.tts_engine import ChatTTSEngine
from src.video_merger import build_full_audio, merge_video_audio


def ensure_dirs(cfg: PipelineConfig):
    """确保所有输出目录存在"""
    cfg.paths.output_path.mkdir(parents=True, exist_ok=True)
    cfg.paths.workspace_path.mkdir(parents=True, exist_ok=True)


def run_pipeline(video_path: str, output_path: str = None, config_path: str = None):
    """执行完整流水线"""
    cfg = load_config(config_path)

    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在 — {video_path}")
        sys.exit(1)

    if output_path is None:
        stem = Path(video_path).stem
        output_path = str(cfg.paths.output_path / f"{stem}_dubbed.mp4")

    ensure_dirs(cfg)

    print("=" * 60)
    print("视频转录优化流水线")
    print("=" * 60)
    print(f"输入: {video_path}")
    print(f"输出: {output_path}")
    print(f"语速基准: {cfg.tts.chars_per_second} 字/秒")
    print()

    # ============================================================
    # 阶段 1: ASR 语音识别
    # ============================================================
    print("━" * 40)
    print("阶段 1/4: ASR 语音识别")
    print("━" * 40)

    asr = ASREngine(cfg.asr)
    segments = asr.transcribe(video_path)
    asr.export(segments, cfg.paths.workspace_path)

    total_duration = segments[-1].end + 1.0
    total_raw_chars = sum(s.char_count for s in segments)
    print(f"  总计: {len(segments)} 段, {total_raw_chars} 字, {total_duration:.1f}s\n")

    # ============================================================
    # 阶段 2: LLM 文案优化
    # ============================================================
    print("━" * 40)
    print("阶段 2/4: LLM 文案优化")
    print("━" * 40)

    llm = LLMOptimizer(cfg.llm)
    optimized = llm.optimize_all(
        segments,
        chars_per_second=cfg.tts.chars_per_second,
        tolerance_pct=cfg.text_budget.tolerance_pct
    )

    total_opt_chars = sum(s["char_count_optimized"] for s in optimized)
    print(f"  优化完成: {total_raw_chars}字 → {total_opt_chars}字\n")

    # ============================================================
    # 阶段 3: TTS 语音合成
    # ============================================================
    print("━" * 40)
    print("阶段 3/4: ChatTTS 语音合成")
    print("━" * 40)

    tts = ChatTTSEngine(cfg.tts)
    segments_wav_dir = cfg.paths.workspace_path / "tts_segments"
    audio_files = tts.synthesize_all(
        optimized,
        str(segments_wav_dir),
        max_overrun=cfg.duration_check.max_overrun_seconds
    )
    print()

    # ============================================================
    # 阶段 4: 音频拼合 + 视频合并
    # ============================================================
    print("━" * 40)
    print("阶段 4/4: 音频拼合 + 视频合并")
    print("━" * 40)

    full_audio_path = str(cfg.paths.workspace_path / "full_audio.wav")
    build_full_audio(
        optimized,
        audio_files,
        total_duration,
        full_audio_path,
        sr=cfg.tts.sr
    )

    merge_video_audio(
        video_path,
        full_audio_path,
        output_path,
        audio_codec=cfg.merger.audio_codec,
        audio_bitrate=cfg.merger.audio_bitrate
    )

    print()
    print("=" * 60)
    print(f"✅ 全部完成！输出文件: {output_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="视频转录优化流水线 — ASR → LLM优化 → TTS合成 → 视频合并"
    )
    parser.add_argument("video", help="输入视频文件路径")
    parser.add_argument("-o", "--output", help="输出视频文件路径", default=None)
    parser.add_argument("-c", "--config", help="配置文件路径 (默认: config.yaml)", default=None)
    
    args = parser.parse_args()
    run_pipeline(args.video, args.output, args.config)


if __name__ == "__main__":
    main()
