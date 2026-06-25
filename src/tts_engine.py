"""
tts_engine.py — 阶段3：ChatTTS 语音合成模块
固定随机种子，均匀语速，逐段合成 + 时长校验
"""

import os
import numpy as np
import soundfile as sf
from pathlib import Path


def _count_chinese_chars(text: str) -> int:
    return sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf')


class ChatTTSEngine:
    """ChatTTS 合成引擎 — 固定种子以保证输出稳定"""

    def __init__(self, cfg):
        self.cfg = cfg
        self._chat = None

    def _load(self):
        if self._chat is not None:
            return
        import ChatTTS
        print("  加载 ChatTTS 模型...")
        self._chat = ChatTTS.Chat()
        self._chat.load(compile=False)
        print("  ChatTTS 加载完成")

    def _set_deterministic(self, seed: int = None):
        """设置固定随机种子"""
        import torch
        if seed is not None:
            torch.manual_seed(seed)

    def synthesize(self, text: str, output_path: str) -> float:
        """
        合成单段语音，返回实际时长（秒）
        使用固定种子保证同一文案每次输出时长一致
        """
        self._load()
        self._set_deterministic(self.cfg.seed)

        params = self._chat.InferCodeParams(
            spk_emb=self._chat.sample_random_speaker(seed=self.cfg.seed),
            temperature=self.cfg.temperature,
            top_P=self.cfg.top_P,
            top_K=self.cfg.top_K,
        )

        wavs = self._chat.infer([text], params_infer_code=params)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), wavs[0], self.cfg.sr)

        duration = len(wavs[0]) / self.cfg.sr
        return duration

    def synthesize_all(
        self,
        optimized_segments: list[dict],
        output_dir: str,
        max_overrun: float = 0.12
    ) -> list[str]:
        """
        逐段合成所有优化文案，附时长校验。
        超出容限的段标记警告但不做时间拉伸（保持均匀语速）。
        返回所有音频文件路径列表。
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_files = []
        overrun_segments = []

        for i, seg in enumerate(optimized_segments):
            text = seg["text_optimized"]
            window = seg["duration"]
            chars = _count_chinese_chars(text)
            
            audio_path = output_dir / f"seg_{i:04d}_{seg['start']:.2f}s.wav"
            
            actual_dur = self.synthesize(text, str(audio_path))
            overrun = actual_dur - window

            status = "✓"
            if overrun > max_overrun:
                status = f"⚠ 超出 {overrun:.2f}s"
                overrun_segments.append((i, overrun))
            elif overrun < -0.3:
                status = f"△ 偏短 {abs(overrun):.2f}s"

            print(f"  [{i+1}/{len(optimized_segments)}] "
                  f"合成: {chars}字/{actual_dur:.2f}s (窗口{window:.2f}s) {status}")

            audio_files.append(str(audio_path))

        if overrun_segments:
            print(f"\n  ⚠ {len(overrun_segments)} 段超出时间窗口，建议重新优化文案：")
            for idx, delta in overrun_segments:
                seg = optimized_segments[idx]
                print(f"    段 {idx}: {seg['text_optimized'][:30]}... "
                      f"({seg['char_count_optimized']}字, 超出{delta:.2f}s)")

        return audio_files
