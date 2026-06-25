"""
llm_optimizer.py — 阶段2：LLM 文案优化模块
按时间窗口逐段优化，严格按照字数预算控制，带重试兜底机制
"""

import re
from openai import OpenAI

from .asr_engine import SubtitleSegment


SYSTEM_PROMPT = """你是专业的视频教程字幕优化专家。请严格遵循以下规则优化用户发给你的字幕文案：

1. 去除多余语气词：嗯、啊、呃、就是、然后呢、这个、那个 等不承载信息的词
2. 将口语化、重复、断裂的句子改写成流畅的教程风格，清楚自然，偏真人女生教学讲解
3. 保持原时间节奏：不引入原文没有的新操作步骤，不增加新概念
4. [严格约束] 优化后文案的汉字数量必须落在给定的字数范围内
5. 只返回优化后的文案文本，不要任何解释、标记或前后缀
"""


def count_chinese_chars(text: str) -> int:
    """仅统计中文字符（含CJK扩展），不含标点"""
    return sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf')


def quick_strip_fillers(text: str) -> str:
    """快速去语气词，用于最终兜底"""
    fillers = r'(嗯|啊|呃|哦|嘛|吧|呗|呐|呢|哈|呵)'
    words = r'(就是|然后呢|然后|那个|这个|就是说|对吧|你知道吧|反正|其实)'
    text = re.sub(words, '', text)
    text = re.sub(fillers, '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class LLMOptimizer:
    """LLM 文案优化器"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.api_base
        )

    def optimize_segment(
        self,
        seg: SubtitleSegment,
        target_chars: int,
        lower: int,
        upper: int,
        retry_count: int = 0
    ) -> str:
        """优化单个字幕片段，字数严格控制在 [lower, upper] 区间内"""
        window_info = (
            f"时间窗口：{seg.start}s → {seg.end}s（共 {seg.duration:.2f}s）\n"
            f"原文字数：{seg.char_count} 字\n"
            f"字数要求：{lower} ～ {upper} 字\n\n"
            f"原文：{seg.text}"
        )

        response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": window_info}
            ],
            temperature=self.cfg.temperature
        )

        result = response.choices[0].message.content.strip()
        actual = count_chinese_chars(result)

        if lower <= actual <= upper:
            return result

        if retry_count >= self.cfg.max_retries:
            print(f"    [兜底] 字数 {actual} 仍不达标({lower}~{upper})，" 
                  f"使用去语气词版本")
            return quick_strip_fillers(seg.text)[:upper * 2]  # 粗略截断

        direction = "太长，请删减" if actual > upper else "太短，请补充过渡词"
        print(f"    [重试 {retry_count+1}] 字数 {actual} 不达标，{direction}")

        retry_prompt = (
            f"上一轮你的输出有 {actual} 字，但要求是 {lower} ～ {upper} 字（{direction}）。"
            f"请重新优化：\n\n{seg.text}"
        )

        retry_response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": window_info},
                {"role": "assistant", "content": result},
                {"role": "user", "content": retry_prompt}
            ],
            temperature=max(0.1, self.cfg.temperature - 0.05 * retry_count)
        )

        new_result = retry_response.choices[0].message.content.strip()
        new_actual = count_chinese_chars(new_result)

        if lower <= new_actual <= upper:
            return new_result

        return self.optimize_segment(seg, target_chars, lower, upper, retry_count + 1)

    def optimize_all(
        self,
        segments: list[SubtitleSegment],
        chars_per_second: float,
        tolerance_pct: float = 0.05
    ) -> list[dict]:
        """批量优化所有字幕片段，返回带优化文案的 dict 列表"""
        optimized = []
        total = len(segments)
        
        for i, seg in enumerate(segments):
            target = round(seg.duration * chars_per_second)
            lower = max(1, round(target * (1 - tolerance_pct)))
            upper = round(target * (1 + tolerance_pct))
            
            print(f"  [{i+1}/{total}] {seg.start:.1f}-{seg.end:.1f}s "
                  f"({seg.char_count}字 → 目标{target}字 [{lower},{upper}])")
            
            new_text = self.optimize_segment(seg, target, lower, upper)
            actual_chars = count_chinese_chars(new_text)

            optimized.append({
                "start": seg.start,
                "end": seg.end,
                "duration": seg.duration,
                "text_raw": seg.text,
                "char_count_raw": seg.char_count,
                "text_optimized": new_text,
                "char_count_optimized": actual_chars,
                "target_chars": target,
                "lower": lower,
                "upper": upper
            })
            print(f"    结果: {actual_chars}字 ✓" if lower <= actual_chars <= upper
                  else f"    结果: {actual_chars}字 (偏差)")
        
        return optimized
