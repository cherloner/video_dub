"""
config.py — 配置加载模块
从 config.yaml 读取所有参数，提供统一访问接口
"""

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class ASRConfig:
    model: str = "large-v3"
    device: str = "cuda"
    compute_type: str = "float16"
    batch_size: int = 16
    language: str = "zh"
    vad_filter: bool = True


@dataclass
class LLMConfig:
    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o"
    temperature: float = 0.3
    max_retries: int = 3


@dataclass
class TTSConfig:
    engine: str = "chattts"
    chars_per_second: float = 4.2
    seed: int = 42
    temperature: float = 0.0001
    top_P: float = 0.7
    top_K: int = 20
    sr: int = 24000


@dataclass
class TextBudgetConfig:
    tolerance_pct: float = 0.05


@dataclass
class DurationCheckConfig:
    max_overrun_seconds: float = 0.12


@dataclass
class MergerConfig:
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"


@dataclass
class PathsConfig:
    output_dir: str = "output"
    workspace_dir: str = "workspace"

    @property
    def output_path(self) -> Path:
        return _resolve_path(self.output_dir)

    @property
    def workspace_path(self) -> Path:
        return _resolve_path(self.workspace_dir)


@dataclass
class PipelineConfig:
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    text_budget: TextBudgetConfig = field(default_factory=TextBudgetConfig)
    duration_check: DurationCheckConfig = field(default_factory=DurationCheckConfig)
    merger: MergerConfig = field(default_factory=MergerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    calibration_samples: list = field(default_factory=list)


def load_config(config_path: str = None) -> PipelineConfig:
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = PipelineConfig()

    if "asr" in raw:
        cfg.asr = ASRConfig(**raw["asr"])
    if "llm" in raw:
        cfg.llm = LLMConfig(**raw["llm"])
    if "tts" in raw:
        cfg.tts = TTSConfig(**raw["tts"])
    if "text_budget" in raw:
        cfg.text_budget = TextBudgetConfig(**raw["text_budget"])
    if "duration_check" in raw:
        cfg.duration_check = DurationCheckConfig(**raw["duration_check"])
    if "merger" in raw:
        cfg.merger = MergerConfig(**raw["merger"])
    if "paths" in raw:
        cfg.paths = PathsConfig(**raw["paths"])
    if "calibration_samples" in raw:
        cfg.calibration_samples = raw["calibration_samples"]

    return cfg
