"""
calibrate.py — 语速标定工具
用 ChatTTS 合成测试文案，统计实际字速，写入配置文件
"""

import sys
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config


def calibrate(config_path: str = None):
    cfg = load_config(config_path)
    
    print("=" * 60)
    print("ChatTTS 语速标定工具")
    print("=" * 60)
    print(f"\n配置参数:")
    print(f"  seed: {cfg.tts.seed}")
    print(f"  temperature: {cfg.tts.temperature}")
    print(f"  sr: {cfg.tts.sr} Hz")
    print(f"\n使用 {len(cfg.calibration_samples)} 条测试文案进行标定...\n")

    from src.tts_engine import ChatTTSEngine
    engine = ChatTTSEngine(cfg.tts)

    total_chars = 0
    total_duration = 0.0
    workspace = cfg.paths.workspace_path / "calibration"
    workspace.mkdir(parents=True, exist_ok=True)

    individual_rates = []
    for i, sample in enumerate(cfg.calibration_samples):
        chars = sum(1 for ch in sample if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf')
        out_path = workspace / f"calib_{i}.wav"
        dur = engine.synthesize(sample, str(out_path))
        rate = chars / dur
        total_chars += chars
        total_duration += dur
        individual_rates.append(rate)
        print(f"  [{i+1:2d}] {chars:2d}字 / {dur:.2f}s = {rate:.3f} 字/秒  \"{sample[:20]}...\"")

    avg_rate = total_chars / total_duration

    print(f"\n{'─' * 40}")
    print(f"  总字数: {total_chars}")
    print(f"  总时长: {total_duration:.2f}s")
    print(f"  平均语速: {avg_rate:.3f} 字/秒")
    print(f"  语速范围: {min(individual_rates):.3f} ~ {max(individual_rates):.3f}")
    print(f"{'─' * 40}")

    # 写回配置文件
    config_file = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(config_file, "r", encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f)
    
    old_value = yaml_data["tts"]["chars_per_second"]
    yaml_data["tts"]["chars_per_second"] = round(avg_rate, 2)
    
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    print(f"\n  配置已更新: config.yaml")
    print(f"  chars_per_second: {old_value} → {round(avg_rate, 2)}")
    print(f"\n标定完成。请将此语速值用于后续所有优化流程。")


if __name__ == "__main__":
    calibrate()
