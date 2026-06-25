"""
video_merger.py — 阶段4：音频拼接 + 视频合并模块
按精确时间戳将各段音频拼成完整音轨，用 FFmpeg 替换原视频音轨
"""

import subprocess
import numpy as np
import soundfile as sf
from pathlib import Path


def build_full_audio(
    optimized_segments: list[dict],
    audio_files: list[str],
    total_duration: float,
    output_path: str,
    sr: int = 24000
):
    """
    按时间戳将各段 TTS 音频拼接为一条完整音轨。
    段间留白用静音填充，超出时间窗口的部分截断。
    """
    full = np.zeros(int(total_duration * sr) + sr, dtype=np.float32)

    for seg, audio_file in zip(optimized_segments, audio_files):
        y, file_sr = sf.read(audio_file)
        if file_sr != sr:
            import librosa
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

        start_sample = int(seg["start"] * sr)
        end_sample = min(start_sample + len(y), len(full))
        copy_len = end_sample - start_sample

        full[start_sample:end_sample] = y[:copy_len]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, full, sr)
    print(f"  完整音轨已生成: {output_path} ({len(full)/sr:.1f}s)")

    return output_path


def merge_video_audio(
    video_path: str,
    audio_path: str,
    output_path: str,
    audio_codec: str = "aac",
    audio_bitrate: str = "192k"
):
    """
    使用 FFmpeg 将新音轨替换原视频音轨。
    视频流直接复制（不重编码），保证画质无损。
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", audio_codec,
        "-b:a", audio_bitrate,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_path
    ]

    print(f"  执行合并: ffmpeg ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"  FFmpeg 错误:\n{result.stderr}")
        raise RuntimeError("FFmpeg 合并失败")
    
    print(f"  输出视频: {output_path}")


def validate_audio_segments(
    optimized_segments: list[dict],
    audio_files: list[str]
) -> tuple[list[int], list[int]]:
    """
    校验所有音频段是否在时间窗口内。
    返回 (合格段索引列表, 超标段索引列表)
    """
    ok_list = []
    overrun_list = []

    for i, (seg, audio_file) in enumerate(zip(optimized_segments, audio_files)):
        data, sr = sf.read(audio_file)
        actual_dur = len(data) / sr
        if actual_dur <= seg["duration"] + 0.1:
            ok_list.append(i)
        else:
            overrun_list.append(i)

    return ok_list, overrun_list
