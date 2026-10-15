#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""从VINS轨迹中检测停顿段，并输出可与视频对应的时间信息。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================
# 1. 用户配置
# =========================

CSV_FILE = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/"
    "vins_result_loop.csv"
)

# VINS CSV第一列的准确单位。当前原脚本按纳秒读取。
TIMESTAMP_UNIT = "ns"

# 速度低于该值时视为静止。
STOP_SPEED_THRESHOLD = 0.05

# 连续静止至少达到该时长才保留。
MIN_STOP_DURATION_S = 5.0

# 对速度使用居中滑动中位数。
USE_SMOOTH = True
SMOOTH_WINDOW = 5

# 相邻两个静止区间之间，如果间隔不超过该值，可选择合并。
# 默认0.0表示不合并，保持原脚本行为。
MERGE_GAP_S = 0.0

OUTPUT_DIR = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/evaluate/updated/loop"
)
OUT_SEGMENTS_CSV = OUTPUT_DIR / "stop_segments_updated_loop.csv"
OUT_SPEED_CSV = OUTPUT_DIR / "trajectory_speed_updated_loop.csv"
OUT_PLOT = OUTPUT_DIR / "speed_stop_segments_updated_loop.png"

SHOW_PLOT = True


# =========================
# 2. 数据读取与校验
# =========================

def timestamp_scale_to_seconds(unit: str) -> float:
    scales = {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
    }
    if unit not in scales:
        raise ValueError(
            f"不支持的TIMESTAMP_UNIT={unit!r}；只允许s、ms、us、ns"
        )
    return scales[unit]


def read_vins_csv(path: Path) -> pd.DataFrame:
    """读取无表头VINS CSV：timestamp,x,y,z,...。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到VINS轨迹文件: {path}")

    df = pd.read_csv(path, header=None)
    if df.shape[1] < 4:
        raise ValueError("CSV至少需要4列：timestamp、x、y、z")

    df = df.copy()
    df.columns = ["timestamp", "x", "y", "z"] + [
        f"c{i}" for i in range(df.shape[1] - 4)
    ]

    required = ["timestamp", "x", "y", "z"]
    for column in required:
        df[column] = pd.to_numeric(df[column], errors="raise")

    values = df[required].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("timestamp、x、y、z中存在NaN或无穷值")

    if len(df) < 2:
        raise ValueError("轨迹点少于2个，无法计算速度")

    return df.reset_index(drop=True)


# =========================
# 3. 速度计算
# =========================

def compute_speed(df: pd.DataFrame):
    scale = timestamp_scale_to_seconds(TIMESTAMP_UNIT)
    timestamp_raw = df["timestamp"].to_numpy(dtype=np.float64)
    time_s = timestamp_raw * scale
    time_from_start_s = time_s - time_s[0]

    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    dt = np.diff(time_s)

    invalid_dt = np.flatnonzero(dt <= 0.0)
    if len(invalid_dt) > 0:
        first = int(invalid_dt[0])
        raise ValueError(
            "轨迹时间戳必须严格递增："
            f"index {first} -> {first + 1} 的dt={dt[first]}"
        )

    distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    raw_speed = np.zeros(len(df), dtype=np.float64)
    raw_speed[1:] = distance / dt

    speed = raw_speed.copy()
    if USE_SMOOTH:
        if SMOOTH_WINDOW <= 0:
            raise ValueError("SMOOTH_WINDOW必须大于0")
        speed = (
            pd.Series(speed)
            .rolling(
                window=SMOOTH_WINDOW,
                center=True,
                min_periods=1,
            )
            .median()
            .to_numpy(dtype=np.float64)
        )

    return time_s, time_from_start_s, raw_speed, speed


# =========================
# 4. 停顿段检测
# =========================

def contiguous_true_ranges(mask: np.ndarray):
    ranges = []
    index = 0
    while index < len(mask):
        if not mask[index]:
            index += 1
            continue

        start = index
        while index < len(mask) and mask[index]:
            index += 1
        ranges.append([start, index - 1])

    return ranges


def merge_ranges_by_time(ranges, time_s: np.ndarray, max_gap_s: float):
    if max_gap_s < 0.0:
        raise ValueError("MERGE_GAP_S不能小于0")
    if not ranges or max_gap_s == 0.0:
        return ranges

    merged = [ranges[0].copy()]
    for start, end in ranges[1:]:
        previous_end = merged[-1][1]
        gap_s = time_s[start] - time_s[previous_end]
        if gap_s <= max_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def extract_stop_segments(
    df: pd.DataFrame,
    time_s: np.ndarray,
    time_from_start_s: np.ndarray,
    speed: np.ndarray,
) -> pd.DataFrame:
    stop_mask = speed < STOP_SPEED_THRESHOLD
    ranges = contiguous_true_ranges(stop_mask)
    ranges = merge_ranges_by_time(ranges, time_s, MERGE_GAP_S)

    rows = []
    for start, end in ranges:
        duration_s = time_s[end] - time_s[start]
        if duration_s < MIN_STOP_DURATION_S:
            continue

        center_idx = (start + end) // 2
        position_mean = df.loc[start:end, ["x", "y", "z"]].mean()
        position_std = df.loc[start:end, ["x", "y", "z"]].std(ddof=0)

        rows.append({
            "segment_id": len(rows) + 1,
            "start_idx": int(start),
            "end_idx": int(end),
            "sample_count": int(end - start + 1),
            "duration_s": float(duration_s),
            "center_idx": int(center_idx),
            "start_timestamp": int(df.loc[start, "timestamp"]),
            "center_timestamp": int(df.loc[center_idx, "timestamp"]),
            "end_timestamp": int(df.loc[end, "timestamp"]),
            "start_time_from_trajectory_s": float(time_from_start_s[start]),
            "center_time_from_trajectory_s": float(
                time_from_start_s[center_idx]
            ),
            "end_time_from_trajectory_s": float(time_from_start_s[end]),
            "mean_x": float(position_mean["x"]),
            "mean_y": float(position_mean["y"]),
            "mean_z": float(position_mean["z"]),
            "std_x": float(position_std["x"]),
            "std_y": float(position_std["y"]),
            "std_z": float(position_std["z"]),
        })

    return pd.DataFrame(rows)


# =========================
# 5. 输出和绘图
# =========================

def save_speed_csv(
    df: pd.DataFrame,
    time_from_start_s: np.ndarray,
    raw_speed: np.ndarray,
    speed: np.ndarray,
    output_path: Path,
):
    output = pd.DataFrame({
        "trajectory_index": np.arange(len(df), dtype=int),
        "timestamp": df["timestamp"].to_numpy(),
        "time_from_trajectory_start_s": time_from_start_s,
        "raw_speed_mps": raw_speed,
        "smoothed_speed_mps": speed,
    })
    output.to_csv(output_path, index=False)


def plot_speed_segments(
    time_from_start_s: np.ndarray,
    speed: np.ndarray,
    segments: pd.DataFrame,
    output_path: Path,
):
    figure, axis = plt.subplots(figsize=(13, 5))
    axis.plot(
        time_from_start_s,
        speed,
        linewidth=1.0,
        label="Smoothed speed",
    )

    for row in segments.itertuples(index=False):
        start_time = float(row.start_time_from_trajectory_s)
        end_time = float(row.end_time_from_trajectory_s)
        center_time = float(row.center_time_from_trajectory_s)
        axis.axvspan(start_time, end_time, color="red", alpha=0.18)
        axis.text(
            center_time,
            STOP_SPEED_THRESHOLD * 1.15,
            f"S{int(row.segment_id)}",
            color="red",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axis.axhline(
        STOP_SPEED_THRESHOLD,
        color="green",
        linestyle="--",
        label=f"Stop threshold = {STOP_SPEED_THRESHOLD:.3f} m/s",
    )
    axis.set_xlabel("Time from trajectory start / s")
    axis.set_ylabel("Speed / (m/s)")
    axis.set_title("Detected stop segments")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = read_vins_csv(CSV_FILE)
    time_s, time_from_start_s, raw_speed, speed = compute_speed(df)
    segments = extract_stop_segments(
        df,
        time_s,
        time_from_start_s,
        speed,
    )

    if segments.empty:
        print("没有检测到满足条件的停顿段。")
        print(f"当前STOP_SPEED_THRESHOLD={STOP_SPEED_THRESHOLD}")
        print(f"当前MIN_STOP_DURATION_S={MIN_STOP_DURATION_S}")
        return

    segments.to_csv(OUT_SEGMENTS_CSV, index=False)
    save_speed_csv(
        df,
        time_from_start_s,
        raw_speed,
        speed,
        OUT_SPEED_CSV,
    )
    plot_speed_segments(
        time_from_start_s,
        speed,
        segments,
        OUT_PLOT,
    )

    print("\n===== 检测到的停顿段 =====")
    print(segments.to_string(index=False))
    print(f"\n停顿段数量: {len(segments)}")
    print(f"停顿段CSV: {OUT_SEGMENTS_CSV}")
    print(f"速度CSV: {OUT_SPEED_CSV}")
    print(f"速度图: {OUT_PLOT}")
    print("\n视频对应优先使用以下列：")
    print("segment_id、start_time_from_trajectory_s、")
    print("center_time_from_trajectory_s、end_time_from_trajectory_s")


if __name__ == "__main__":
    main()
