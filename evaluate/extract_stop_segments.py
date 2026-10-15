import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# 1. 用户需要修改的参数
# =========================

CSV_FILE = "/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/vins_result_no_loop.csv"

# 速度阈值（m/s）
# 停顿时通常可以先试 0.03 ~ 0.08
STOP_SPEED_THRESHOLD = 0.05

# 最短停顿时间（秒）
# 你前面说现场每个点停 2~3 秒，先设 1.5 比较稳
MIN_STOP_DURATION = 5

# 是否对速度做简单平滑
USE_SMOOTH = True

# 平滑窗口（样本点数）
SMOOTH_WINDOW = 5

# 输出目录
OUTPUT_DIR = Path("/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/evaluate/no_loop")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 输出文件
OUT_SEGMENTS_CSV = OUTPUT_DIR / "stop_segments_no_loop.csv"
OUT_PLOT = OUTPUT_DIR / "speed_stop_segments_no_loop.png"


# =========================
# 2. 读入 VINS csv
# =========================

def read_vins_csv(path):
    """
    默认格式：
    col0: timestamp (ns)
    col1: x
    col2: y
    col3: z
    col4~: quaternion / 其他
    """
    df = pd.read_csv(path, header=None)

    if df.shape[1] < 4:
        raise ValueError("CSV 至少需要 4 列：timestamp, x, y, z")

    df = df.copy()
    df.columns = ["timestamp", "x", "y", "z"] + [f"c{i}" for i in range(df.shape[1] - 4)]
    return df


# =========================
# 3. 计算速度
# =========================

def compute_speed(df):
    t = df["timestamp"].to_numpy(dtype=np.float64) / 1e9  # ns -> s
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    z = df["z"].to_numpy(dtype=np.float64)

    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)
    dz = np.diff(z)

    ds = np.sqrt(dx**2 + dy**2 + dz**2)

    speed = np.zeros(len(df))
    speed[1:] = ds / np.maximum(dt, 1e-9)

    if USE_SMOOTH:
        speed = pd.Series(speed).rolling(
            window=SMOOTH_WINDOW,
            center=True,
            min_periods=1
        ).median().to_numpy()

    return t, speed


# =========================
# 4. 提取停顿段
# =========================

def extract_stop_segments(df, t, speed, threshold, min_duration):
    is_stop = speed < threshold

    segments = []
    n = len(is_stop)
    i = 0

    while i < n:
        if not is_stop[i]:
            i += 1
            continue

        start = i
        while i < n and is_stop[i]:
            i += 1
        end = i - 1

        duration = t[end] - t[start]

        if duration >= min_duration:
            center_idx = (start + end) // 2
            mean_x = df.loc[start:end, "x"].mean()
            mean_y = df.loc[start:end, "y"].mean()
            mean_z = df.loc[start:end, "z"].mean()

            segments.append({
                "segment_id": len(segments) + 1,
                "start_idx": start,
                "end_idx": end,
                "duration_s": duration,
                "center_idx": center_idx,
                "mean_x": mean_x,
                "mean_y": mean_y,
                "mean_z": mean_z
            })

    return pd.DataFrame(segments)


# =========================
# 5. 画图
# =========================

def plot_speed_segments(t, speed, seg_df, out_png):
    plt.figure(figsize=(12, 5))
    plt.plot(t, speed, label="speed (m/s)", linewidth=1)

    for _, row in seg_df.iterrows():
        plt.axvspan(
            t[int(row["start_idx"])],
            t[int(row["end_idx"])],
            color="red",
            alpha=0.2
        )
        plt.text(
            t[int(row["center_idx"])],
            np.max(speed) * 0.9,
            f"P{int(row['segment_id'])}",
            color="red",
            ha="center"
        )

    plt.axhline(STOP_SPEED_THRESHOLD, color="green", linestyle="--", label="stop threshold")
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.title("Speed and detected stop segments")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


# =========================
# 6. 主程序
# =========================

def main():
    df = read_vins_csv(CSV_FILE)
    t, speed = compute_speed(df)
    seg_df = extract_stop_segments(df, t, speed, STOP_SPEED_THRESHOLD, MIN_STOP_DURATION)

    if len(seg_df) == 0:
        print("没有检测到满足条件的停顿段。")
        print("建议尝试：")
        print("1. 提高 STOP_SPEED_THRESHOLD，例如 0.08")
        print("2. 降低 MIN_STOP_DURATION，例如 1.0")
        return

    print("\n===== 自动检测到的停顿段 =====")
    print(seg_df.to_string(index=False))

    seg_df.to_csv(OUT_SEGMENTS_CSV, index=False)
    print(f"\n已保存停顿段信息到: {OUT_SEGMENTS_CSV}")

    print("\n===== 可直接用于 traj_indices 的 center_idx =====")
    print(seg_df["center_idx"].to_list())

    plot_speed_segments(t, speed, seg_df, OUT_PLOT)
    print(f"已保存速度图到: {OUT_PLOT}")


if __name__ == "__main__":
    main()
