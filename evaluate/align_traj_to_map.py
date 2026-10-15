#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =========================
# 1. 用户需要修改的部分
# =========================

# VINS 轨迹文件
VINS_CSV = "/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/vins_result_loop_part.csv"

# 如果有平面图图片，就填图片路径；没有就设为 None
# MAP_IMAGE = "/home/pc/文档/mycode/vins_ws/src/VINS-Mono/output/evaluate/reference.jpeg"
MAP_IMAGE = None

# 平面图图片在地图坐标系中的范围
MAP_EXTENT = [0.0, 45.373, 0.0, 28.0]   # [xmin, xmax, ymin, ymax]

# 是否允许缩放
# True  -> 缩放 + 旋转 + 平移
# False -> 只旋转 + 平移
WITH_SCALE = True

# 轨迹里取哪些行作为控制点，从 0 开始, center_idx这一列编号
traj_indices = np.array(
    [135,219,304,465,570,702,1347,1441], #8.24改了
    dtype=int,
)

# 地图上的对应控制点坐标，单位 m
# 必须和 traj_indices 一一对应
map_points = np.array([ #改了，8.25
    [ 2.000,  3.000],    # P1，135
    [ 9.500,  3.000],    # P2，219
    [14.010,  3.000],    # P3，304
    [23.200,  3.000],    # P4，465
    [32.000,  3.000],    # P5，570
    [45.373,  6.346],    # P6，702
    [18.605, 25.975],    # P7，1347
    [5.000,  25.975],    # P8，1441
], dtype=float)

# 输出目录
OUTPUT_DIR = Path("/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/evaluate")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 输出文件
OUT_ALIGNED_CSV = OUTPUT_DIR / "aligned_trajectory_part.csv"
OUT_FIG = OUTPUT_DIR / "aligned_trajectory_part.png"
OUT_ROUTE_CURVE = OUTPUT_DIR / "route_distance_curve_part.png"
OUT_ROUTE_RMSE_CURVE = OUTPUT_DIR / "route_rmse_curve_part.png"
OUT_ROUTE_ERROR_CSV = OUTPUT_DIR / "aligned_trajectory_with_route_error_part.csv"
OUT_REPORT_TXT = OUTPUT_DIR / "evaluation_report_part.txt"

# 新增：xyz 三方向误差与 RMSE 输出
OUT_XYZ_ERROR_CSV = OUTPUT_DIR / "xyz_error_part.csv"
OUT_XYZ_ERROR_CURVE = OUTPUT_DIR / "xyz_error_curve_part.png"
OUT_XYZ_RMSE_CURVE = OUTPUT_DIR / "xyz_rmse_curve_part.png"


# =========================
# 2. 工具函数
# =========================

def read_vins_csv(csv_path: str) -> pd.DataFrame:
    """
    读取 VINS-Mono 输出的 csv。
    默认按无表头格式：
    col0: timestamp
    col1: x
    col2: y
    col3: z
    col4~7: quaternion
    """
    df = pd.read_csv(csv_path, header=None)
    if df.shape[1] < 4:
        raise ValueError("CSV 列数太少，至少应包含 timestamp, x, y, z")

    df = df.copy()
    df.columns = ["timestamp", "x", "y", "z"] + [f"c{i}" for i in range(df.shape[1] - 4)]
    return df


def umeyama_2d(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """
    2D Umeyama 相似变换。
    求 dst ≈ s * R * src + t
    """
    assert src.shape == dst.shape
    assert src.shape[1] == 2

    n = src.shape[0]
    mean_src = src.mean(axis=0)
    mean_dst = dst.mean(axis=0)

    src_demean = src - mean_src
    dst_demean = dst - mean_dst

    cov = (dst_demean.T @ src_demean) / n
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vt

    if with_scale:
        var_src = np.mean(np.sum(src_demean ** 2, axis=1))
        if var_src < 1e-12:
            raise ValueError("控制点退化，无法估计缩放比例")
        s = np.trace(np.diag(D) @ S) / var_src
    else:
        s = 1.0

    t = mean_dst - s * (R @ mean_src)
    return s, R, t


def apply_transform(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray):
    """points: Nx2，返回变换后的 Nx2。"""
    return (s * (R @ points.T)).T + t


def compute_errors(est: np.ndarray, gt: np.ndarray):
    """est, gt: Nx2，返回每个点误差、MAE、RMSE、MAX。"""
    e = np.linalg.norm(est - gt, axis=1)
    mae = np.mean(e)
    rmse = np.sqrt(np.mean(e ** 2))
    emax = np.max(e)
    return e, mae, rmse, emax


def point_to_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray):
    """
    points: Nx2
    a, b: 2D segment endpoints
    返回每个点到线段 ab 的距离与投影点。
    """
    ab = b - a
    ap = points - a
    ab2 = np.dot(ab, ab)

    if ab2 < 1e-12:
        proj = np.tile(a, (len(points), 1))
        dist = np.linalg.norm(points - proj, axis=1)
        return dist, proj

    ratio = (ap @ ab) / ab2
    ratio = np.clip(ratio, 0.0, 1.0)

    proj = a + np.outer(ratio, ab)
    dist = np.linalg.norm(points - proj, axis=1)
    return dist, proj


def distance_to_route(points: np.ndarray, route_segments):
    """
    points: Nx2
    route_segments: [(a1,b1), (a2,b2), ...]
    返回每个点到整条参考路线的最短距离、最近投影点、最近线段编号。
    """
    min_dist = np.full(len(points), np.inf)
    best_proj = np.zeros_like(points)
    best_seg_idx = np.full(len(points), -1, dtype=int)

    for i, (a, b) in enumerate(route_segments):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        d, proj = point_to_segment_distance(points, a, b)

        mask = d < min_dist
        min_dist[mask] = d[mask]
        best_proj[mask] = proj[mask]
        best_seg_idx[mask] = i

    return min_dist, best_proj, best_seg_idx


def print_route_stats(dist: np.ndarray):
    mae = np.mean(dist)
    rmse = np.sqrt(np.mean(dist ** 2))
    p50 = np.percentile(dist, 50)
    p95 = np.percentile(dist, 95)
    p99 = np.percentile(dist, 99)
    emax = np.max(dist)

    print("\n===== 全程轨迹到参考路线的距离统计 =====")
    print(f"MAE   = {mae:.4f} m")
    print(f"RMSE  = {rmse:.4f} m")
    print(f"P50   = {p50:.4f} m")
    print(f"P95   = {p95:.4f} m")
    print(f"P99   = {p99:.4f} m")
    print(f"MAX   = {emax:.4f} m")


def print_xyz_stats(err_x: np.ndarray, err_y: np.ndarray, err_z: np.ndarray):
    """
    打印 x/y/z 三方向误差统计。
    注意：x/y 是相对于最近参考路线投影点的方向误差；
          z 是相对于评价起点高度的垂向相对漂移。
    """
    def _stats(name, e):
        mae = np.mean(np.abs(e))
        rmse = np.sqrt(np.mean(e ** 2))
        p95 = np.percentile(np.abs(e), 95)
        emax = np.max(np.abs(e))
        print(f"{name}: MAE={mae:.4f} m, RMSE={rmse:.4f} m, P95={p95:.4f} m, MAX={emax:.4f} m")

    print("\n===== x/y/z 三方向误差统计 =====")
    _stats("X", err_x)
    _stats("Y", err_y)
    _stats("Z", err_z)


class Tee:
    """同时把 print 内容输出到终端和文本文件。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def cumulative_rmse(error: np.ndarray) -> np.ndarray:
    """累计 RMSE 曲线：第 i 个点的值 = 前 i 个误差的 RMSE。"""
    error = np.asarray(error, dtype=float)
    error2_cumsum = np.cumsum(error ** 2)
    n = np.arange(1, len(error) + 1)
    return np.sqrt(error2_cumsum / n)


def save_route_error_csv(df, aligned_xy, start_skip, dist_route, proj_route, seg_idx, out_csv):
    """保存带全程路线误差的信息，方便排查哪一段误差最大。"""
    out_df = df.copy()
    out_df["x_aligned"] = aligned_xy[:, 0]
    out_df["y_aligned"] = aligned_xy[:, 1]

    out_df["dist_to_route"] = np.nan
    out_df["proj_x"] = np.nan
    out_df["proj_y"] = np.nan
    out_df["nearest_seg_id"] = np.nan

    idx0 = start_skip
    idx1 = start_skip + len(dist_route)

    out_df.loc[idx0:idx1 - 1, "dist_to_route"] = dist_route
    out_df.loc[idx0:idx1 - 1, "proj_x"] = proj_route[:, 0]
    out_df.loc[idx0:idx1 - 1, "proj_y"] = proj_route[:, 1]
    out_df.loc[idx0:idx1 - 1, "nearest_seg_id"] = seg_idx

    out_df.to_csv(out_csv, index=False)
    print(f"已保存带全程路线误差的轨迹: {out_csv}")


def save_xyz_error_csv(
    start_skip,
    eval_xy,
    eval_z_relative,
    proj_route,
    seg_idx,
    err_x,
    err_y,
    err_z,
    rmse_x,
    rmse_y,
    rmse_z,
    out_csv,
):
    """保存每个点的 x/y/z 方向误差和累计 RMSE。"""
    n = len(err_x)
    xyz_df = pd.DataFrame({
        "traj_index": np.arange(start_skip, start_skip + n),
        "x_aligned": eval_xy[:, 0],
        "y_aligned": eval_xy[:, 1],
        "z_relative": eval_z_relative,
        "proj_x": proj_route[:, 0],
        "proj_y": proj_route[:, 1],
        "nearest_seg_id": seg_idx,
        "err_x": err_x,
        "err_y": err_y,
        "err_z": err_z,
        "abs_err_x": np.abs(err_x),
        "abs_err_y": np.abs(err_y),
        "abs_err_z": np.abs(err_z),
        "rmse_x_cumulative": rmse_x,
        "rmse_y_cumulative": rmse_y,
        "rmse_z_cumulative": rmse_z,
    })

    xyz_df.to_csv(out_csv, index=False)
    print(f"已保存 xyz 方向误差文件: {out_csv}")


# =========================
# 3. 主流程
# =========================

def main():
    # 读轨迹
    df = read_vins_csv(VINS_CSV)

    # 取 2D 轨迹，默认用 x-y
    traj_xy = df[["x", "y"]].to_numpy(dtype=float)
    traj_z = df["z"].to_numpy(dtype=float)

    # 检查控制点
    if len(traj_indices) != len(map_points):
        raise ValueError("traj_indices 数量和 map_points 数量不一致")

    if traj_indices.min() < 0 or traj_indices.max() >= len(traj_xy):
        raise IndexError(
            f"traj_indices 越界：最大索引 {traj_indices.max()}，轨迹总点数 {len(traj_xy)}"
        )

    traj_ctrl = traj_xy[traj_indices]

    # 求 2D 变换
    s, R, t = umeyama_2d(traj_ctrl, map_points, with_scale=WITH_SCALE)

    # 作用到整条 xy 轨迹
    aligned_xy = apply_transform(traj_xy, s, R, t)

    # z 方向没有真实地图高程，这里仅按同样比例缩放，并以评价起点高度为参考
    # 如果不希望 z 乘尺度，可以改成 aligned_z = traj_z.copy()
    aligned_z = s * traj_z

    # =========================
    # 参考路线
    # 当前写法：起点 -> 第一圈 -> 第二圈 -> 终点
    # =========================
    route_segments = [
        # 起点(0,0) -> A(0,3)
        (np.array([2.0, 3.0]),       np.array([45.373, 3.0])),

        # 第一圈
        (np.array([45.373, 3.0]),    np.array([45.373, 25.975])),
        (np.array([45.373, 25.975]), np.array([2.0, 25.975])),
        (np.array([2.0, 25.975]),    np.array([2.0, 3.0])),

        # 第二圈
        #(np.array([0.0, 3.0]),       np.array([45.373, 3.0])),
        #(np.array([45.373, 3.0]),    np.array([45.373, 25.975])),
        #(np.array([45.373, 25.975]), np.array([0.0, 25.975])),
        #(np.array([0.0, 25.975]),    np.array([0.0, 3.0])),

        # A(0,3) -> 终点(0,0)
        #(np.array([0.0, 3.0]),       np.array([0.0, 0.0])),
    ]

    # 可选：去掉起步初始化阶段，避免起点附近静止抖动把统计拉坏，这个初始化去掉的是点还是什么？
    start_skip = 0
    eval_xy = aligned_xy[start_skip:]
    eval_z = aligned_z[start_skip:]

    # 全程到参考路线的距离
    dist_route, proj_route, seg_idx = distance_to_route(eval_xy, route_segments)
    print_route_stats(dist_route)

    # 全程累计 RMSE
    cum_rmse = cumulative_rmse(dist_route)

    # =========================
    # x/y/z 三方向误差与 RMSE
    # =========================
    # x/y：相对于最近参考路线投影点的方向误差
    err_x = eval_xy[:, 0] - proj_route[:, 0]
    err_y = eval_xy[:, 1] - proj_route[:, 1]

    # z：由于没有真实高程参考，这里以评价起点高度为 0，统计垂向相对漂移
    z_ref = eval_z[0]
    eval_z_relative = eval_z - z_ref
    err_z = eval_z_relative

    rmse_x = cumulative_rmse(err_x)
    rmse_y = cumulative_rmse(err_y)
    rmse_z = cumulative_rmse(err_z)

    print_xyz_stats(err_x, err_y, err_z)

    # 闭合误差
    closure_error = np.linalg.norm(aligned_xy[-1] - aligned_xy[0])
    print("\n===== 闭合误差 =====")
    print(f"start-end closure = {closure_error:.4f} m")

    # 作用到控制点并算误差
    aligned_ctrl = apply_transform(traj_ctrl, s, R, t)
    e, mae, rmse, emax = compute_errors(aligned_ctrl, map_points)

    # 打印变换参数和控制点残差
    print("===== 变换参数 =====")
    print(f"with_scale = {WITH_SCALE}")
    print(f"scale s = {s:.6f}")
    print("R =")
    print(R)
    print("t =")
    print(t)

    print("\n===== 控制点残差 =====")
    for i, err in enumerate(e, start=1):
        print(f"P{i}: {err:.4f} m")
    print(f"\nMAE  = {mae:.4f} m")
    print(f"RMSE = {rmse:.4f} m")
    print(f"MAX  = {emax:.4f} m")

    # 保存对齐后的轨迹
    out_df = df.copy()
    out_df["x_aligned"] = aligned_xy[:, 0]
    out_df["y_aligned"] = aligned_xy[:, 1]
    out_df["z_scaled_relative_to_eval_start"] = aligned_z - z_ref
    out_df.to_csv(OUT_ALIGNED_CSV, index=False)
    print(f"\n已保存对齐轨迹: {OUT_ALIGNED_CSV}")

    save_route_error_csv(
        df=df,
        aligned_xy=aligned_xy,
        start_skip=start_skip,
        dist_route=dist_route,
        proj_route=proj_route,
        seg_idx=seg_idx,
        out_csv=OUT_ROUTE_ERROR_CSV,
    )

    save_xyz_error_csv(
        start_skip=start_skip,
        eval_xy=eval_xy,
        eval_z_relative=eval_z_relative,
        proj_route=proj_route,
        seg_idx=seg_idx,
        err_x=err_x,
        err_y=err_y,
        err_z=err_z,
        rmse_x=rmse_x,
        rmse_y=rmse_y,
        rmse_z=rmse_z,
        out_csv=OUT_XYZ_ERROR_CSV,
    )

    # =========================
    # 图 1：轨迹贴合图 + 参考路线
    # =========================
    plt.figure(figsize=(10, 7))

    if MAP_IMAGE is not None and Path(MAP_IMAGE).exists():
        img = plt.imread(MAP_IMAGE)
        plt.imshow(img, extent=MAP_EXTENT, origin="lower", aspect="auto")

    plt.scatter(map_points[:, 0], map_points[:, 1], c="red", s=50, label="Map control points")

    for i, p in enumerate(map_points, start=1):
        plt.text(p[0], p[1], f"P{i}", color="red", fontsize=10)

    plt.plot(aligned_xy[:, 0], aligned_xy[:, 1], "g-", linewidth=1.5, label="Aligned trajectory")

    for i, (a, b) in enumerate(route_segments):
        label = "Reference route" if i == 0 else None
        plt.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="orange",
            linestyle="--",
            linewidth=2.0,
            alpha=0.9,
            label=label,
        )

    plt.scatter(aligned_ctrl[:, 0], aligned_ctrl[:, 1], c="blue", s=35, label="Aligned trajectory control points")

    for i in range(len(map_points)):
        xs = [map_points[i, 0], aligned_ctrl[i, 0]]
        ys = [map_points[i, 1], aligned_ctrl[i, 1]]
        plt.plot(xs, ys, "k--", linewidth=0.8)

    plt.xlabel("X / m")
    plt.ylabel("Y / m")
    plt.title("Trajectory aligned to floor plan")
    plt.axis("equal")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300)
    print(f"已保存图像: {OUT_FIG}")
    plt.show()

    # =========================
    # 图 2：全程偏离距离曲线
    # =========================
    plt.figure(figsize=(10, 4))
    plt.plot(dist_route, linewidth=1.0)
    plt.xlabel("Trajectory point index")
    plt.ylabel("Distance to reference route / m")
    plt.title("Full-trajectory deviation from reference route")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_ROUTE_CURVE, dpi=300)
    print(f"已保存全程偏离曲线: {OUT_ROUTE_CURVE}")
    plt.show()

    # =========================
    # 图 3：全程累计 RMSE 曲线，仅保留累计 RMSE
    # =========================
    plt.figure(figsize=(10, 4))
    plt.plot(cum_rmse, linewidth=1.8, label="Cumulative RMSE")
    plt.xlabel("Trajectory point index")
    plt.ylabel("RMSE / m")
    plt.title("Full-trajectory cumulative RMSE")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_ROUTE_RMSE_CURVE, dpi=300)
    print(f"已保存全程 RMSE 曲线图: {OUT_ROUTE_RMSE_CURVE}")
    plt.show()

    # =========================
    # 图 4：每个点的 x/y/z 方向绝对误差
    # =========================
    plt.figure(figsize=(10, 4))
    plt.plot(np.abs(err_x), label="|X error|", linewidth=1.2)
    plt.plot(np.abs(err_y), label="|Y error|", linewidth=1.2)
    plt.plot(np.abs(err_z), label="|Z relative drift|", linewidth=1.2)
    plt.xlabel("Trajectory point index")
    plt.ylabel("Absolute error / m")
    plt.title("Point-wise absolute errors in X/Y/Z directions")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_XYZ_ERROR_CURVE, dpi=300)
    print(f"已保存 xyz 方向逐点误差图: {OUT_XYZ_ERROR_CURVE}")
    plt.show()

    # =========================
    # 图 5：x/y/z 三方向累计 RMSE 曲线
    # =========================
    plt.figure(figsize=(10, 4))
    plt.plot(rmse_x, label="X cumulative RMSE", linewidth=1.5)
    plt.plot(rmse_y, label="Y cumulative RMSE", linewidth=1.5)
    plt.plot(rmse_z, label="Z cumulative RMSE", linewidth=1.5)
    plt.xlabel("Trajectory point index")
    plt.ylabel("RMSE / m")
    plt.title("Cumulative RMSE in X/Y/Z directions")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_XYZ_RMSE_CURVE, dpi=300)
    print(f"已保存 xyz 三方向 RMSE 曲线图: {OUT_XYZ_RMSE_CURVE}")
    plt.show()


if __name__ == "__main__":
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(OUT_REPORT_TXT, "w", encoding="utf-8") as f:
        tee = Tee(original_stdout, f)
        sys.stdout = tee
        sys.stderr = tee
        try:
            main()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

    print(f"已保存终端输出报告: {OUT_REPORT_TXT}")
