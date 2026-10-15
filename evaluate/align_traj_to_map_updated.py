#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VINS二维轨迹处理工具。

工作模式：
1. preview:不使用地图对应关系,只按一段已知直线转正轨迹,并标出所有停顿段。
2. align:视频确认对应关系后,用停顿段平均坐标估计二维刚体/相似变换。
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================
# 1. 用户配置
# =========================

VINS_CSV = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/"
    "vins_result_loop.csv"
)

STOP_SEGMENTS_CSV = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/"
    "evaluate/updated/loop/"
    "stop_segments_updated_loop.csv"
)

# "preview"：先转正、显示S1～Sn，不计算地图误差。
# "align"：确认停顿段与地图点对应后，计算最终变换和误差。
MODE = "preview"

SHOW_PLOT = True


# -------------------------
# preview模式配置
# -------------------------

# 这两个停顿段必须位于同一条明确的直线上。
# 当前先使用S2指向S7；必须结合视频确认实际方向。
PREVIEW_LINE_START_STOP_ID = 2
PREVIEW_LINE_END_STOP_ID = 7

# 希望上面这条有向线段在预览图中的方向：
# 0度=向右，90度=向上，180度=向左，-90度=向下。
PREVIEW_TARGET_DIRECTION_DEG = 0.0

# 转正后把起始停顿段移到该坐标。这里只是预览坐标，不是地图坐标。
PREVIEW_ORIGIN_XY = np.array([0.0, 0.0], dtype=float)

PREVIEW_OUTPUT_DIR = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/"
    "evaluate/updated/loop/"
    "trajectory_preview"
)
PREVIEW_CSV = PREVIEW_OUTPUT_DIR / "trajectory_rotated_preview_loop.csv"
PREVIEW_STOPS_CSV = PREVIEW_OUTPUT_DIR / "stops_rotated_preview_loop.csv"
PREVIEW_FIG = PREVIEW_OUTPUT_DIR / "trajectory_rotated_with_all_stops_loop.png"
PREVIEW_TRANSFORM_JSON = PREVIEW_OUTPUT_DIR / "preview_transform_loop.json"


# -------------------------
# align模式配置
# -------------------------

# 看完视频后，在这里填写准确的停顿段ID。
# 顺序必须与MAP_POINTS逐行严格对应。
ALIGNMENT_STOP_IDS = np.array([], dtype=int)

# 看完视频后填写准确地图坐标，单位m。
# 例子必须删除后再填写，当前保持空数组以阻止误用。
MAP_POINTS = np.empty((0, 2), dtype=float)

# False：只旋转+平移，供UWB米制坐标对齐使用。
# True：统一缩放+旋转+平移，只供明确声明尺度对齐的轨迹评价使用。
WITH_SCALE = False

ALIGN_OUTPUT_DIR = Path(
    "/media/pc/snivy/data/output/"
    "2026_07_24_16_38_14_restore_test/"
    "evaluate/updated/"
    "evaluate_confirmed"
)
ALIGNED_CSV = ALIGN_OUTPUT_DIR / "aligned_trajectory_confirmed.csv"
ALIGNED_STOPS_CSV = ALIGN_OUTPUT_DIR / "aligned_stops_confirmed.csv"
ALIGNED_FIG = ALIGN_OUTPUT_DIR / "aligned_trajectory_confirmed.png"
ALIGNMENT_REPORT = ALIGN_OUTPUT_DIR / "alignment_report.txt"
ALIGNMENT_TRANSFORM_JSON = ALIGN_OUTPUT_DIR / "alignment_transform.json"

# 参考路线只用于地图平面显示，不用于求变换。
A = np.array([2.000, 3.000], dtype=float)
RIGHT_BOTTOM = np.array([45.373, 3.000], dtype=float)
RIGHT_TOP = np.array([45.373, 25.975], dtype=float)
B = np.array([2.000, 25.975], dtype=float)

REFERENCE_ROUTE_SEGMENTS = [
    # A → 右下角
    (A, RIGHT_BOTTOM),

    # 右下角 → 右上角
    (RIGHT_BOTTOM, RIGHT_TOP),

    # 右上角 → B
    (RIGHT_TOP, B),

    # 最后一段：B → A
    (B, A),
]


# =========================
# 2. 读取与校验
# =========================

def read_vins_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到VINS轨迹文件: {path}")

    df = pd.read_csv(path, header=None)
    if df.shape[1] < 4:
        raise ValueError("VINS CSV至少需要4列：timestamp、x、y、z")

    df = df.copy()
    df.columns = ["timestamp", "x", "y", "z"] + [
        f"c{i}" for i in range(df.shape[1] - 4)
    ]

    for column in ["timestamp", "x", "y", "z"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    xyz = df[["x", "y", "z"]].to_numpy(dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("VINS轨迹中存在NaN或无穷位置")

    return df.reset_index(drop=True)


def read_stop_segments(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到停顿段CSV: {path}")

    df = pd.read_csv(path)
    required_columns = {
        "segment_id",
        "start_idx",
        "end_idx",
        "center_idx",
        "duration_s",
        "mean_x",
        "mean_y",
        "mean_z",
    }
    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise ValueError(f"停顿段CSV缺少列: {missing}")

    if df["segment_id"].duplicated().any():
        repeated = df.loc[
            df["segment_id"].duplicated(keep=False),
            "segment_id",
        ].tolist()
        raise ValueError(f"停顿段CSV存在重复segment_id: {repeated}")

    numeric_columns = [
        "segment_id",
        "start_idx",
        "end_idx",
        "center_idx",
        "duration_s",
        "mean_x",
        "mean_y",
        "mean_z",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    positions = df[["mean_x", "mean_y", "mean_z"]].to_numpy(dtype=float)
    if not np.isfinite(positions).all():
        raise ValueError("停顿段平均坐标中存在NaN或无穷值")

    return df.sort_values("segment_id").reset_index(drop=True)


def stop_xy_by_ids(stop_df: pd.DataFrame, stop_ids: np.ndarray) -> np.ndarray:
    stop_ids = np.asarray(stop_ids, dtype=int)
    if stop_ids.ndim != 1:
        raise ValueError("停顿段ID必须是一维数组")
    if len(np.unique(stop_ids)) != len(stop_ids):
        raise ValueError("停顿段ID中存在重复值")

    lookup = stop_df.set_index("segment_id")
    missing = [int(value) for value in stop_ids if value not in lookup.index]
    if missing:
        raise ValueError(f"停顿段CSV中找不到这些segment_id: {missing}")

    return lookup.loc[stop_ids, ["mean_x", "mean_y"]].to_numpy(dtype=float)


# =========================
# 3. 二维变换
# =========================

def rotation_matrix(angle_rad: float) -> np.ndarray:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return np.array(
        [[cosine, -sine], [sine, cosine]],
        dtype=float,
    )


def apply_transform(
    points: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    return (scale * (rotation @ points.T)).T + translation


def preview_transform(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    target_direction_deg: float,
    preview_origin_xy: np.ndarray,
):
    direction = end_xy - start_xy
    direction_norm = np.linalg.norm(direction)
    if direction_norm < 1e-12:
        raise ValueError("预览直线的两个停顿段位置重合，无法确定旋转")

    source_angle = math.atan2(direction[1], direction[0])
    target_angle = math.radians(target_direction_deg)
    applied_angle = target_angle - source_angle
    rotation = rotation_matrix(applied_angle)
    scale = 1.0
    translation = np.asarray(preview_origin_xy, dtype=float) - rotation @ start_xy
    return scale, rotation, translation, source_angle, applied_angle


def umeyama_2d(
    source: np.ndarray,
    destination: np.ndarray,
    with_scale: bool,
):
    source = np.asarray(source, dtype=float)
    destination = np.asarray(destination, dtype=float)

    if source.shape != destination.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source和destination必须是形状相同的Nx2数组")
    if len(source) < 2:
        raise ValueError("二维变换至少需要两个不同控制点")

    source_mean = source.mean(axis=0)
    destination_mean = destination.mean(axis=0)
    source_centered = source - source_mean
    destination_centered = destination - destination_mean

    source_variance = np.mean(np.sum(source_centered ** 2, axis=1))
    if source_variance < 1e-12:
        raise ValueError("轨迹控制点退化，无法估计二维变换")

    covariance = destination_centered.T @ source_centered / len(source)
    matrix_u, singular_values, matrix_v_transpose = np.linalg.svd(covariance)

    reflection_guard = np.eye(2)
    if np.linalg.det(matrix_u) * np.linalg.det(matrix_v_transpose) < 0.0:
        reflection_guard[-1, -1] = -1.0

    rotation = matrix_u @ reflection_guard @ matrix_v_transpose

    if with_scale:
        scale = (
            np.trace(np.diag(singular_values) @ reflection_guard)
            / source_variance
        )
    else:
        scale = 1.0

    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"估计得到无效尺度: {scale}")

    translation = destination_mean - scale * (rotation @ source_mean)
    return float(scale), rotation, translation


def inverse_map_point_to_vins(
    map_points: np.ndarray,
    scale: float,
    rotation_map_from_vins: np.ndarray,
    translation_map_from_vins: np.ndarray,
) -> np.ndarray:
    """由p_map=s*R*p_vins+t计算p_vins。"""
    return (
        rotation_map_from_vins.T
        @ ((map_points - translation_map_from_vins).T / scale)
    ).T


# =========================
# 4. preview模式
# =========================

def run_preview(vins_df: pd.DataFrame, stop_df: pd.DataFrame):
    PREVIEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    preview_ids = np.array(
        [PREVIEW_LINE_START_STOP_ID, PREVIEW_LINE_END_STOP_ID],
        dtype=int,
    )
    preview_line = stop_xy_by_ids(stop_df, preview_ids)

    scale, rotation, translation, source_angle, applied_angle = preview_transform(
        start_xy=preview_line[0],
        end_xy=preview_line[1],
        target_direction_deg=PREVIEW_TARGET_DIRECTION_DEG,
        preview_origin_xy=PREVIEW_ORIGIN_XY,
    )

    trajectory_xy = vins_df[["x", "y"]].to_numpy(dtype=float)
    all_stop_xy = stop_df[["mean_x", "mean_y"]].to_numpy(dtype=float)
    rotated_trajectory = apply_transform(
        trajectory_xy,
        scale,
        rotation,
        translation,
    )
    rotated_stops = apply_transform(
        all_stop_xy,
        scale,
        rotation,
        translation,
    )

    trajectory_output = vins_df.copy()
    trajectory_output["x_preview"] = rotated_trajectory[:, 0]
    trajectory_output["y_preview"] = rotated_trajectory[:, 1]
    trajectory_output["z_relative"] = (
        vins_df["z"].to_numpy(dtype=float)
        - float(vins_df.loc[0, "z"])
    )
    trajectory_output.to_csv(PREVIEW_CSV, index=False)

    stops_output = stop_df.copy()
    stops_output["x_preview"] = rotated_stops[:, 0]
    stops_output["y_preview"] = rotated_stops[:, 1]
    stops_output.to_csv(PREVIEW_STOPS_CSV, index=False)

    transform_data = {
        "mode": "preview",
        "meaning": "diagnostic rotation only; not a verified map alignment",
        "start_stop_id": int(PREVIEW_LINE_START_STOP_ID),
        "end_stop_id": int(PREVIEW_LINE_END_STOP_ID),
        "target_direction_deg": float(PREVIEW_TARGET_DIRECTION_DEG),
        "source_direction_deg": float(math.degrees(source_angle)),
        "applied_rotation_deg": float(math.degrees(applied_angle)),
        "scale": float(scale),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
    }
    PREVIEW_TRANSFORM_JSON.write_text(
        json.dumps(transform_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figure, axis = plt.subplots(figsize=(12, 8))
    axis.plot(
        rotated_trajectory[:, 0],
        rotated_trajectory[:, 1],
        color="green",
        linewidth=1.4,
        label="Rotated VINS trajectory",
    )
    axis.scatter(
        rotated_stops[:, 0],
        rotated_stops[:, 1],
        color="blue",
        s=35,
        zorder=3,
        label="Detected stop means",
    )

    for row, point in zip(stop_df.itertuples(index=False), rotated_stops):
        label = f"S{int(row.segment_id)}"
        if hasattr(row, "center_time_from_trajectory_s"):
            label += f"\n{float(row.center_time_from_trajectory_s):.1f}s"
        axis.annotate(
            label,
            xy=(point[0], point[1]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color="blue",
        )

    axis.scatter(
        rotated_trajectory[0, 0],
        rotated_trajectory[0, 1],
        marker="*",
        color="black",
        s=100,
        zorder=4,
        label="Trajectory start",
    )
    axis.scatter(
        rotated_trajectory[-1, 0],
        rotated_trajectory[-1, 1],
        marker="X",
        color="red",
        s=70,
        zorder=4,
        label="Trajectory end",
    )

    axis.set_xlabel("Preview X / VINS m")
    axis.set_ylabel("Preview Y / VINS m")
    axis.set_title(
        "Rotated trajectory for stop-to-video matching\n"
        "No map control points and no scale fitting"
    )
    axis.axis("equal")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    figure.tight_layout()
    figure.savefig(PREVIEW_FIG, dpi=300)

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(figure)

    print("===== preview模式完成 =====")
    print(
        "用于转正的停顿段: "
        f"S{PREVIEW_LINE_START_STOP_ID} -> S{PREVIEW_LINE_END_STOP_ID}"
    )
    print(f"原方向角: {math.degrees(source_angle):.6f} deg")
    print(f"应用旋转角: {math.degrees(applied_angle):.6f} deg")
    print("scale固定为1.0")
    print("R =")
    print(rotation)
    print("t =")
    print(translation)
    print(f"\n转正轨迹CSV: {PREVIEW_CSV}")
    print(f"转正停顿段CSV: {PREVIEW_STOPS_CSV}")
    print(f"停顿编号图: {PREVIEW_FIG}")
    print(f"预览变换记录: {PREVIEW_TRANSFORM_JSON}")
    print("\n注意：这套预览变换没有使用已核实地图点，不能用于UWB。")


# =========================
# 5. align模式
# =========================

def control_point_errors(aligned: np.ndarray, reference: np.ndarray):
    errors = np.linalg.norm(aligned - reference, axis=1)
    return {
        "errors": errors,
        "mae": float(np.mean(errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "max": float(np.max(errors)),
    }


def validate_alignment_configuration():
    if ALIGNMENT_STOP_IDS.ndim != 1:
        raise ValueError("ALIGNMENT_STOP_IDS必须是一维数组")
    if MAP_POINTS.ndim != 2 or MAP_POINTS.shape[1] != 2:
        raise ValueError("MAP_POINTS必须是Nx2数组")
    if len(ALIGNMENT_STOP_IDS) != len(MAP_POINTS):
        raise ValueError("ALIGNMENT_STOP_IDS和MAP_POINTS数量必须一致")
    if len(ALIGNMENT_STOP_IDS) < 2:
        raise ValueError(
            "align模式尚未配置：请根据视频填写至少两个准确停顿段及其地图坐标"
        )
    if len(np.unique(ALIGNMENT_STOP_IDS)) != len(ALIGNMENT_STOP_IDS):
        raise ValueError("ALIGNMENT_STOP_IDS中存在重复ID")
    if not np.isfinite(MAP_POINTS).all():
        raise ValueError("MAP_POINTS中存在NaN或无穷值")


def run_alignment(vins_df: pd.DataFrame, stop_df: pd.DataFrame):
    validate_alignment_configuration()
    ALIGN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trajectory_control = stop_xy_by_ids(stop_df, ALIGNMENT_STOP_IDS)
    scale, rotation, translation = umeyama_2d(
        trajectory_control,
        MAP_POINTS,
        with_scale=WITH_SCALE,
    )

    trajectory_xy = vins_df[["x", "y"]].to_numpy(dtype=float)
    all_stop_xy = stop_df[["mean_x", "mean_y"]].to_numpy(dtype=float)

    aligned_trajectory = apply_transform(
        trajectory_xy,
        scale,
        rotation,
        translation,
    )
    aligned_all_stops = apply_transform(
        all_stop_xy,
        scale,
        rotation,
        translation,
    )
    aligned_control = apply_transform(
        trajectory_control,
        scale,
        rotation,
        translation,
    )

    statistics = control_point_errors(aligned_control, MAP_POINTS)
    angle_deg = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))

    trajectory_output = vins_df.copy()
    trajectory_output["x_aligned"] = aligned_trajectory[:, 0]
    trajectory_output["y_aligned"] = aligned_trajectory[:, 1]
    trajectory_output["z_relative_unscaled"] = (
        vins_df["z"].to_numpy(dtype=float)
        - float(vins_df.loc[0, "z"])
    )
    trajectory_output.to_csv(ALIGNED_CSV, index=False)

    stops_output = stop_df.copy()
    stops_output["x_aligned"] = aligned_all_stops[:, 0]
    stops_output["y_aligned"] = aligned_all_stops[:, 1]
    stops_output["used_for_alignment"] = stops_output["segment_id"].isin(
        ALIGNMENT_STOP_IDS
    )
    stops_output.to_csv(ALIGNED_STOPS_CSV, index=False)

    transform_data = {
        "mode": "align",
        "equation": "p_map = scale * rotation_map_from_vins * p_vins + translation_map_from_vins",
        "with_scale": bool(WITH_SCALE),
        "scale": float(scale),
        "rotation_map_from_vins": rotation.tolist(),
        "translation_map_from_vins": translation.tolist(),
        "rotation_angle_deg": float(angle_deg),
        "alignment_stop_ids": [int(value) for value in ALIGNMENT_STOP_IDS],
        "map_points": MAP_POINTS.tolist(),
        "control_errors_m": statistics["errors"].tolist(),
        "control_mae_m": statistics["mae"],
        "control_rmse_m": statistics["rmse"],
        "control_max_m": statistics["max"],
    }
    ALIGNMENT_TRANSFORM_JSON.write_text(
        json.dumps(transform_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "===== 已确认控制点的二维对齐 =====",
        f"with_scale = {WITH_SCALE}",
        f"scale = {scale:.12f}",
        f"rotation_angle_deg = {angle_deg:.12f}",
        "R =",
        np.array2string(rotation, precision=12),
        "t =",
        np.array2string(translation, precision=12),
        "",
        "===== 控制点对应和残差 =====",
    ]

    for index, stop_id in enumerate(ALIGNMENT_STOP_IDS):
        report_lines.append(
            f"S{int(stop_id)} -> "
            f"map={MAP_POINTS[index].tolist()}, "
            f"aligned={aligned_control[index].tolist()}, "
            f"error={statistics['errors'][index]:.6f} m"
        )

    report_lines.extend([
        "",
        f"MAE = {statistics['mae']:.6f} m",
        f"RMSE = {statistics['rmse']:.6f} m",
        f"MAX = {statistics['max']:.6f} m",
    ])
    report = "\n".join(report_lines)
    ALIGNMENT_REPORT.write_text(report + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(12, 8))
    axis.plot(
        aligned_trajectory[:, 0],
        aligned_trajectory[:, 1],
        color="green",
        linewidth=1.4,
        label="Aligned VINS trajectory",
    )

    for segment_index, (point_a, point_b) in enumerate(REFERENCE_ROUTE_SEGMENTS):
        axis.plot(
            [point_a[0], point_b[0]],
            [point_a[1], point_b[1]],
            color="orange",
            linestyle="--",
            linewidth=2.0,
            label="Reference route" if segment_index == 0 else None,
        )

    axis.scatter(
        MAP_POINTS[:, 0],
        MAP_POINTS[:, 1],
        color="red",
        s=55,
        zorder=4,
        label="Confirmed map control points",
    )
    axis.scatter(
        aligned_control[:, 0],
        aligned_control[:, 1],
        color="blue",
        s=38,
        zorder=4,
        label="Aligned stop means",
    )

    for index, stop_id in enumerate(ALIGNMENT_STOP_IDS):
        map_point = MAP_POINTS[index]
        aligned_point = aligned_control[index]
        axis.annotate(
            f"S{int(stop_id)}",
            xy=(aligned_point[0], aligned_point[1]),
            xytext=(5, 5),
            textcoords="offset points",
            color="blue",
        )
        axis.plot(
            [map_point[0], aligned_point[0]],
            [map_point[1], aligned_point[1]],
            color="black",
            linestyle="--",
            linewidth=0.8,
        )

    axis.set_xlabel("Map X / m")
    axis.set_ylabel("Map Y / m")
    axis.set_title("Trajectory aligned with confirmed stop-to-map correspondences")
    axis.axis("equal")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    figure.tight_layout()
    figure.savefig(ALIGNED_FIG, dpi=300)

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(figure)

    print(report)
    print(f"\n对齐轨迹CSV: {ALIGNED_CSV}")
    print(f"对齐停顿段CSV: {ALIGNED_STOPS_CSV}")
    print(f"对齐图: {ALIGNED_FIG}")
    print(f"变换参数: {ALIGNMENT_TRANSFORM_JSON}")
    print(f"报告: {ALIGNMENT_REPORT}")

    if WITH_SCALE:
        print("\n当前结果包含尺度拟合，只用于明确声明Sim(2)对齐的评价。")
        print("不能直接把该尺度用于UWB米制测距模型。")
    else:
        print("\n当前结果为SE(2)刚体对齐：scale固定为1。")


def main():
    vins_df = read_vins_csv(VINS_CSV)
    stop_df = read_stop_segments(STOP_SEGMENTS_CSV)

    if MODE == "preview":
        run_preview(vins_df, stop_df)
    elif MODE == "align":
        run_alignment(vins_df, stop_df)
    else:
        raise ValueError("MODE只允许设置为'preview'或'align'")


if __name__ == "__main__":
    main()
