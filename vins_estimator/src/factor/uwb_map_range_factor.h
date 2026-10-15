#pragma once

#include <ceres/ceres.h>
#include <Eigen/Geometry>

// One physical range; pose z is deliberately absent from the prediction.
struct UwbMapRangeResidual
{
    UwbMapRangeResidual(double scale, double yaw, const Eigen::Vector2d &translation,
                        const Eigen::Vector3d &lever_map, const Eigen::Vector3d &anchor_map,
                        double tag_height, double measured_range, double sigma)
        : scale_(scale), yaw_(yaw), translation_(translation), lever_map_(lever_map),
          anchor_map_(anchor_map), tag_height_(tag_height), measured_range_(measured_range),
          sigma_(sigma) {}

    template <typename T> bool operator()(const T *const pose, T *residual) const
    {
        const T c = ceres::cos(T(yaw_)), s = ceres::sin(T(yaw_));
        const T body_x = T(scale_) * (c * pose[0] - s * pose[1]) + T(translation_.x());
        const T body_y = T(scale_) * (s * pose[0] + c * pose[1]) + T(translation_.y());
        const T x = body_x + T(lever_map_.x() - anchor_map_.x());
        const T y = body_y + T(lever_map_.y() - anchor_map_.y());
        const T z = T(tag_height_ - anchor_map_.z());
        residual[0] = (ceres::sqrt(x * x + y * y + z * z) - T(measured_range_)) / T(sigma_);
        return true;
    }

    double scale_, yaw_;
    Eigen::Vector2d translation_;
    Eigen::Vector3d lever_map_, anchor_map_;
    double tag_height_, measured_range_, sigma_;
};

inline ceres::CostFunction *makeUwbMapRangeCost(
    double scale, double yaw, const Eigen::Vector2d &translation,
    const Eigen::Vector3d &lever_map, const Eigen::Vector3d &anchor_map,
    double tag_height, double measured_range, double sigma)
{
    return new ceres::AutoDiffCostFunction<UwbMapRangeResidual, 1, 7>(
        new UwbMapRangeResidual(scale, yaw, translation, lever_map, anchor_map,
                                tag_height, measured_range, sigma));
}
