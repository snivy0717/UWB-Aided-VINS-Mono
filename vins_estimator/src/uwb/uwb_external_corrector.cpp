#include "uwb_external_corrector.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>
#include <Eigen/LU>
#include <ceres/ceres.h>

namespace
{
bool finitePositive(double value) { return std::isfinite(value) && value > 0.0; }

struct RangeResidual
{
    RangeResidual(const Eigen::Vector2d &body, const Eigen::Vector3d &lever,
                  const Eigen::Vector3d &anchor, double tag_height,
                  double measured, double sigma)
        : body_(body), lever_(lever), anchor_(anchor), tag_height_(tag_height),
          measured_(measured), sigma_(sigma) {}
    template <typename T> bool operator()(const T *const delta, T *residual) const
    {
        const T dx = T(body_.x() + lever_.x() - anchor_.x()) + delta[0];
        const T dy = T(body_.y() + lever_.y() - anchor_.y()) + delta[1];
        const T dz = T(tag_height_ - anchor_.z());
        residual[0] = (ceres::sqrt(dx * dx + dy * dy + dz * dz) - T(measured_)) / T(sigma_);
        return true;
    }
    Eigen::Vector2d body_; Eigen::Vector3d lever_, anchor_;
    double tag_height_, measured_, sigma_;
};

struct PriorResidual
{
    PriorResidual(double x, double y) : x_(x), y_(y) {}
    template <typename T> bool operator()(const T *const delta, T *residual) const
    { residual[0] = delta[0] / T(x_); residual[1] = delta[1] / T(y_); return true; }
    double x_, y_;
};

struct SmoothResidual
{
    SmoothResidual(double x, double y) : x_(x), y_(y) {}
    template <typename T> bool operator()(const T *const current, const T *const previous,
                                          T *residual) const
    {
        residual[0] = (current[0] - previous[0]) / T(x_);
        residual[1] = (current[1] - previous[1]) / T(y_);
        return true;
    }
    double x_, y_;
};
}

constexpr double UwbPreviewRateLimiter::kValidatedRateLimitMps;
constexpr double UwbPreviewRateLimiter::kContinuityGapS;

UwbPreviewRateLimiter::UwbPreviewRateLimiter(
    bool enabled, double max_rate_mps, double continuity_gap_s)
    : enabled_(enabled), max_rate_mps_(max_rate_mps),
      continuity_gap_s_(continuity_gap_s) {}

void UwbPreviewRateLimiter::reset()
{
    has_previous_timestamp_ = false;
    previous_timestamp_ns_ = 0;
    has_generation_ = false;
    generation_ = 0;
    published_delta_p_vins_.setZero();
}

UwbPreviewRateLimitOutput UwbPreviewRateLimiter::update(
    uint64_t target_timestamp_ns, uint64_t generation, bool transform_usable,
    bool accepted, const Eigen::Vector2d &accepted_delta_p_vins)
{
    UwbPreviewRateLimitOutput output;
    if (!enabled_)
    {
        output.published_delta_p_vins = accepted ? accepted_delta_p_vins
                                                  : Eigen::Vector2d::Zero();
        output.state = accepted ? "disabled_accepted_passthrough"
                                : "disabled_rejected_zero";
        return output;
    }
    if (!finitePositive(max_rate_mps_) || !finitePositive(continuity_gap_s_) ||
        target_timestamp_ns == 0 || (accepted && !accepted_delta_p_vins.allFinite()))
    {
        reset();
        output.state = "invalid_rate_limit_input";
        return output;
    }
    if (!transform_usable)
    {
        reset();
        output.state = "cleared_invalid_transform";
        return output;
    }

    bool segment_start = !has_previous_timestamp_ || !has_generation_ ||
                         generation != generation_;
    double dt_s = 0.0;
    if (!segment_start)
    {
        if (target_timestamp_ns <= previous_timestamp_ns_)
            segment_start = true;
        else
        {
            dt_s = static_cast<double>(target_timestamp_ns - previous_timestamp_ns_) * 1e-9;
            if (!std::isfinite(dt_s) || dt_s > continuity_gap_s_)
                segment_start = true;
        }
    }
    if (segment_start)
        published_delta_p_vins_.setZero();

    generation_ = generation;
    has_generation_ = true;
    previous_timestamp_ns_ = target_timestamp_ns;
    has_previous_timestamp_ = true;

    if (!accepted)
    {
        published_delta_p_vins_.setZero();
        output.state = "rejected_immediate_zero";
        return output;
    }

    if (segment_start)
    {
        published_delta_p_vins_ = accepted_delta_p_vins;
        output.state = "accepted_segment_start_passthrough";
    }
    else
    {
        const Eigen::Vector2d difference = accepted_delta_p_vins - published_delta_p_vins_;
        const double distance = difference.norm();
        const double maximum_change = max_rate_mps_ * dt_s;
        if (distance > maximum_change && distance > 0.0)
        {
            published_delta_p_vins_ += difference * (maximum_change / distance);
            output.rate_limited = true;
            output.state = "accepted_rate_limited";
        }
        else
        {
            published_delta_p_vins_ = accepted_delta_p_vins;
            output.state = "accepted_unlimited";
        }
    }
    output.published_delta_p_vins = published_delta_p_vins_;
    output.distance_to_accepted_solution_m =
        (published_delta_p_vins_ - accepted_delta_p_vins).norm();
    return output;
}

bool UwbMapTransform::isUsable() const
{
    return valid && frozen && finitePositive(scale) && std::isfinite(yaw_rad) &&
           translation.allFinite();
}

bool UwbCorrectorConfig::isValid() const
{
    return finitePositive(range_sigma_m) && finitePositive(prior_sigma_x_m) &&
           finitePositive(prior_sigma_y_m) && finitePositive(smooth_sigma_x_m) &&
           finitePositive(smooth_sigma_y_m) && finitePositive(huber_delta_m) &&
           finitePositive(max_abs_dp_m) && finitePositive(max_adjacent_dp_change_m) &&
           std::isfinite(tag_height_m) && finitePositive(max_age_s);
}

UwbExternalCorrector::UwbExternalCorrector(
    const std::map<uint32_t, Eigen::Vector3d> &anchors,
    const Eigen::Vector3d &lever, const UwbCorrectorConfig &config)
    : anchors_(anchors), p_uwb_in_body_(lever), config_(config) {}

Eigen::Vector2d UwbExternalCorrector::mapVinsPoint(
    const Eigen::Vector2d &point, const UwbMapTransform &transform)
{
    Eigen::Matrix2d rotation;
    rotation << std::cos(transform.yaw_rad), -std::sin(transform.yaw_rad),
                std::sin(transform.yaw_rad), std::cos(transform.yaw_rad);
    return transform.scale * rotation * point + transform.translation;
}

Eigen::Vector2d UwbExternalCorrector::mapDeltaToVins(
    const Eigen::Vector2d &delta, const UwbMapTransform &transform)
{
    Eigen::Matrix2d rotation;
    rotation << std::cos(transform.yaw_rad), -std::sin(transform.yaw_rad),
                std::sin(transform.yaw_rad), std::cos(transform.yaw_rad);
    return rotation.transpose() * delta / transform.scale;
}

Eigen::Vector3d UwbExternalCorrector::leverInMap(
    const Eigen::Quaterniond &orientation, const Eigen::Vector3d &lever, double yaw)
{
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    rotation.topLeftCorner<2, 2>() << std::cos(yaw), -std::sin(yaw),
                                        std::sin(yaw), std::cos(yaw);
    return rotation * (orientation * lever);
}

bool UwbExternalCorrector::cubicInterpolate(
    const std::array<double, 4> &times, const std::array<double, 4> &ranges,
    double target, double *aligned)
{
    if (!aligned || !std::isfinite(target)) return false;
    Eigen::Matrix4d matrix; Eigen::Vector4d values;
    for (size_t i = 0; i < 4; ++i)
    {
        if (!std::isfinite(times[i]) || !finitePositive(ranges[i]) ||
            (i && !(times[i] > times[i - 1]))) return false;
        const double t = times[i] - times[0];
        matrix.row(i) << t * t * t, t * t, t, 1.0;
        values[i] = ranges[i];
    }
    Eigen::FullPivLU<Eigen::Matrix4d> lu(matrix);
    if (!lu.isInvertible()) return false;
    const Eigen::Vector4d coefficients = lu.solve(values);
    const double t = target - times[0];
    *aligned = ((coefficients[0] * t + coefficients[1]) * t + coefficients[2]) * t + coefficients[3];
    return finitePositive(*aligned);
}

bool UwbExternalCorrector::causalCubicInterpolate(
    const std::array<double, 4> &times, const std::array<double, 4> &ranges,
    double target, double max_age, double *aligned)
{
    if (!finitePositive(max_age) || !std::isfinite(target)) return false;
    for (double source : times)
        if (!std::isfinite(source) || source > target) return false;
    const double age = target - times.back();
    return std::isfinite(age) && age >= 0.0 && age <= max_age &&
           cubicInterpolate(times, ranges, target, aligned);
}

UwbTimeAlignmentMode UwbExternalCorrector::parseTimeAlignmentMode(
    const std::string &mode)
{
    if (mode == "latest_past") return UwbTimeAlignmentMode::LATEST_PAST;
    if (mode == "cubic_past_4") return UwbTimeAlignmentMode::CUBIC_PAST_4;
    return UwbTimeAlignmentMode::INVALID;
}

const char *UwbExternalCorrector::timeAlignmentModeName(UwbTimeAlignmentMode mode)
{
    switch (mode)
    {
    case UwbTimeAlignmentMode::LATEST_PAST: return "latest_past";
    case UwbTimeAlignmentMode::CUBIC_PAST_4: return "cubic_past_4";
    default: return "invalid";
    }
}

bool UwbExternalCorrector::alignResponderHistory(
    const std::deque<vins_estimator::UWBRangeConstPtr> &history,
    const ros::Time &target_stamp, double max_age_s,
    UwbTimeAlignmentMode mode, UwbAlignedMeasurement *aligned,
    std::string *reason, uint64_t *cubic_call_count)
{
    if (!aligned || !finitePositive(max_age_s) || target_stamp.isZero() ||
        mode == UwbTimeAlignmentMode::INVALID)
    {
        if (reason) *reason = "invalid_alignment_input";
        return false;
    }
    std::vector<vins_estimator::UWBRangeConstPtr> past;
    for (const auto &measurement : history)
        if (measurement && measurement->header.stamp <= target_stamp)
            past.push_back(measurement);
    std::stable_sort(past.begin(), past.end(), [](const auto &lhs, const auto &rhs)
                     { return lhs->header.stamp < rhs->header.stamp; });
    if (past.empty())
    {
        if (reason) *reason = "no_past_measurement";
        return false;
    }
    const auto &latest = past.back();
    if (latest->range_status != 0 || !finitePositive(latest->precision_range_m))
    {
        if (reason) *reason = "invalid_latest_measurement";
        return false;
    }
    const ros::Duration age = target_stamp - latest->header.stamp;
    const double age_s = age.toSec();
    if (!std::isfinite(age_s) || age_s < 0.0)
    {
        if (reason) *reason = "invalid_source_age";
        return false;
    }
    const int64_t max_age_ns = static_cast<int64_t>(std::llround(max_age_s * 1e9));
    if (age.toNSec() > max_age_ns)
    {
        if (reason) *reason = "stale_measurement";
        return false;
    }

    *aligned = UwbAlignedMeasurement();
    aligned->responder_id = latest->responder_id;
    aligned->target_stamp = target_stamp;
    aligned->source_stamp = latest->header.stamp;
    aligned->age_s = age_s;
    aligned->source = latest;
    aligned->time_alignment_mode = timeAlignmentModeName(mode);
    if (mode == UwbTimeAlignmentMode::LATEST_PAST)
    {
        aligned->aligned_range_m = latest->precision_range_m;
        aligned->has_interpolation_history = false;
        if (reason) *reason = "accepted_latest_past";
        return true;
    }

    if (past.size() < 4)
    {
        if (reason) *reason = "history_less_than_four";
        return false;
    }
    past.erase(past.begin(), past.end() - 4);
    std::array<double, 4> times, ranges;
    for (size_t i = 0; i < 4; ++i)
    {
        if (!past[i] || past[i]->responder_id != latest->responder_id ||
            past[i]->range_status != 0 || !finitePositive(past[i]->precision_range_m))
        {
            if (reason) *reason = "invalid_cubic_history";
            return false;
        }
        times[i] = past[i]->header.stamp.toSec();
        ranges[i] = past[i]->precision_range_m;
        aligned->interpolation_source_stamps[i] = past[i]->header.stamp;
        aligned->interpolation_source_ranges_m[i] = ranges[i];
    }
    if (cubic_call_count) ++(*cubic_call_count);
    if (!causalCubicInterpolate(times, ranges, target_stamp.toSec(), max_age_s,
                                &aligned->aligned_range_m))
    {
        if (reason) *reason = "cubic_alignment_failed";
        return false;
    }
    aligned->has_interpolation_history = true;
    if (reason) *reason = "accepted_cubic_past_4";
    return true;
}

bool UwbExternalCorrector::passesCorrectionSafety(
    const Eigen::Vector2d &current, const Eigen::Vector2d &previous,
    const UwbCorrectorConfig &config)
{
    return current.allFinite() && previous.allFinite() && config.isValid() &&
           current.norm() <= config.max_abs_dp_m &&
           (current - previous).norm() <= config.max_adjacent_dp_change_m;
}

void UwbExternalCorrector::clearWindow()
{
    correction_window_.clear(); last_inserted_header_stamp_ = ros::Time();
    std::lock_guard<std::mutex> lock(statistics_mutex_); statistics_.window_size = 0;
}

bool UwbExternalCorrector::updateMapTransform(const UwbMapTransform &incoming,
                                              std::string *reason)
{
    if (!incoming.isUsable())
    { if (reason) *reason = "invalid_or_unfrozen_transform"; invalidateMapTransform(incoming.generation); return false; }
    if (transform_.isUsable() && incoming.generation == transform_.generation)
    {
        const bool same = std::abs(incoming.scale - transform_.scale) <= 1e-12 &&
            std::abs(incoming.yaw_rad - transform_.yaw_rad) <= 1e-12 &&
            (incoming.translation - transform_.translation).norm() <= 1e-12 &&
            incoming.freeze_timestamp_ns == transform_.freeze_timestamp_ns;
        if (!same) { if (reason) *reason = "same_generation_transform_changed"; return false; }
        if (reason) *reason = "duplicate_identical_transform";
        return true;
    }
    clearWindow(); transform_ = incoming;
    if (reason) *reason = "accepted_frozen_transform";
    return true;
}

void UwbExternalCorrector::invalidateMapTransform(uint64_t generation)
{ transform_ = UwbMapTransform(); transform_.generation = generation; clearWindow(); }
bool UwbExternalCorrector::hasUsableMapTransform() const { return transform_.isUsable(); }
uint64_t UwbExternalCorrector::generation() const { return transform_.generation; }

void UwbExternalCorrector::increment(uint64_t Statistics::*counter)
{ std::lock_guard<std::mutex> lock(statistics_mutex_); statistics_.*counter += 1; }

bool UwbExternalCorrector::buildElement(const UwbExternalCorrectionInput &input,
                                        WindowElement *element, std::string *reason) const
{
    if (!transform_.isUsable()) { if (reason) *reason = "transform_not_frozen"; return false; }
    if (!config_.isValid() || !element || !input.vio_position.allFinite() ||
        !input.vio_velocity.allFinite() || !input.vio_orientation.coeffs().allFinite() ||
        std::abs(input.vio_orientation.norm() - 1.0) > 1e-3 ||
        input.image_header.stamp != input.target_stamp ||
        input.selected_measurements.target_stamp != input.target_stamp)
    { if (reason) *reason = "invalid_input"; return false; }
    std::set<uint32_t> ids;
    for (size_t i = 0; i < 3; ++i)
    {
        const auto &measurement = input.selected_measurements.measurements[i];
        const auto anchor = anchors_.find(measurement.responder_id);
        if (!measurement.source || anchor == anchors_.end() || !anchor->second.allFinite() ||
            !finitePositive(measurement.aligned_range_m) || measurement.source_stamp > input.target_stamp ||
            !std::isfinite(measurement.age_s) || measurement.age_s < 0.0 ||
            measurement.age_s > config_.max_age_s ||
            !ids.insert(measurement.responder_id).second)
        { if (reason) *reason = "invalid_measurement_set"; return false; }
        if (measurement.time_alignment_mode == "latest_past")
        {
            if (measurement.has_interpolation_history ||
                measurement.source_stamp != measurement.source->header.stamp ||
                measurement.responder_id != measurement.source->responder_id ||
                measurement.source->range_status != 0 ||
                measurement.aligned_range_m != measurement.source->precision_range_m)
            { if (reason) *reason = "invalid_latest_past_source"; return false; }
        }
        else if (measurement.time_alignment_mode == "cubic_past_4" &&
                 measurement.has_interpolation_history)
        {
            for (size_t history_index = 0; history_index < 4; ++history_index)
            {
                const ros::Time history_stamp =
                    measurement.interpolation_source_stamps[history_index];
                if (history_stamp > input.target_stamp ||
                    !finitePositive(measurement.interpolation_source_ranges_m[history_index]) ||
                    (history_index && !(history_stamp >
                        measurement.interpolation_source_stamps[history_index - 1])))
                { if (reason) *reason = "invalid_interpolation_history"; return false; }
            }
            if (measurement.interpolation_source_stamps.back() != measurement.source_stamp)
            { if (reason) *reason = "latest_interpolation_source_mismatch"; return false; }
        }
        else
        { if (reason) *reason = "invalid_time_alignment_mode"; return false; }
        element->anchors[i] = anchor->second;
    }
    element->image_header = input.image_header; element->target_stamp = input.target_stamp;
    element->generation = transform_.generation; element->vio_position = input.vio_position;
    element->vio_orientation = input.vio_orientation; element->vio_velocity = input.vio_velocity;
    element->body_map_xy = mapVinsPoint(input.vio_position.head<2>(), transform_);
    element->lever_map = leverInMap(input.vio_orientation, p_uwb_in_body_, transform_.yaw_rad);
    element->selected_measurements = input.selected_measurements; element->delta_p_map.setZero();
    return true;
}

std::array<double, 3> UwbExternalCorrector::predictedRanges(
    const WindowElement &element, const Eigen::Vector2d &delta) const
{
    std::array<double, 3> result;
    const Eigen::Vector2d xy = element.body_map_xy + element.lever_map.head<2>() + delta;
    for (size_t i = 0; i < 3; ++i)
    {
        const double dz = config_.tag_height_m - element.anchors[i].z();
        result[i] = std::sqrt((xy - element.anchors[i].head<2>()).squaredNorm() + dz * dz);
    }
    return result;
}

bool UwbExternalCorrector::solve(UwbExternalCorrectionOutput *output)
{
    if (!output || correction_window_.size() != kCorrectionWindowSize) return false;
    std::vector<Eigen::Vector2d> backup;
    for (const auto &element : correction_window_) backup.push_back(element.delta_p_map);
    ceres::Problem problem;
    for (size_t i = 0; i < correction_window_.size(); ++i)
    {
        auto &element = correction_window_[i];
        problem.AddParameterBlock(element.delta_p_map.data(), 2);
        for (size_t j = 0; j < 3; ++j)
        {
            auto *cost = new ceres::AutoDiffCostFunction<RangeResidual, 1, 2>(new RangeResidual(
                element.body_map_xy, element.lever_map, element.anchors[j], config_.tag_height_m,
                element.selected_measurements.measurements[j].aligned_range_m, config_.range_sigma_m));
            problem.AddResidualBlock(cost, new ceres::HuberLoss(config_.huber_delta_m),
                                     element.delta_p_map.data());
        }
        auto *prior = new ceres::AutoDiffCostFunction<PriorResidual, 2, 2>(
            new PriorResidual(config_.prior_sigma_x_m, config_.prior_sigma_y_m));
        problem.AddResidualBlock(prior, nullptr, element.delta_p_map.data());
        if (i)
        {
            auto *smooth = new ceres::AutoDiffCostFunction<SmoothResidual, 2, 2, 2>(
                new SmoothResidual(config_.smooth_sigma_x_m, config_.smooth_sigma_y_m));
            problem.AddResidualBlock(smooth, nullptr, element.delta_p_map.data(),
                                     correction_window_[i - 1].delta_p_map.data());
        }
    }
    ceres::Solver::Options options; options.linear_solver_type = ceres::DENSE_QR;
    ceres::Solver::Summary summary; ceres::Solve(options, &problem, &summary);
    output->initial_cost = summary.initial_cost; output->final_cost = summary.final_cost;
    output->ceres_termination_type = static_cast<int>(summary.termination_type);
    output->ceres_solution_usable = summary.IsSolutionUsable();
    output->ceres_brief_report = summary.BriefReport();
    if (!summary.IsSolutionUsable() || !std::isfinite(summary.initial_cost) ||
        !std::isfinite(summary.final_cost) || summary.final_cost > summary.initial_cost + 1e-12)
    {
        for (size_t i = 0; i < backup.size(); ++i) correction_window_[i].delta_p_map = backup[i];
        output->reason = "ceres_failure_or_cost_increase"; increment(&Statistics::ceres_failure); return false;
    }
    const auto &latest = correction_window_.back();
    if (!passesCorrectionSafety(latest.delta_p_map,
            correction_window_[correction_window_.size() - 2].delta_p_map, config_))
    {
        for (size_t i = 0; i < backup.size(); ++i) correction_window_[i].delta_p_map = backup[i];
        output->reason = "dp_safety_limit"; increment(&Statistics::safety_rejection); return false;
    }
    output->success = true; output->reason = "accepted_preview"; output->generation = latest.generation;
    output->map_scale = transform_.scale; output->map_yaw_rad = transform_.yaw_rad;
    output->map_translation = transform_.translation;
    output->delta_p_map = latest.delta_p_map;
    output->delta_p_vins = mapDeltaToVins(latest.delta_p_map, transform_);
    output->vio_position = latest.vio_position; output->corrected_position = latest.vio_position;
    output->corrected_position.head<2>() += output->delta_p_vins;
    output->vio_orientation = latest.vio_orientation; output->vio_velocity = latest.vio_velocity;
    output->image_header = latest.image_header; output->target_stamp = latest.target_stamp;
    output->predicted_ranges_before_m = predictedRanges(latest, Eigen::Vector2d::Zero());
    output->predicted_ranges_after_m = predictedRanges(latest, latest.delta_p_map);
    for (size_t i = 0; i < 3; ++i)
    {
        output->responder_ids[i] = latest.selected_measurements.measurements[i].responder_id;
        output->measured_ranges_m[i] = latest.selected_measurements.measurements[i].aligned_range_m;
        output->source_stamps[i] = latest.selected_measurements.measurements[i].source_stamp;
        output->source_ages_s[i] = latest.selected_measurements.measurements[i].age_s;
        output->interpolation_source_stamps[i] =
            latest.selected_measurements.measurements[i].interpolation_source_stamps;
        output->interpolation_source_ranges_m[i] =
            latest.selected_measurements.measurements[i].interpolation_source_ranges_m;
    }
    return output->delta_p_vins.allFinite();
}

bool UwbExternalCorrector::process(const UwbExternalCorrectionInput &input,
                                   UwbExternalCorrectionOutput *output)
{
    increment(&Statistics::requests); if (!output) return false; *output = UwbExternalCorrectionOutput();
    output->vio_position = input.vio_position; output->corrected_position = input.vio_position;
    output->vio_orientation = input.vio_orientation; output->vio_velocity = input.vio_velocity;
    output->image_header = input.image_header; output->target_stamp = input.target_stamp;
    output->generation = transform_.generation;
    output->map_scale = transform_.scale; output->map_yaw_rad = transform_.yaw_rad;
    output->map_translation = transform_.translation;
    for (size_t i = 0; i < 3; ++i)
    {
        const auto &measurement = input.selected_measurements.measurements[i];
        output->responder_ids[i] = measurement.responder_id;
        output->source_stamps[i] = measurement.source_stamp;
        output->source_ages_s[i] = measurement.age_s;
        output->measured_ranges_m[i] = measurement.aligned_range_m;
        output->interpolation_source_stamps[i] = measurement.interpolation_source_stamps;
        output->interpolation_source_ranges_m[i] = measurement.interpolation_source_ranges_m;
    }
    if (!transform_.isUsable()) { output->reason = "transform_not_frozen"; increment(&Statistics::invalid_transform); return false; }
    if (!last_inserted_header_stamp_.isZero() && input.image_header.stamp == last_inserted_header_stamp_)
    { output->reason = "duplicate_terminal_header"; increment(&Statistics::duplicate_state); return false; }
    WindowElement element;
    if (!buildElement(input, &element, &output->reason)) { increment(&Statistics::invalid_input); return false; }
    if (!correction_window_.empty() && correction_window_.back().generation != element.generation) clearWindow();
    if (correction_window_.size() == kCorrectionWindowSize) correction_window_.pop_front();
    correction_window_.push_back(element); last_inserted_header_stamp_ = input.image_header.stamp;
    output->state_inserted = true;
    { std::lock_guard<std::mutex> lock(statistics_mutex_); statistics_.window_size = correction_window_.size(); }
    if (correction_window_.size() < kCorrectionWindowSize)
    { output->reason = "insufficient_ten_state_window"; increment(&Statistics::insufficient_window); return false; }
    if (!solve(output)) return false;
    increment(&Statistics::successes); return true;
}

void UwbExternalCorrector::reset() { transform_ = UwbMapTransform(); clearWindow(); }

void UwbExternalCorrector::logFinalStatistics() const
{
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    printf("Final UWB online 2D corrector: requests=%llu successes=%llu duplicate_state=%llu invalid_transform=%llu invalid_input=%llu insufficient_window=%llu ceres_failure=%llu safety_rejection=%llu window=%zu generation=%llu transform_valid=%d\n",
           (unsigned long long)statistics_.requests, (unsigned long long)statistics_.successes,
           (unsigned long long)statistics_.duplicate_state, (unsigned long long)statistics_.invalid_transform,
           (unsigned long long)statistics_.invalid_input, (unsigned long long)statistics_.insufficient_window,
           (unsigned long long)statistics_.ceres_failure, (unsigned long long)statistics_.safety_rejection,
           statistics_.window_size, (unsigned long long)transform_.generation, transform_.isUsable() ? 1 : 0);
}
