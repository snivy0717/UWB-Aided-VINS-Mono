#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <Eigen/Dense>

struct UwbRawRangeObservation
{
    uint64_t target_timestamp_ns = 0;
    uint64_t source_timestamp_ns = 0;
    uint32_t responder_id = 0;
    double measured_range_m = 0.0;
    Eigen::Vector3d lever_map = Eigen::Vector3d::Zero();
};

struct UwbFrozenMapFrame
{
    uint64_t generation = 0;
    double scale = 0.0;
    double yaw_rad = 0.0;
    Eigen::Vector2d translation = Eigen::Vector2d::Zero();
    uint64_t freeze_timestamp_ns = 0;
};

class UwbRangeConstraintExperiment
{
  public:
    static bool keepSolvedGauge(bool enabled, bool factor_ever_used, bool frozen_frame_active,
                                const Eigen::Vector3d &solved_origin,
                                Eigen::Matrix3d &rotation, Eigen::Vector3d &origin)
    {
        if (!enabled || !factor_ever_used || !frozen_frame_active) return false;
        rotation.setIdentity();
        origin = solved_origin;
        return true;
    }
    static bool canCarrySecondNewestFactor(bool second_newest_dropped,
                                            bool coupled_prior_present)
    {
        return !second_newest_dropped || coupled_prior_present;
    }
    static int matchTarget(const uint64_t *state_timestamps, size_t state_count,
                           uint64_t target_timestamp)
    {
        int matched = -1;
        for (size_t i = 0; i < state_count; ++i)
            if (state_timestamps[i] == target_timestamp)
            {
                if (matched >= 0) return -1;
                matched = static_cast<int>(i);
            }
        return matched;
    }

    void reset()
    {
        active_ = false;
        frame_ = UwbFrozenMapFrame();
        observations_.clear();
        used_sources_.clear();
    }

    bool freeze(const UwbFrozenMapFrame &frame)
    {
        if (!std::isfinite(frame.scale) || frame.scale <= 0.0 ||
            !std::isfinite(frame.yaw_rad) || !frame.translation.allFinite()) return false;
        if (active_)
            return frame.generation == frame_.generation &&
                   std::abs(frame.scale - frame_.scale) <= 1e-12 &&
                   std::abs(frame.yaw_rad - frame_.yaw_rad) <= 1e-12 &&
                   (frame.translation - frame_.translation).norm() <= 1e-12 &&
                   frame.freeze_timestamp_ns == frame_.freeze_timestamp_ns;
        frame_ = frame;
        active_ = true;
        return true;
    }

    bool active() const { return active_; }
    const UwbFrozenMapFrame &frame() const { return frame_; }
    const std::vector<UwbRawRangeObservation> &observations() const { return observations_; }

    // A physical source is bound to its first eligible VINS state in this generation.
    bool enqueue(const UwbRawRangeObservation &observation, double max_age_s)
    {
        if (!active_ || observation.target_timestamp_ns == 0 ||
            observation.target_timestamp_ns < frame_.freeze_timestamp_ns ||
            observation.source_timestamp_ns > observation.target_timestamp_ns ||
            !std::isfinite(observation.measured_range_m) || observation.measured_range_m <= 0.0 ||
            !observation.lever_map.allFinite() ||
            !std::isfinite(max_age_s) || max_age_s <= 0.0 ||
            double(observation.target_timestamp_ns - observation.source_timestamp_ns) * 1e-9 > max_age_s)
            return false;
        const auto identity = std::make_pair(observation.responder_id,
                                             observation.source_timestamp_ns);
        if (!used_sources_.insert(identity).second) return false;
        observations_.push_back(observation);
        return true;
    }

    void keepTargets(const std::set<uint64_t> &timestamps)
    {
        auto keep = [&](const UwbRawRangeObservation &observation)
        { return timestamps.count(observation.target_timestamp_ns) == 0; };
        observations_.erase(std::remove_if(observations_.begin(), observations_.end(), keep),
                            observations_.end());
    }

  private:
    bool active_ = false;
    UwbFrozenMapFrame frame_;
    std::vector<UwbRawRangeObservation> observations_;
    std::set<std::pair<uint32_t, uint64_t>> used_sources_;
};
