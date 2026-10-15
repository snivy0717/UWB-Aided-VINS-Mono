#pragma once

#include <cstdint>

#include <Eigen/Dense>

class UwbWritebackPropagationExperiment
{
public:
    void setEnabled(bool enabled)
    {
        enabled_ = enabled;
        reset();
    }

    void reset()
    {
        has_applied_ = false;
        last_generation_ = 0;
        last_target_timestamp_ns_ = 0;
    }

    bool apply(bool accepted, uint64_t generation, uint64_t target_timestamp_ns,
               const Eigen::Vector2d &delta_vins, Eigen::Vector3d *previous,
               Eigen::Vector3d *latest)
    {
        if (!enabled_ || !accepted || !previous || !latest ||
            target_timestamp_ns == 0 || !delta_vins.allFinite() ||
            !previous->allFinite() || !latest->allFinite())
            return false;
        if (has_applied_ && generation != last_generation_)
            reset();
        if (has_applied_ && target_timestamp_ns <= last_target_timestamp_ns_)
            return false;
        previous->head<2>() += delta_vins;
        latest->head<2>() += delta_vins;
        has_applied_ = true;
        last_generation_ = generation;
        last_target_timestamp_ns_ = target_timestamp_ns;
        return true;
    }

private:
    bool enabled_ = false;
    bool has_applied_ = false;
    uint64_t last_generation_ = 0;
    uint64_t last_target_timestamp_ns_ = 0;
};
