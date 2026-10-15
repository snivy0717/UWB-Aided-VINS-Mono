#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>

#include <Eigen/Dense>
#include <ros/ros.h>
#include <std_msgs/Header.h>
#include <vins_estimator/UWBRange.h>

enum class UwbTimeAlignmentMode
{
    INVALID,
    LATEST_PAST,
    CUBIC_PAST_4
};

struct UwbAlignedMeasurement
{
    uint32_t responder_id = 0;
    ros::Time target_stamp;
    ros::Time source_stamp;
    double age_s = 0.0;
    double aligned_range_m = 0.0;
    std::string time_alignment_mode;
    bool has_interpolation_history = false;
    std::array<ros::Time, 4> interpolation_source_stamps;
    std::array<double, 4> interpolation_source_ranges_m{{0.0, 0.0, 0.0, 0.0}};
    vins_estimator::UWBRangeConstPtr source;
};

struct UwbSelectedMeasurementSet
{
    ros::Time target_stamp;
    std::array<UwbAlignedMeasurement, 3> measurements;
};

struct UwbMapTransform
{
    uint64_t generation = 0;
    bool valid = false;
    bool frozen = false;
    double scale = 0.0;
    double yaw_rad = 0.0;
    Eigen::Vector2d translation = Eigen::Vector2d::Zero();
    uint64_t freeze_timestamp_ns = 0;
    bool isUsable() const;
};

struct UwbCorrectorConfig
{
    double range_sigma_m = 0.0;
    double prior_sigma_x_m = 0.0;
    double prior_sigma_y_m = 0.0;
    double smooth_sigma_x_m = 0.0;
    double smooth_sigma_y_m = 0.0;
    double huber_delta_m = 0.0;
    double max_abs_dp_m = 0.0;
    double max_adjacent_dp_change_m = 0.0;
    double tag_height_m = 0.0;
    double max_age_s = 0.0;
    bool isValid() const;
};

struct UwbExternalCorrectionInput
{
    std_msgs::Header image_header;
    ros::Time target_stamp;
    Eigen::Vector3d vio_position = Eigen::Vector3d::Zero();
    Eigen::Quaterniond vio_orientation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d vio_velocity = Eigen::Vector3d::Zero();
    UwbSelectedMeasurementSet selected_measurements;
};

struct UwbExternalCorrectionOutput
{
    bool success = false;
    bool state_inserted = false;
    std::string reason;
    uint64_t generation = 0;
    double map_scale = 0.0;
    double map_yaw_rad = 0.0;
    Eigen::Vector2d map_translation = Eigen::Vector2d::Zero();
    Eigen::Vector2d delta_p_map = Eigen::Vector2d::Zero();
    Eigen::Vector2d delta_p_vins = Eigen::Vector2d::Zero();
    Eigen::Vector3d vio_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d corrected_position = Eigen::Vector3d::Zero();
    Eigen::Quaterniond vio_orientation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d vio_velocity = Eigen::Vector3d::Zero();
    std_msgs::Header image_header;
    ros::Time target_stamp;
    std::array<uint32_t, 3> responder_ids{{0, 0, 0}};
    std::array<double, 3> measured_ranges_m{{0.0, 0.0, 0.0}};
    std::array<ros::Time, 3> source_stamps;
    std::array<double, 3> source_ages_s{{0.0, 0.0, 0.0}};
    std::array<std::array<ros::Time, 4>, 3> interpolation_source_stamps;
    std::array<std::array<double, 4>, 3> interpolation_source_ranges_m;
    std::array<double, 3> predicted_ranges_before_m{{0.0, 0.0, 0.0}};
    std::array<double, 3> predicted_ranges_after_m{{0.0, 0.0, 0.0}};
    double initial_cost = 0.0;
    double final_cost = 0.0;
    int ceres_termination_type = -1;
    bool ceres_solution_usable = false;
    std::string ceres_brief_report;
};

struct UwbPreviewRateLimitOutput
{
    Eigen::Vector2d published_delta_p_vins = Eigen::Vector2d::Zero();
    bool rate_limited = false;
    double distance_to_accepted_solution_m = 0.0;
    std::string state;
};

class UwbPreviewRateLimiter
{
  public:
    static constexpr double kValidatedRateLimitMps = 20.0054;
    static constexpr double kContinuityGapS = 0.299919;

    UwbPreviewRateLimiter(bool enabled, double max_rate_mps, double continuity_gap_s);
    UwbPreviewRateLimitOutput update(uint64_t target_timestamp_ns,
                                     uint64_t generation,
                                     bool transform_usable,
                                     bool accepted,
                                     const Eigen::Vector2d &accepted_delta_p_vins);
    void reset();

  private:
    bool enabled_ = false;
    double max_rate_mps_ = 0.0;
    double continuity_gap_s_ = 0.0;
    bool has_previous_timestamp_ = false;
    uint64_t previous_timestamp_ns_ = 0;
    bool has_generation_ = false;
    uint64_t generation_ = 0;
    Eigen::Vector2d published_delta_p_vins_ = Eigen::Vector2d::Zero();
};

class UwbExternalCorrector
{
  public:
    static constexpr int kCorrectionWindowSize = 10;
    UwbExternalCorrector(const std::map<uint32_t, Eigen::Vector3d> &anchors_map,
                         const Eigen::Vector3d &p_uwb_in_body,
                         const UwbCorrectorConfig &config);
    bool updateMapTransform(const UwbMapTransform &transform, std::string *reason);
    void invalidateMapTransform(uint64_t generation);
    bool process(const UwbExternalCorrectionInput &input, UwbExternalCorrectionOutput *output);
    void reset();
    void logFinalStatistics() const;
    bool hasUsableMapTransform() const;
    uint64_t generation() const;

    static Eigen::Vector2d mapVinsPoint(const Eigen::Vector2d &point_vins,
                                        const UwbMapTransform &transform);
    static Eigen::Vector2d mapDeltaToVins(const Eigen::Vector2d &delta_map,
                                         const UwbMapTransform &transform);
    static Eigen::Vector3d leverInMap(const Eigen::Quaterniond &q_vins_body,
                                     const Eigen::Vector3d &lever_body, double yaw_rad);
    static bool cubicInterpolate(const std::array<double, 4> &source_times_s,
                                 const std::array<double, 4> &source_ranges_m,
                                 double target_time_s, double *aligned_range_m);
    static bool causalCubicInterpolate(const std::array<double, 4> &source_times_s,
                                       const std::array<double, 4> &source_ranges_m,
                                       double target_time_s, double max_age_s,
                                       double *aligned_range_m);
    static UwbTimeAlignmentMode parseTimeAlignmentMode(const std::string &mode);
    static const char *timeAlignmentModeName(UwbTimeAlignmentMode mode);
    static bool alignResponderHistory(
        const std::deque<vins_estimator::UWBRangeConstPtr> &history,
        const ros::Time &target_stamp, double max_age_s,
        UwbTimeAlignmentMode mode, UwbAlignedMeasurement *aligned,
        std::string *reason, uint64_t *cubic_call_count = nullptr);
    static bool passesCorrectionSafety(const Eigen::Vector2d &current,
                                       const Eigen::Vector2d &previous,
                                       const UwbCorrectorConfig &config);

  private:
    struct WindowElement
    {
        std_msgs::Header image_header;
        ros::Time target_stamp;
        uint64_t generation = 0;
        Eigen::Vector3d vio_position = Eigen::Vector3d::Zero();
        Eigen::Quaterniond vio_orientation = Eigen::Quaterniond::Identity();
        Eigen::Vector3d vio_velocity = Eigen::Vector3d::Zero();
        Eigen::Vector2d body_map_xy = Eigen::Vector2d::Zero();
        Eigen::Vector3d lever_map = Eigen::Vector3d::Zero();
        Eigen::Vector2d delta_p_map = Eigen::Vector2d::Zero();
        UwbSelectedMeasurementSet selected_measurements;
        std::array<Eigen::Vector3d, 3> anchors;
    };
    struct Statistics
    {
        uint64_t requests = 0, successes = 0, duplicate_state = 0;
        uint64_t invalid_transform = 0, invalid_input = 0, insufficient_window = 0;
        uint64_t ceres_failure = 0, safety_rejection = 0;
        size_t window_size = 0;
    };
    bool buildElement(const UwbExternalCorrectionInput &, WindowElement *, std::string *) const;
    bool solve(UwbExternalCorrectionOutput *);
    std::array<double, 3> predictedRanges(const WindowElement &,
                                          const Eigen::Vector2d &) const;
    void clearWindow();
    void increment(uint64_t Statistics::*counter);

    std::map<uint32_t, Eigen::Vector3d> anchors_;
    Eigen::Vector3d p_uwb_in_body_;
    UwbCorrectorConfig config_;
    UwbMapTransform transform_;
    std::deque<WindowElement> correction_window_;
    ros::Time last_inserted_header_stamp_;
    mutable std::mutex statistics_mutex_;
    Statistics statistics_;
};
