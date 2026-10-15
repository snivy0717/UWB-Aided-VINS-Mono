#include <stdio.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <queue>
#include <map>
#include <memory>
#include <set>
#include <thread>
#include <mutex>
#include <vector>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <nav_msgs/Odometry.h>
#include <vins_estimator/UWBRange.h>
#include <vins_estimator/UWBMapTransform.h>

#include "estimator.h"
#include "parameters.h"
#include "uwb/uwb_external_corrector.h"
#include "uwb/uwb_writeback_propagation_experiment.h"
#include "utility/visualization.h"


Estimator estimator;
std::unique_ptr<UwbExternalCorrector> uwb_external_corrector;
std::unique_ptr<UwbPreviewRateLimiter> uwb_preview_rate_limiter;
std::unique_ptr<UwbWritebackPropagationExperiment> uwb_writeback_experiment;
ros::Publisher pub_uwb_internal_baseline_odometry;
ros::Publisher pub_uwb_internal_preview_odometry;
ros::Publisher pub_internal_reboot;
std::ofstream uwb_internal_diagnostic_csv;
std::ofstream uwb_writeback_events_csv;
std::ofstream uwb_writeback_optimization_csv;
std::ofstream uwb_range_factor_experiment_csv;
std::ofstream uwb_range_factor_events_csv;
std::ofstream uwb_range_factor_lifecycle_csv;
std::ofstream uwb_range_factor_rebase_csv;
uint64_t uwb_range_blocked_image_count = 0;

void recordUwbRangeFactorLifecycle(const char *event, uint64_t image_timestamp_ns,
                                   uint64_t generation, const char *detail)
{
    if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT == 0 || !uwb_range_factor_lifecycle_csv)
        return;
    uwb_range_factor_lifecycle_csv << event << ',' << ros::WallTime::now().toNSec()
        << ',' << image_timestamp_ns << ',' << generation << ','
        << (estimator.uwb_range_requires_reset ? 1 : 0) << ','
        << uwb_range_blocked_image_count << ',' << detail << '\n';
    uwb_range_factor_lifecycle_csv.flush();
}

std::condition_variable con;
std::atomic<bool> measurement_process_running{true};
double current_time = -1;
queue<sensor_msgs::ImuConstPtr> imu_buf;
queue<sensor_msgs::PointCloudConstPtr> feature_buf;
queue<sensor_msgs::PointCloudConstPtr> relo_buf;
std::deque<vins_estimator::UWBRangeConstPtr> uwb_buf;
int sum_of_wait = 0;

std::mutex m_buf;
std::mutex m_state;
std::mutex i_buf;
std::mutex m_estimator;
std::mutex m_uwb_buf;
std::mutex m_uwb_history;
std::mutex m_uwb_stats;
std::mutex m_uwb_association_stats;
std::mutex m_uwb_selection_stats;
std::mutex m_uwb_external_gate_stats;
uint64_t uwb_buffer_eviction_count = 0;
constexpr size_t UWB_RESPONDER_HISTORY_LIMIT = 4;
std::map<uint32_t, std::deque<vins_estimator::UWBRangeConstPtr>> uwb_recent_history;

uint64_t uwb_callback_received_count = 0;
uint64_t uwb_consumer_consumed_count = 0;
std::map<uint32_t, uint64_t> uwb_responder_received_counts;
std::map<uint8_t, uint64_t> uwb_range_status_counts;
uint64_t uwb_global_stamp_out_of_order_count = 0;
uint64_t uwb_global_stamp_duplicate_count = 0;
std::map<uint32_t, uint64_t> uwb_responder_stamp_out_of_order_counts;
std::map<uint32_t, uint64_t> uwb_responder_stamp_duplicate_counts;
bool uwb_has_last_header_stamp = false;
ros::Time uwb_last_header_stamp;
std::map<uint32_t, ros::Time> uwb_last_header_stamp_by_responder;

struct UwbResponderAssociationStatistics
{
    uint64_t examined = 0;
    uint64_t history_less_than_four = 0;
    uint64_t no_past = 0;
    uint64_t stale = 0;
    uint64_t invalid_age = 0;
    uint64_t success = 0;
};

uint64_t uwb_association_image_request_count = 0;
uint64_t uwb_association_snapshot_empty_image_count = 0;
uint64_t uwb_association_responder_history_examined_count = 0;
uint64_t uwb_association_history_less_than_four_count = 0;
uint64_t uwb_association_no_past_measurement_count = 0;
uint64_t uwb_association_stale_measurement_count = 0;
uint64_t uwb_association_invalid_age_count = 0;
uint64_t uwb_association_success_measurement_count = 0;
uint64_t uwb_cubic_alignment_call_count = 0;
uint64_t uwb_future_source_use_count = 0;
double uwb_max_source_age_s = 0.0;
double uwb_max_aligned_source_range_difference_m = 0.0;
std::map<uint32_t, uint64_t> uwb_latest_past_success_counts;
std::map<size_t, uint64_t> uwb_association_successful_responder_count_histogram;
std::map<uint32_t, UwbResponderAssociationStatistics> uwb_responder_association_statistics;
double uwb_association_last_td_s = 0.0;

uint64_t uwb_selection_request_count = 0;
uint64_t uwb_selection_success_count = 0;
uint64_t uwb_selection_fewer_than_three_count = 0;
uint64_t uwb_selection_invalid_source_count = 0;
uint64_t uwb_selection_invalid_range_count = 0;
uint64_t uwb_selection_duplicate_responder_count = 0;
uint64_t uwb_selection_inconsistent_target_stamp_count = 0;

bool uwb_external_gate_active = false;
uint64_t uwb_external_gate_waiting_skip_count = 0;
uint64_t uwb_external_gate_activation_count = 0;
uint64_t uwb_external_gate_system_reboot_reset_count = 0;
uint64_t uwb_external_gate_estimator_not_initialized_skip_count = 0;

enum class UwbExternalGateDecision
{
    WAITING,
    ACTIVE,
    JUST_ACTIVATED
};

double latest_time;
Eigen::Vector3d tmp_P;
Eigen::Quaterniond tmp_Q;
Eigen::Vector3d tmp_V;
Eigen::Vector3d tmp_Ba;
Eigen::Vector3d tmp_Bg;
Eigen::Vector3d acc_0;
Eigen::Vector3d gyr_0;
bool init_feature = 0;
bool init_imu = 1;
double last_imu_t = 0;

void predict(const sensor_msgs::ImuConstPtr &imu_msg)
{
    double t = imu_msg->header.stamp.toSec();
    if (init_imu)
    {
        latest_time = t;
        init_imu = 0;
        return;
    }
    double dt = t - latest_time;
    latest_time = t;

    double dx = imu_msg->linear_acceleration.x;
    double dy = imu_msg->linear_acceleration.y;
    double dz = imu_msg->linear_acceleration.z;
    Eigen::Vector3d linear_acceleration{dx, dy, dz};

    double rx = imu_msg->angular_velocity.x;
    double ry = imu_msg->angular_velocity.y;
    double rz = imu_msg->angular_velocity.z;
    Eigen::Vector3d angular_velocity{rx, ry, rz};

    Eigen::Vector3d un_acc_0 = tmp_Q * (acc_0 - tmp_Ba) - estimator.g;

    Eigen::Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - tmp_Bg;
    tmp_Q = tmp_Q * Utility::deltaQ(un_gyr * dt);

    Eigen::Vector3d un_acc_1 = tmp_Q * (linear_acceleration - tmp_Ba) - estimator.g;

    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);

    tmp_P = tmp_P + dt * tmp_V + 0.5 * dt * dt * un_acc;
    tmp_V = tmp_V + dt * un_acc;

    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

void update()
{
    TicToc t_predict;
    latest_time = current_time;
    tmp_P = estimator.Ps[WINDOW_SIZE];
    tmp_Q = estimator.Rs[WINDOW_SIZE];
    tmp_V = estimator.Vs[WINDOW_SIZE];
    tmp_Ba = estimator.Bas[WINDOW_SIZE];
    tmp_Bg = estimator.Bgs[WINDOW_SIZE];
    acc_0 = estimator.acc_0;
    gyr_0 = estimator.gyr_0;

    queue<sensor_msgs::ImuConstPtr> tmp_imu_buf = imu_buf;
    for (sensor_msgs::ImuConstPtr tmp_imu_msg; !tmp_imu_buf.empty(); tmp_imu_buf.pop())
        predict(tmp_imu_buf.front());

}

std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>>
getMeasurements()
{
    std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;

    while (true)
    {
        if (imu_buf.empty() || feature_buf.empty())
            return measurements;

        if (!(imu_buf.back()->header.stamp.toSec() > feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            //ROS_WARN("wait for imu, only should happen at the beginning");
            sum_of_wait++;
            return measurements;
        }

        if (!(imu_buf.front()->header.stamp.toSec() < feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            ROS_WARN("throw img, only should happen at the beginning");
            feature_buf.pop();
            continue;
        }
        sensor_msgs::PointCloudConstPtr img_msg = feature_buf.front();
        feature_buf.pop();

        std::vector<sensor_msgs::ImuConstPtr> IMUs;
        while (imu_buf.front()->header.stamp.toSec() < img_msg->header.stamp.toSec() + estimator.td)
        {
            IMUs.emplace_back(imu_buf.front());
            imu_buf.pop();
        }
        IMUs.emplace_back(imu_buf.front());
        if (IMUs.empty())
            ROS_WARN("no imu between two image");
        measurements.emplace_back(IMUs, img_msg);
    }
    return measurements;
}

void imu_callback(const sensor_msgs::ImuConstPtr &imu_msg)
{
    if (imu_msg->header.stamp.toSec() <= last_imu_t)
    {
        ROS_WARN("imu message in disorder!");
        return;
    }
    last_imu_t = imu_msg->header.stamp.toSec();

    m_buf.lock();
    imu_buf.push(imu_msg);
    m_buf.unlock();
    con.notify_one();

    last_imu_t = imu_msg->header.stamp.toSec();

    {
        std::lock_guard<std::mutex> lg(m_state);
        predict(imu_msg);
        std_msgs::Header header = imu_msg->header;
        header.frame_id = "world";
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            pubLatestOdometry(tmp_P, tmp_Q, tmp_V, header);
    }
}


void feature_callback(const sensor_msgs::PointCloudConstPtr &feature_msg)
{
    if (!init_feature)
    {
        //skip the first detected feature, which doesn't contain optical flow speed
        init_feature = 1;
        return;
    }
    m_buf.lock();
    feature_buf.push(feature_msg);
    m_buf.unlock();
    con.notify_one();
}

void updateUwbReceiveStatistics(const vins_estimator::UWBRangeConstPtr &uwb_msg)
{
    std::lock_guard<std::mutex> lock(m_uwb_stats);
    uwb_callback_received_count++;
    uwb_responder_received_counts[uwb_msg->responder_id]++;
    uwb_range_status_counts[uwb_msg->range_status]++;

    const ros::Time &stamp = uwb_msg->header.stamp;
    if (uwb_has_last_header_stamp)
    {
        if (stamp < uwb_last_header_stamp)
            uwb_global_stamp_out_of_order_count++;
        else if (stamp == uwb_last_header_stamp)
            uwb_global_stamp_duplicate_count++;
    }
    uwb_last_header_stamp = stamp;
    uwb_has_last_header_stamp = true;

    auto responder_last_stamp = uwb_last_header_stamp_by_responder.find(uwb_msg->responder_id);
    if (responder_last_stamp != uwb_last_header_stamp_by_responder.end())
    {
        if (stamp < responder_last_stamp->second)
            uwb_responder_stamp_out_of_order_counts[uwb_msg->responder_id]++;
        else if (stamp == responder_last_stamp->second)
            uwb_responder_stamp_duplicate_counts[uwb_msg->responder_id]++;
    }
    uwb_last_header_stamp_by_responder[uwb_msg->responder_id] = stamp;
}
//订阅、缓存、时间关联、选3条、调用修正器、发布
void uwb_callback(const vins_estimator::UWBRangeConstPtr &uwb_msg)
{
    if (!uwb_msg)
        return;

    {
        std::lock_guard<std::mutex> lock(m_uwb_buf);
        if (uwb_buf.size() >= static_cast<size_t>(UWB_BUFFER_CAPACITY))
        {
            uwb_buf.pop_front();
            uwb_buffer_eviction_count++;
            ROS_WARN_THROTTLE(5.0, "UWB buffer full: dropped %llu oldest messages (capacity: %d)",
                              static_cast<unsigned long long>(uwb_buffer_eviction_count), UWB_BUFFER_CAPACITY);
        }
        uwb_buf.push_back(uwb_msg);
    }
    updateUwbReceiveStatistics(uwb_msg);
}

void clearUwbBuffer()
{
    std::lock_guard<std::mutex> lock(m_uwb_buf);
    uwb_buf.clear();
    uwb_buffer_eviction_count = 0;
}

void clearUwbHistory()
{
    std::lock_guard<std::mutex> lock(m_uwb_history);
    uwb_recent_history.clear();
}

void clearUwbStatistics()
{
    std::lock_guard<std::mutex> lock(m_uwb_stats);
    uwb_callback_received_count = 0;
    uwb_consumer_consumed_count = 0;
    uwb_responder_received_counts.clear();
    uwb_range_status_counts.clear();
    uwb_global_stamp_out_of_order_count = 0;
    uwb_global_stamp_duplicate_count = 0;
    uwb_responder_stamp_out_of_order_counts.clear();
    uwb_responder_stamp_duplicate_counts.clear();
    uwb_has_last_header_stamp = false;
    uwb_last_header_stamp = ros::Time();
    uwb_last_header_stamp_by_responder.clear();
}

void clearUwbAssociationStatistics()
{
    std::lock_guard<std::mutex> lock(m_uwb_association_stats);
    uwb_association_image_request_count = 0;
    uwb_association_snapshot_empty_image_count = 0;
    uwb_association_responder_history_examined_count = 0;
    uwb_association_history_less_than_four_count = 0;
    uwb_association_no_past_measurement_count = 0;
    uwb_association_stale_measurement_count = 0;
    uwb_association_invalid_age_count = 0;
    uwb_association_success_measurement_count = 0;
    uwb_cubic_alignment_call_count = 0;
    uwb_future_source_use_count = 0;
    uwb_max_source_age_s = 0.0;
    uwb_max_aligned_source_range_difference_m = 0.0;
    uwb_latest_past_success_counts.clear();
    uwb_association_successful_responder_count_histogram.clear();
    uwb_responder_association_statistics.clear();
    uwb_association_last_td_s = 0.0;
}

void clearUwbSelectionStatistics()
{
    std::lock_guard<std::mutex> lock(m_uwb_selection_stats);
    uwb_selection_request_count = 0;
    uwb_selection_success_count = 0;
    uwb_selection_fewer_than_three_count = 0;
    uwb_selection_invalid_source_count = 0;
    uwb_selection_invalid_range_count = 0;
    uwb_selection_duplicate_responder_count = 0;
    uwb_selection_inconsistent_target_stamp_count = 0;
}

std::deque<vins_estimator::UWBRangeConstPtr> takeUwbMeasurements()
{
    std::deque<vins_estimator::UWBRangeConstPtr> measurements;
    std::lock_guard<std::mutex> lock(m_uwb_buf);
    measurements.swap(uwb_buf);
    return measurements;
}

size_t consumeUwbMeasurements()
{
    std::deque<vins_estimator::UWBRangeConstPtr> measurements = takeUwbMeasurements();
    if (measurements.empty())
        return 0;

    {
        std::lock_guard<std::mutex> lock(m_uwb_history);
        for (const auto &measurement : measurements)
        {
            if (!measurement || measurement->range_status != 0 ||
                !std::isfinite(measurement->precision_range_m) ||
                measurement->precision_range_m <= 0.0)
                continue;
            auto &history = uwb_recent_history[measurement->responder_id];
            history.push_back(measurement);
            if (history.size() > UWB_RESPONDER_HISTORY_LIMIT)
                history.pop_front();
        }
    }

    {
        std::lock_guard<std::mutex> lock(m_uwb_stats);
        uwb_consumer_consumed_count += measurements.size();
    }
    return measurements.size();
}

std::map<uint32_t, std::deque<vins_estimator::UWBRangeConstPtr>> snapshotUwbHistory()
{
    std::lock_guard<std::mutex> lock(m_uwb_history);
    return uwb_recent_history;
}

std::vector<UwbAlignedMeasurement> associateUwbMeasurements(const ros::Time &target_stamp,
                                                              double max_age_s,
                                                              double current_td_s)
{
    const auto history_snapshot = snapshotUwbHistory();
    std::vector<UwbAlignedMeasurement> aligned_measurements;
    std::map<uint32_t, UwbResponderAssociationStatistics> responder_statistics;

    for (const auto &responder_history : history_snapshot)
    {
        const uint32_t responder_id = responder_history.first;
        const auto &history = responder_history.second;
        auto &statistics = responder_statistics[responder_id];
        statistics.examined++;
        const UwbTimeAlignmentMode alignment_mode =
            UwbExternalCorrector::parseTimeAlignmentMode(UWB_TIME_ALIGNMENT_MODE);
        if (alignment_mode == UwbTimeAlignmentMode::CUBIC_PAST_4 &&
            history.size() < UWB_RESPONDER_HISTORY_LIMIT)
            statistics.history_less_than_four++;
        if (history.empty())
            continue;
        UwbAlignedMeasurement aligned_measurement;
        std::string alignment_reason;
        if (!UwbExternalCorrector::alignResponderHistory(
                history, target_stamp, max_age_s, alignment_mode,
                &aligned_measurement, &alignment_reason,
                &uwb_cubic_alignment_call_count))
        {
            if (alignment_reason == "no_past_measurement" ||
                alignment_reason == "history_less_than_four") statistics.no_past++;
            else if (alignment_reason == "stale_measurement") statistics.stale++;
            else statistics.invalid_age++;
            continue;
        }
        if (aligned_measurement.source_stamp > target_stamp)
            uwb_future_source_use_count++;
        uwb_max_source_age_s = std::max(uwb_max_source_age_s,
                                       aligned_measurement.age_s);
        if (alignment_mode == UwbTimeAlignmentMode::LATEST_PAST)
        {
            uwb_max_aligned_source_range_difference_m = std::max(
                uwb_max_aligned_source_range_difference_m,
                std::abs(aligned_measurement.aligned_range_m -
                         aligned_measurement.source->precision_range_m));
            uwb_latest_past_success_counts[responder_id]++;
        }
        aligned_measurements.push_back(aligned_measurement);
        statistics.success++;
    }

    uint64_t examined = 0;
    uint64_t history_less_than_four = 0;
    uint64_t no_past = 0;
    uint64_t stale = 0;
    uint64_t invalid_age = 0;
    uint64_t success = 0;
    for (const auto &entry : responder_statistics)
    {
        examined += entry.second.examined;
        history_less_than_four += entry.second.history_less_than_four;
        no_past += entry.second.no_past;
        stale += entry.second.stale;
        invalid_age += entry.second.invalid_age;
        success += entry.second.success;
    }

    uint64_t image_requests;
    uint64_t examined_total;
    uint64_t success_total;
    uint64_t stale_total;
    uint64_t no_past_total;
    {
        std::lock_guard<std::mutex> lock(m_uwb_association_stats);
        uwb_association_image_request_count++;
        if (history_snapshot.empty())
            uwb_association_snapshot_empty_image_count++;
        uwb_association_responder_history_examined_count += examined;
        uwb_association_history_less_than_four_count += history_less_than_four;
        uwb_association_no_past_measurement_count += no_past;
        uwb_association_stale_measurement_count += stale;
        uwb_association_invalid_age_count += invalid_age;
        uwb_association_success_measurement_count += success;
        uwb_association_successful_responder_count_histogram[aligned_measurements.size()]++;
        uwb_association_last_td_s = current_td_s;
        for (const auto &entry : responder_statistics)
        {
            auto &total = uwb_responder_association_statistics[entry.first];
            total.examined += entry.second.examined;
            total.history_less_than_four += entry.second.history_less_than_four;
            total.no_past += entry.second.no_past;
            total.stale += entry.second.stale;
            total.invalid_age += entry.second.invalid_age;
            total.success += entry.second.success;
        }
        image_requests = uwb_association_image_request_count;
        examined_total = uwb_association_responder_history_examined_count;
        success_total = uwb_association_success_measurement_count;
        stale_total = uwb_association_stale_measurement_count;
        no_past_total = uwb_association_no_past_measurement_count;
    }

    ROS_INFO_THROTTLE(5.0,
                      "UWB association statistics: image_requests=%llu responder_histories_examined=%llu success=%llu stale=%llu no_past=%llu current_success=%zu td=%.9f",
                      static_cast<unsigned long long>(image_requests),
                      static_cast<unsigned long long>(examined_total),
                      static_cast<unsigned long long>(success_total),
                      static_cast<unsigned long long>(stale_total),
                      static_cast<unsigned long long>(no_past_total),
                      aligned_measurements.size(), current_td_s);
    return aligned_measurements;
}

void updateUwbSelectionStatistics(bool success,
                                  bool fewer_than_three,
                                  uint64_t invalid_source_count,
                                  uint64_t invalid_range_count,
                                  uint64_t duplicate_responder_count,
                                  bool inconsistent_target_stamp)
{
    uint64_t request_count;
    uint64_t success_count;
    uint64_t fewer_count;
    uint64_t invalid_source_total;
    uint64_t invalid_range_total;
    uint64_t duplicate_total;
    uint64_t inconsistent_target_total;
    {
        std::lock_guard<std::mutex> lock(m_uwb_selection_stats);
        uwb_selection_request_count++;
        if (success)
            uwb_selection_success_count++;
        if (fewer_than_three)
            uwb_selection_fewer_than_three_count++;
        uwb_selection_invalid_source_count += invalid_source_count;
        uwb_selection_invalid_range_count += invalid_range_count;
        uwb_selection_duplicate_responder_count += duplicate_responder_count;
        if (inconsistent_target_stamp)
            uwb_selection_inconsistent_target_stamp_count++;

        request_count = uwb_selection_request_count;
        success_count = uwb_selection_success_count;
        fewer_count = uwb_selection_fewer_than_three_count;
        invalid_source_total = uwb_selection_invalid_source_count;
        invalid_range_total = uwb_selection_invalid_range_count;
        duplicate_total = uwb_selection_duplicate_responder_count;
        inconsistent_target_total = uwb_selection_inconsistent_target_stamp_count;
    }

    ROS_INFO_THROTTLE(5.0,
                      "UWB selection statistics: requests=%llu success=%llu fewer_than_three=%llu invalid_source=%llu invalid_range=%llu duplicate_responder=%llu inconsistent_target_stamp=%llu",
                      static_cast<unsigned long long>(request_count),
                      static_cast<unsigned long long>(success_count),
                      static_cast<unsigned long long>(fewer_count),
                      static_cast<unsigned long long>(invalid_source_total),
                      static_cast<unsigned long long>(invalid_range_total),
                      static_cast<unsigned long long>(duplicate_total),
                      static_cast<unsigned long long>(inconsistent_target_total));
}

bool selectThreeNearestUwbMeasurements(
    const std::vector<UwbAlignedMeasurement> &aligned_measurements,
    UwbSelectedMeasurementSet *selected_set)
{
    if (selected_set == nullptr)
    {
        updateUwbSelectionStatistics(false, false, 0, 0, 0, false);
        return false;
    }

    if (aligned_measurements.empty())
    {
        updateUwbSelectionStatistics(false, true, 0, 0, 0, false);
        return false;
    }

    const ros::Time target_stamp = aligned_measurements.front().target_stamp;
    for (const auto &measurement : aligned_measurements)
    {
        if (measurement.target_stamp != target_stamp)
        {
            updateUwbSelectionStatistics(false, false, 0, 0, 0, true);
            return false;
        }
    }

    struct Candidate
    {
        UwbAlignedMeasurement measurement;
        size_t input_index;
    };

    std::map<uint32_t, Candidate> candidates_by_responder;
    uint64_t invalid_source_count = 0;
    uint64_t invalid_range_count = 0;
    uint64_t duplicate_responder_count = 0;

    for (size_t input_index = 0; input_index < aligned_measurements.size(); ++input_index)
    {
        const auto &measurement = aligned_measurements[input_index];
        const bool valid_source = static_cast<bool>(measurement.source);
        const bool valid_range = std::isfinite(measurement.aligned_range_m) &&
                                 measurement.aligned_range_m > 0.0;
        if (!valid_source)
            invalid_source_count++;
        if (!valid_range)
            invalid_range_count++;
        if (!valid_source || !valid_range)
            continue;

        auto existing = candidates_by_responder.find(measurement.responder_id);
        if (existing == candidates_by_responder.end())
        {
            candidates_by_responder.emplace(
                measurement.responder_id, Candidate{measurement, input_index});
            continue;
        }

        duplicate_responder_count++;
        const auto &current = existing->second.measurement;
        if (measurement.aligned_range_m < current.aligned_range_m ||
            (measurement.aligned_range_m == current.aligned_range_m &&
             (measurement.source_stamp > current.source_stamp ||
              (measurement.source_stamp == current.source_stamp &&
               input_index > existing->second.input_index))))
        {
            existing->second = Candidate{measurement, input_index};
        }
    }

    if (candidates_by_responder.size() < 3)
    {
        updateUwbSelectionStatistics(false, true,
                                     invalid_source_count,
                                     invalid_range_count,
                                     duplicate_responder_count,
                                     false);
        return false;
    }

    std::vector<UwbAlignedMeasurement> candidates;
    candidates.reserve(candidates_by_responder.size());
    for (const auto &entry : candidates_by_responder)
        candidates.push_back(entry.second.measurement);

    std::sort(candidates.begin(), candidates.end(),
              [](const UwbAlignedMeasurement &lhs, const UwbAlignedMeasurement &rhs)
              {
                  if (lhs.aligned_range_m != rhs.aligned_range_m)
                      return lhs.aligned_range_m < rhs.aligned_range_m;
                  return lhs.responder_id < rhs.responder_id;
              });

    selected_set->target_stamp = target_stamp;
    for (size_t i = 0; i < selected_set->measurements.size(); ++i)
        selected_set->measurements[i] = candidates[i];

    updateUwbSelectionStatistics(true, false,
                                 invalid_source_count,
                                 invalid_range_count,
                                 duplicate_responder_count,
                                 false);
    return true;
}

void uwb_consumer_timer_callback(const ros::WallTimerEvent &)
{
    if (consumeUwbMeasurements() == 0)
        return;

    uint64_t received_count;
    uint64_t consumed_count;
    {
        std::lock_guard<std::mutex> lock(m_uwb_stats);
        received_count = uwb_callback_received_count;
        consumed_count = uwb_consumer_consumed_count;
    }

    size_t raw_buffer_size;
    uint64_t raw_eviction_count;
    {
        std::lock_guard<std::mutex> lock(m_uwb_buf);
        raw_buffer_size = uwb_buf.size();
        raw_eviction_count = uwb_buffer_eviction_count;
    }

    size_t responder_history_count;
    {
        std::lock_guard<std::mutex> lock(m_uwb_history);
        responder_history_count = uwb_recent_history.size();
    }

    ROS_INFO_THROTTLE(5.0,
                      "UWB statistics: received=%llu consumed=%llu raw_buffer=%zu raw_evictions=%llu responder_histories=%zu",
                      static_cast<unsigned long long>(received_count),
                      static_cast<unsigned long long>(consumed_count),
                      raw_buffer_size,
                      static_cast<unsigned long long>(raw_eviction_count),
                      responder_history_count);
}

void initializeUwbExternalGate()
{
    std::lock_guard<std::mutex> lock(m_uwb_external_gate_stats);
    uwb_external_gate_active = UWB_EXTERNAL_CORRECTION_START_STAMP_S <= 0.0;
    uwb_external_gate_waiting_skip_count = 0;
    uwb_external_gate_activation_count = 0;
    uwb_external_gate_system_reboot_reset_count = 0;
    uwb_external_gate_estimator_not_initialized_skip_count = 0;
}

UwbExternalGateDecision evaluateUwbExternalGate(double current_image_stamp_s)
{
    std::lock_guard<std::mutex> lock(m_uwb_external_gate_stats);
    if (uwb_external_gate_active)
        return UwbExternalGateDecision::ACTIVE;

    if (current_image_stamp_s < UWB_EXTERNAL_CORRECTION_START_STAMP_S)
    {
        uwb_external_gate_waiting_skip_count++;
        return UwbExternalGateDecision::WAITING;
    }

    uwb_external_gate_active = true;
    uwb_external_gate_activation_count++;
    return UwbExternalGateDecision::JUST_ACTIVATED;
}

void recordUwbExternalSystemRebootReset()
{
    std::lock_guard<std::mutex> lock(m_uwb_external_gate_stats);
    uwb_external_gate_system_reboot_reset_count++;
}

void recordUwbExternalEstimatorNotInitializedSkip()
{
    std::lock_guard<std::mutex> lock(m_uwb_external_gate_stats);
    uwb_external_gate_estimator_not_initialized_skip_count++;
}

void logFinalUwbExternalGateStatistics()
{
    uint64_t waiting_skip_count;
    uint64_t activation_count;
    uint64_t system_reboot_reset_count;
    uint64_t estimator_not_initialized_skip_count;
    bool active;
    {
        std::lock_guard<std::mutex> lock(m_uwb_external_gate_stats);
        waiting_skip_count = uwb_external_gate_waiting_skip_count;
        activation_count = uwb_external_gate_activation_count;
        system_reboot_reset_count = uwb_external_gate_system_reboot_reset_count;
        estimator_not_initialized_skip_count = uwb_external_gate_estimator_not_initialized_skip_count;
        active = uwb_external_gate_active;
    }

    printf("Final UWB external gate statistics: waiting_start_stamp_skips=%llu activations=%llu system_reboot_resets=%llu estimator_not_initialized_skips=%llu active=%d start_stamp_s=%.9f\n",
           static_cast<unsigned long long>(waiting_skip_count),
           static_cast<unsigned long long>(activation_count),
           static_cast<unsigned long long>(system_reboot_reset_count),
           static_cast<unsigned long long>(estimator_not_initialized_skip_count),
           active ? 1 : 0,
           UWB_EXTERNAL_CORRECTION_START_STAMP_S);
    fflush(stdout);
}

void logFinalUwbAssociationStatistics()
{
    uint64_t image_requests, snapshot_empty, examined, history_less_than_four;
    uint64_t no_past, stale, invalid_age, success;
    double last_td_s;
    std::map<size_t, uint64_t> histogram;
    std::map<uint32_t, UwbResponderAssociationStatistics> responder_statistics;
    {
        std::lock_guard<std::mutex> lock(m_uwb_association_stats);
        image_requests = uwb_association_image_request_count;
        snapshot_empty = uwb_association_snapshot_empty_image_count;
        examined = uwb_association_responder_history_examined_count;
        history_less_than_four = uwb_association_history_less_than_four_count;
        no_past = uwb_association_no_past_measurement_count;
        stale = uwb_association_stale_measurement_count;
        invalid_age = uwb_association_invalid_age_count;
        success = uwb_association_success_measurement_count;
        last_td_s = uwb_association_last_td_s;
        histogram = uwb_association_successful_responder_count_histogram;
        responder_statistics = uwb_responder_association_statistics;
    }
    printf("Final UWB association statistics: image_requests=%llu snapshot_empty_images=%llu responder_histories_examined=%llu history_less_than_four=%llu no_past=%llu stale=%llu invalid_age=%llu success=%llu final_td=%.9f\n",
           static_cast<unsigned long long>(image_requests),
           static_cast<unsigned long long>(snapshot_empty),
           static_cast<unsigned long long>(examined),
           static_cast<unsigned long long>(history_less_than_four),
           static_cast<unsigned long long>(no_past),
           static_cast<unsigned long long>(stale),
           static_cast<unsigned long long>(invalid_age),
           static_cast<unsigned long long>(success), last_td_s);
    for (const auto &entry : responder_statistics)
    {
        const auto &statistics = entry.second;
        printf("Final UWB association responder %u: examined=%llu history_less_than_four=%llu no_past=%llu stale=%llu invalid_age=%llu success=%llu\n",
               entry.first,
               static_cast<unsigned long long>(statistics.examined),
               static_cast<unsigned long long>(statistics.history_less_than_four),
               static_cast<unsigned long long>(statistics.no_past),
               static_cast<unsigned long long>(statistics.stale),
               static_cast<unsigned long long>(statistics.invalid_age),
               static_cast<unsigned long long>(statistics.success));
    }
    for (const auto &entry : histogram)
        printf("Final UWB association success histogram %zu: images=%llu\n",
               entry.first, static_cast<unsigned long long>(entry.second));
    printf("Final UWB time alignment: mode=%s cubic_calls=%llu future_sources=%llu max_source_age_s=%.12f max_aligned_source_range_difference_m=%.12f\n",
           UWB_TIME_ALIGNMENT_MODE.c_str(),
           static_cast<unsigned long long>(uwb_cubic_alignment_call_count),
           static_cast<unsigned long long>(uwb_future_source_use_count),
           uwb_max_source_age_s, uwb_max_aligned_source_range_difference_m);
    for (const auto &entry : uwb_latest_past_success_counts)
        printf("Final UWB latest_past responder %u: success=%llu\n",
               entry.first, static_cast<unsigned long long>(entry.second));
}

void logFinalUwbSelectionStatistics()
{
    uint64_t request_count;
    uint64_t success_count;
    uint64_t fewer_count;
    uint64_t invalid_source_count;
    uint64_t invalid_range_count;
    uint64_t duplicate_responder_count;
    uint64_t inconsistent_target_stamp_count;
    {
        std::lock_guard<std::mutex> lock(m_uwb_selection_stats);
        request_count = uwb_selection_request_count;
        success_count = uwb_selection_success_count;
        fewer_count = uwb_selection_fewer_than_three_count;
        invalid_source_count = uwb_selection_invalid_source_count;
        invalid_range_count = uwb_selection_invalid_range_count;
        duplicate_responder_count = uwb_selection_duplicate_responder_count;
        inconsistent_target_stamp_count = uwb_selection_inconsistent_target_stamp_count;
    }

    printf("Final UWB selection statistics: requests=%llu success=%llu fewer_than_three=%llu invalid_source=%llu invalid_range=%llu duplicate_responder=%llu inconsistent_target_stamp=%llu\n",
           static_cast<unsigned long long>(request_count),
           static_cast<unsigned long long>(success_count),
           static_cast<unsigned long long>(fewer_count),
           static_cast<unsigned long long>(invalid_source_count),
           static_cast<unsigned long long>(invalid_range_count),
           static_cast<unsigned long long>(duplicate_responder_count),
           static_cast<unsigned long long>(inconsistent_target_stamp_count));
}

void logFinalUwbStatistics()
{
    uint64_t received_count;
    uint64_t consumed_count;
    uint64_t global_out_of_order_count;
    uint64_t global_duplicate_count;
    std::map<uint32_t, uint64_t> responder_received_counts;
    std::map<uint8_t, uint64_t> range_status_counts;
    std::map<uint32_t, uint64_t> responder_out_of_order_counts;
    std::map<uint32_t, uint64_t> responder_duplicate_counts;
    {
        std::lock_guard<std::mutex> lock(m_uwb_stats);
        received_count = uwb_callback_received_count;
        consumed_count = uwb_consumer_consumed_count;
        global_out_of_order_count = uwb_global_stamp_out_of_order_count;
        global_duplicate_count = uwb_global_stamp_duplicate_count;
        responder_received_counts = uwb_responder_received_counts;
        range_status_counts = uwb_range_status_counts;
        responder_out_of_order_counts = uwb_responder_stamp_out_of_order_counts;
        responder_duplicate_counts = uwb_responder_stamp_duplicate_counts;
    }

    size_t raw_buffer_size;
    uint64_t raw_eviction_count;
    {
        std::lock_guard<std::mutex> lock(m_uwb_buf);
        raw_buffer_size = uwb_buf.size();
        raw_eviction_count = uwb_buffer_eviction_count;
    }

    std::map<uint32_t, size_t> responder_history_lengths;
    {
        std::lock_guard<std::mutex> lock(m_uwb_history);
        for (const auto &history : uwb_recent_history)
            responder_history_lengths[history.first] = history.second.size();
    }

    printf("Final UWB statistics: received=%llu consumed=%llu raw_buffer=%zu raw_evictions=%llu responder_histories=%zu global_out_of_order=%llu global_duplicates=%llu\n",
           static_cast<unsigned long long>(received_count),
           static_cast<unsigned long long>(consumed_count),
           raw_buffer_size,
           static_cast<unsigned long long>(raw_eviction_count),
           responder_history_lengths.size(),
           static_cast<unsigned long long>(global_out_of_order_count),
           static_cast<unsigned long long>(global_duplicate_count));

    std::set<uint32_t> responder_ids;
    for (const auto &count : responder_received_counts)
        responder_ids.insert(count.first);
    for (const auto &history : responder_history_lengths)
        responder_ids.insert(history.first);

    for (uint32_t responder_id : responder_ids)
    {
        printf("Final UWB responder %u: received=%llu history=%zu out_of_order=%llu duplicates=%llu\n",
               responder_id,
               static_cast<unsigned long long>(responder_received_counts[responder_id]),
               responder_history_lengths[responder_id],
               static_cast<unsigned long long>(responder_out_of_order_counts[responder_id]),
               static_cast<unsigned long long>(responder_duplicate_counts[responder_id]));
    }

    for (const auto &status_count : range_status_counts)
    {
        printf("Final UWB range_status %u: received=%llu\n",
               static_cast<unsigned int>(status_count.first),
               static_cast<unsigned long long>(status_count.second));
    }
    logFinalUwbAssociationStatistics();
    logFinalUwbSelectionStatistics();
    fflush(stdout);
}

nav_msgs::Odometry makeUwbInternalOdometry(const UwbExternalCorrectionOutput &correction,
                                           bool preview)
{
    nav_msgs::Odometry odometry;
    odometry.header = correction.image_header;
    odometry.header.frame_id = "world";
    odometry.child_frame_id = "world";
    const Eigen::Vector3d &position = preview ? correction.corrected_position : correction.vio_position;
    odometry.pose.pose.position.x = position.x();
    odometry.pose.pose.position.y = position.y();
    odometry.pose.pose.position.z = correction.vio_position.z();
    odometry.pose.pose.orientation.x = correction.vio_orientation.x();
    odometry.pose.pose.orientation.y = correction.vio_orientation.y();
    odometry.pose.pose.orientation.z = correction.vio_orientation.z();
    odometry.pose.pose.orientation.w = correction.vio_orientation.w();
    odometry.twist.twist.linear.x = correction.vio_velocity.x();
    odometry.twist.twist.linear.y = correction.vio_velocity.y();
    odometry.twist.twist.linear.z = correction.vio_velocity.z();
    return odometry;
}

UwbPreviewRateLimitOutput publishUwbInternalDiagnostic(const UwbExternalCorrectionOutput &correction)
{
    UwbPreviewRateLimitOutput preview_output;
    if (uwb_preview_rate_limiter)
    {
        preview_output = uwb_preview_rate_limiter->update(
            correction.target_stamp.toNSec(), correction.generation,
            uwb_external_corrector && uwb_external_corrector->hasUsableMapTransform(),
            correction.success, correction.delta_p_vins);
    }
    else
    {
        preview_output.published_delta_p_vins =
            correction.success ? correction.delta_p_vins : Eigen::Vector2d::Zero();
        preview_output.state = correction.success ? "no_limiter_accepted_passthrough"
                                                   : "no_limiter_rejected_zero";
    }
    UwbExternalCorrectionOutput published_correction = correction;
    published_correction.corrected_position = correction.vio_position;
    published_correction.corrected_position.head<2>() +=
        preview_output.published_delta_p_vins;
    pub_uwb_internal_baseline_odometry.publish(makeUwbInternalOdometry(correction, false));
    pub_uwb_internal_preview_odometry.publish(
        makeUwbInternalOdometry(published_correction, true));
    if (uwb_internal_diagnostic_csv.is_open())
        uwb_internal_diagnostic_csv << std::fixed << std::setprecision(9)
            << correction.target_stamp.toNSec() << ',' << UWB_TIME_ALIGNMENT_MODE << ','
            << correction.generation << ','
            << correction.map_scale << ',' << correction.map_yaw_rad << ','
            << correction.map_translation.x() << ',' << correction.map_translation.y() << ','
            << correction.responder_ids[0] << ';' << correction.responder_ids[1] << ';'
            << correction.responder_ids[2] << ',' << correction.source_stamps[0].toNSec() << ';'
            << correction.source_stamps[1].toNSec() << ';' << correction.source_stamps[2].toNSec() << ','
            << correction.source_ages_s[0] << ';' << correction.source_ages_s[1] << ';'
            << correction.source_ages_s[2] << ',' << correction.measured_ranges_m[0] << ';'
            << correction.measured_ranges_m[1] << ';' << correction.measured_ranges_m[2] << ','
            << (UWB_TIME_ALIGNMENT_MODE == "latest_past" ? "not_applicable" :
                (std::to_string(correction.interpolation_source_stamps[0][0].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[0][1].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[0][2].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[0][3].toNSec()) + "|" +
                 std::to_string(correction.interpolation_source_stamps[1][0].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[1][1].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[1][2].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[1][3].toNSec()) + "|" +
                 std::to_string(correction.interpolation_source_stamps[2][0].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[2][1].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[2][2].toNSec()) + ";" +
                 std::to_string(correction.interpolation_source_stamps[2][3].toNSec()))) << ','
            << (UWB_TIME_ALIGNMENT_MODE == "latest_past" ? "not_applicable" :
                (std::to_string(correction.interpolation_source_ranges_m[0][0]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[0][1]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[0][2]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[0][3]) + "|" +
                 std::to_string(correction.interpolation_source_ranges_m[1][0]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[1][1]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[1][2]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[1][3]) + "|" +
                 std::to_string(correction.interpolation_source_ranges_m[2][0]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[2][1]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[2][2]) + ";" +
                 std::to_string(correction.interpolation_source_ranges_m[2][3]))) << ','
            /* The legacy cubic columns above are explicitly not applicable in latest_past. */
            /* Remaining correction fields retain their existing semantics. */
            << correction.delta_p_map.x() << ','
            << correction.delta_p_map.y() << ',' << correction.delta_p_vins.x() << ','
            << correction.delta_p_vins.y() << ',' << correction.initial_cost << ','
            << correction.final_cost << ',' << (correction.success ? 1 : 0) << ','
            << correction.reason << ',' << correction.vio_position.x() << ','
            << correction.vio_position.y() << ',' << correction.vio_position.z() << ','
            << published_correction.corrected_position.x() << ','
            << published_correction.corrected_position.y() << ','
            << published_correction.corrected_position.z() << ','
            << preview_output.published_delta_p_vins.x() << ','
            << preview_output.published_delta_p_vins.y() << ','
            << UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT << ','
            << (preview_output.rate_limited ? 1 : 0) << ','
            << preview_output.state << ','
            << preview_output.distance_to_accepted_solution_m << '\n';
    return preview_output;
}

void recordUwbWritebackNextOptimization()
{
    auto &probe = estimator.uwb_writeback_probe;
    if (!probe.completed) return;
    if (uwb_writeback_optimization_csv.is_open())
    {
        const Eigen::Vector2d baseline =
            probe.position_after_writeback.head<2>() - probe.applied_delta_vins;
        const Eigen::Vector2d after_delta =
            probe.position_after_optimization.head<2>() - baseline;
        const double denominator = probe.applied_delta_vins.squaredNorm();
        const double retained_projection = denominator > 0.0 ?
            after_delta.dot(probe.applied_delta_vins) / denominator : 0.0;
        uwb_writeback_optimization_csv << std::fixed << std::setprecision(9)
            << probe.generation << ',' << probe.target_stamp.toNSec() << ','
            << probe.next_image_stamp.toNSec() << ',' << probe.matched_index << ','
            << probe.applied_delta_vins.x() << ',' << probe.applied_delta_vins.y() << ','
            << probe.position_after_writeback.x() << ','
            << probe.position_after_writeback.y() << ','
            << probe.position_before_optimization.x() << ','
            << probe.position_before_optimization.y() << ','
            << probe.position_after_optimization.x() << ','
            << probe.position_after_optimization.y() << ','
            << retained_projection << ',' << (probe.has_prior ? 1 : 0) << ','
            << probe.prior_residual_norm_before << ','
            << probe.prior_residual_norm_after << '\n';
    }
    probe.completed = false;
}

void uwb_map_transform_callback(const vins_estimator::UWBMapTransformConstPtr &message)
{
    if (!message || !uwb_external_corrector) return;
    std::lock_guard<std::mutex> estimator_lock(m_estimator);
    const uint64_t previous_generation = uwb_external_corrector->generation();
    if (!message->valid || !message->frozen)
    {
        if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 && estimator.uwb_range_ever_used)
            estimator.uwb_range_requires_reset = true;
        clearUwbBuffer(); clearUwbHistory();
        uwb_external_corrector->invalidateMapTransform(message->generation);
        if (uwb_preview_rate_limiter) uwb_preview_rate_limiter->reset();
        if (uwb_writeback_experiment) uwb_writeback_experiment->reset();
        estimator.uwb_writeback_probe.pending = false;
        estimator.uwb_range_constraints.reset();
        recordUwbRangeFactorLifecycle("d_invalid", message->header.stamp.toNSec(),
                                      message->generation,
                                      estimator.uwb_range_requires_reset ? "external_restart_required" : "no_prior_to_clear");
        if (estimator.uwb_range_requires_reset)
            ROS_ERROR("UWB range-factor experiment halted until estimator reset: D invalidated after factors entered VINS");
        ROS_WARN("Invalidated UWB map transform generation %llu",
                 (unsigned long long)message->generation);
        return;
    }
    UwbMapTransform transform;
    transform.generation = message->generation; transform.valid = message->valid;
    transform.frozen = message->frozen; transform.scale = message->scale;
    transform.yaw_rad = message->yaw_rad;
    transform.translation = Eigen::Vector2d(message->translation_x_m, message->translation_y_m);
    transform.freeze_timestamp_ns = message->freeze_timestamp_ns;
    std::string reason;
    if (!uwb_external_corrector->updateMapTransform(transform, &reason))
    { ROS_ERROR("Rejected UWB map transform: %s", reason.c_str()); return; }
    if (previous_generation != transform.generation)
    {
        if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 && estimator.uwb_range_ever_used)
            estimator.uwb_range_requires_reset = true;
        clearUwbBuffer(); clearUwbHistory();
        if (uwb_preview_rate_limiter) uwb_preview_rate_limiter->reset();
        if (uwb_writeback_experiment) uwb_writeback_experiment->reset();
        estimator.uwb_writeback_probe.pending = false;
        estimator.uwb_range_constraints.reset();
        recordUwbRangeFactorLifecycle("generation_changed", message->header.stamp.toNSec(),
                                      transform.generation,
                                      estimator.uwb_range_requires_reset ? "external_restart_required" : "no_prior_to_clear");
    }
    if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0)
    {
        if (estimator.uwb_range_requires_reset)
        {
            ROS_ERROR("UWB range-factor experiment rejects new D before estimator reset");
            return;
        }
        UwbFrozenMapFrame frame;
        frame.generation = transform.generation;
        frame.scale = transform.scale;
        frame.yaw_rad = transform.yaw_rad;
        frame.translation = transform.translation;
        frame.freeze_timestamp_ns = transform.freeze_timestamp_ns;
        if (!estimator.uwb_range_constraints.freeze(frame))
            ROS_ERROR("Rejected UWB range-factor transform generation=%llu",
                      static_cast<unsigned long long>(frame.generation));
    }
    ROS_INFO("Accepted frozen UWB map transform generation=%llu scale=%.12f yaw=%.12f t=[%.9f,%.9f]",
             (unsigned long long)transform.generation, transform.scale, transform.yaw_rad,
             transform.translation.x(), transform.translation.y());
}

void restart_callback(const std_msgs::BoolConstPtr &restart_msg)
{
    if (restart_msg->data == true)
    {
        ROS_WARN("restart the estimator!");
        m_buf.lock();
        while(!feature_buf.empty())
            feature_buf.pop();
        while(!imu_buf.empty())
            imu_buf.pop();
        m_buf.unlock();
        if (USE_UWB != 0)
        {
            clearUwbBuffer();
            clearUwbHistory();
            clearUwbStatistics();
            clearUwbAssociationStatistics();
            clearUwbSelectionStatistics();
        }
        m_estimator.lock();
        estimator.clearState();
        estimator.setParameter();
        uwb_range_blocked_image_count = 0;
        recordUwbRangeFactorLifecycle("external_restart_cleared", 0, 0, "estimator_clearState");
        if (uwb_external_corrector)
            uwb_external_corrector->reset();
        if (uwb_preview_rate_limiter)
            uwb_preview_rate_limiter->reset();
        if (uwb_writeback_experiment)
            uwb_writeback_experiment->reset();
        estimator.uwb_writeback_probe.pending = false;
        m_estimator.unlock();
        current_time = -1;
        last_imu_t = 0;
    }
    return;
}

void relocalization_callback(const sensor_msgs::PointCloudConstPtr &points_msg)
{
    //printf("relocalization callback! \n");
    m_buf.lock();
    relo_buf.push(points_msg);
    m_buf.unlock();
}

// thread: visual-inertial odometry
void process()
{
    while (true)
    {
        std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;
        std::unique_lock<std::mutex> lk(m_buf);
        con.wait(lk, [&]
                 {
            return (measurements = getMeasurements()).size() != 0 ||
                   !measurement_process_running.load();
                 });
        if (measurements.empty() && !measurement_process_running.load())
            break;
        lk.unlock();
        m_estimator.lock();
        for (auto &measurement : measurements)
        {
            if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
                estimator.uwb_range_requires_reset)
            {
                ++uwb_range_blocked_image_count;
                recordUwbRangeFactorLifecycle("image_skipped_reset_required",
                    measurement.second->header.stamp.toNSec(),
                    uwb_external_corrector ? uwb_external_corrector->generation() : 0,
                    "external_restart_required");
                ROS_ERROR_THROTTLE(5.0, "Skipping VINS images until reset clears marginalized UWB constraints");
                continue;
            }
            auto img_msg = measurement.second;
            std::unique_ptr<UwbSelectedMeasurementSet> selected_uwb_measurements;
            bool uwb_external_gate_allows_current_image = false;
            if (USE_UWB != 0)
            {
                const double current_image_stamp_s = img_msg->header.stamp.toSec();
                const UwbExternalGateDecision gate_decision =
                    evaluateUwbExternalGate(current_image_stamp_s);
                if (gate_decision == UwbExternalGateDecision::WAITING)
                {
                    ROS_INFO_THROTTLE(5.0,
                                      "UWB external correction waiting for configured start stamp: start_stamp_s=%.9f current_image_stamp_s=%.9f",
                                      UWB_EXTERNAL_CORRECTION_START_STAMP_S,
                                      current_image_stamp_s);
                }
                else
                {
                    uwb_external_gate_allows_current_image = true;
                    if (gate_decision == UwbExternalGateDecision::JUST_ACTIVATED)
                    {
                        if (uwb_external_corrector)
                            uwb_external_corrector->reset();
                        if (uwb_preview_rate_limiter)
                            uwb_preview_rate_limiter->reset();
                        if (uwb_writeback_experiment)
                            uwb_writeback_experiment->reset();
                        estimator.uwb_writeback_probe.pending = false;
                        ROS_INFO("UWB external correction activated: start_stamp_s=%.9f image_stamp_s=%.9f diagnostic_only=%d",
                                 UWB_EXTERNAL_CORRECTION_START_STAMP_S,
                                 current_image_stamp_s,
                                 UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY);
                    }
                }
            }
            double img_t = img_msg->header.stamp.toSec() + estimator.td;
            double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;
            for (auto &imu_msg : measurement.first)
            {
                double t = imu_msg->header.stamp.toSec();
                if (t <= img_t)
                { 
                    if (current_time < 0)
                        current_time = t;
                    double dt = t - current_time;
                    ROS_ASSERT(dt >= 0);
                    current_time = t;
                    dx = imu_msg->linear_acceleration.x;
                    dy = imu_msg->linear_acceleration.y;
                    dz = imu_msg->linear_acceleration.z;
                    rx = imu_msg->angular_velocity.x;
                    ry = imu_msg->angular_velocity.y;
                    rz = imu_msg->angular_velocity.z;
                    estimator.processIMU(dt, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("imu: dt:%f a: %f %f %f w: %f %f %f\n",dt, dx, dy, dz, rx, ry, rz);

                }
                else
                {
                    double dt_1 = img_t - current_time;
                    double dt_2 = t - img_t;
                    current_time = img_t;
                    ROS_ASSERT(dt_1 >= 0);
                    ROS_ASSERT(dt_2 >= 0);
                    ROS_ASSERT(dt_1 + dt_2 > 0);
                    double w1 = dt_2 / (dt_1 + dt_2);
                    double w2 = dt_1 / (dt_1 + dt_2);
                    dx = w1 * dx + w2 * imu_msg->linear_acceleration.x;
                    dy = w1 * dy + w2 * imu_msg->linear_acceleration.y;
                    dz = w1 * dz + w2 * imu_msg->linear_acceleration.z;
                    rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
                    ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
                    rz = w1 * rz + w2 * imu_msg->angular_velocity.z;
                    estimator.processIMU(dt_1, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("dimu: dt:%f a: %f %f %f w: %f %f %f\n",dt_1, dx, dy, dz, rx, ry, rz);
                }
            }

            // set relocalization frame
            sensor_msgs::PointCloudConstPtr relo_msg = NULL;
            while (!relo_buf.empty())
            {
                relo_msg = relo_buf.front();
                relo_buf.pop();
            }
            if (relo_msg != NULL)
            {
                vector<Vector3d> match_points;
                double frame_stamp = relo_msg->header.stamp.toSec();
                for (unsigned int i = 0; i < relo_msg->points.size(); i++)
                {
                    Vector3d u_v_id;
                    u_v_id.x() = relo_msg->points[i].x;
                    u_v_id.y() = relo_msg->points[i].y;
                    u_v_id.z() = relo_msg->points[i].z;
                    match_points.push_back(u_v_id);
                }
                Vector3d relo_t(relo_msg->channels[0].values[0], relo_msg->channels[0].values[1], relo_msg->channels[0].values[2]);
                Quaterniond relo_q(relo_msg->channels[0].values[3], relo_msg->channels[0].values[4], relo_msg->channels[0].values[5], relo_msg->channels[0].values[6]);
                Matrix3d relo_r = relo_q.toRotationMatrix();
                int frame_index;
                frame_index = relo_msg->channels[0].values[7];
                estimator.setReloFrame(frame_stamp, frame_index, match_points, relo_t, relo_r);
            }

            ROS_DEBUG("processing vision data with stamp %f \n", img_msg->header.stamp.toSec());

            TicToc t_s;
            map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> image;
            for (unsigned int i = 0; i < img_msg->points.size(); i++)
            {
                int v = img_msg->channels[0].values[i] + 0.5;
                int feature_id = v / NUM_OF_CAM;
                int camera_id = v % NUM_OF_CAM;
                double x = img_msg->points[i].x;
                double y = img_msg->points[i].y;
                double z = img_msg->points[i].z;
                double p_u = img_msg->channels[1].values[i];
                double p_v = img_msg->channels[2].values[i];
                double velocity_x = img_msg->channels[3].values[i];
                double velocity_y = img_msg->channels[4].values[i];
                ROS_ASSERT(z == 1);
                Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
                xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
                image[feature_id].emplace_back(camera_id,  xyz_uv_velocity);
            }
            const uint64_t system_reboot_count_before = estimator.system_reboot_count;
            estimator.processImage(image, img_msg->header);
            if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
                uwb_range_factor_events_csv)
            {
                const auto &probe = estimator.uwb_range_probe;
                for (const auto &event : probe.factor_events)
                    uwb_range_factor_events_csv << std::fixed << std::setprecision(9)
                        << probe.generation << ',' << probe.optimization_timestamp_ns << ','
                        << event.target_timestamp_ns << ',' << event.source_timestamp_ns << ','
                        << event.responder_id << ',' << event.state_index << ','
                        << event.disposition << ',' << event.position_before.x() << ','
                        << event.position_before.y() << ',' << event.position_after.x() << ','
                        << event.position_after.y() << ',' << event.residual_before_m << ','
                        << event.residual_after_m << '\n';
                uwb_range_factor_events_csv.flush();
            }
            if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
                uwb_range_factor_rebase_csv)
            {
                const auto &probe = estimator.uwb_range_probe;
                for (const auto &event : probe.factor_events)
                {
                    if (event.measured_range_m <= 0.0) continue;
                    const auto &r = probe.rebase_rotation;
                    const auto &t = probe.rebase_translation;
                    const auto &d = probe.frozen_frame;
                    uwb_range_factor_rebase_csv << std::fixed << std::setprecision(12)
                        << probe.generation << ',' << probe.optimization_timestamp_ns << ','
                        << event.target_timestamp_ns << ',' << event.source_timestamp_ns << ','
                        << event.responder_id << ',' << event.state_index << ','
                        << event.measured_range_m << ',' << event.anchor_map.x() << ','
                        << event.anchor_map.y() << ',' << event.anchor_map.z() << ','
                        << event.lever_map.x() << ',' << event.lever_map.y() << ','
                        << event.lever_map.z() << ',' << UWB_TAG_HEIGHT_M << ','
                        << UWB_RANGE_SIGMA_M << ',' << d.scale << ',' << d.yaw_rad << ','
                        << d.translation.x() << ',' << d.translation.y() << ','
                        << event.ceres_position_after.x() << ','
                        << event.ceres_position_after.y() << ','
                        << event.ceres_position_after.z() << ','
                        << event.position_after.x() << ',' << event.position_after.y() << ','
                        << event.position_after.z() << ','
                        << r(0,0) << ',' << r(0,1) << ',' << r(0,2) << ','
                        << r(1,0) << ',' << r(1,1) << ',' << r(1,2) << ','
                        << r(2,0) << ',' << r(2,1) << ',' << r(2,2) << ','
                        << t.x() << ',' << t.y() << ',' << t.z() << ','
                        << (probe.rebase_special_rotation ? 1 : 0) << ','
                        << event.predicted_range_ceres_m << ','
                        << event.predicted_range_ps_m << ','
                        << event.residual_after_m << ',' << event.residual_ps_m << '\n';
                }
                uwb_range_factor_rebase_csv.flush();
            }
            if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
                estimator.uwb_range_probe.completed && uwb_range_factor_experiment_csv)
            {
                const auto &probe = estimator.uwb_range_probe;
                uwb_range_factor_experiment_csv << std::fixed << std::setprecision(9)
                    << probe.generation << ',' << probe.target_timestamp_ns << ','
                    << probe.optimization_timestamp_ns << ',' << probe.matched_state_index << ','
                    << probe.factor_count << ',' << probe.factors_entering_prior << ','
                    << probe.source_identities << ','
                    << probe.position_before.x() << ',' << probe.position_before.y() << ','
                    << probe.position_after.x() << ',' << probe.position_after.y() << ','
                    << probe.initial_cost << ',' << probe.final_cost << '\n';
            }
            recordUwbWritebackNextOptimization();
            const bool system_rebooted_this_image =
                estimator.system_reboot_count != system_reboot_count_before;

            if (system_rebooted_this_image)
            {
                uwb_range_blocked_image_count = 0;
                recordUwbRangeFactorLifecycle("internal_reboot_cleared",
                    img_msg->header.stamp.toNSec(), 0, "estimator_clearState");
                std_msgs::Header reboot_event = img_msg->header;
                reboot_event.seq = static_cast<uint32_t>(estimator.system_reboot_count);
                reboot_event.frame_id.clear();
                pub_internal_reboot.publish(reboot_event);
                ROS_WARN("Published internal reboot event: seq=%u stamp=%.9f",
                         reboot_event.seq, reboot_event.stamp.toSec());
            }

            if (USE_UWB != 0 && system_rebooted_this_image)
            {
                clearUwbBuffer();
                clearUwbHistory();
                if (uwb_external_corrector)
                    uwb_external_corrector->reset();
                if (uwb_preview_rate_limiter)
                    uwb_preview_rate_limiter->reset();
                if (uwb_writeback_experiment)
                    uwb_writeback_experiment->reset();
                estimator.uwb_writeback_probe.pending = false;
                estimator.uwb_range_constraints.reset();
                recordUwbExternalSystemRebootReset();
                ROS_WARN("VINS internal system reboot detected; cleared UWB external correction state");
            }
            else if (USE_UWB != 0 && uwb_external_gate_allows_current_image &&
                     estimator.solver_flag != Estimator::SolverFlag::NON_LINEAR)
            {
                recordUwbExternalEstimatorNotInitializedSkip();
            }

            if (USE_UWB_INTERNAL_CORRECTION != 0 && uwb_external_gate_allows_current_image &&
                !system_rebooted_this_image &&
                estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            {
                const ros::Time target_stamp = estimator.Headers[WINDOW_SIZE].stamp;
                const std::vector<UwbAlignedMeasurement> aligned_uwb_measurements =
                    associateUwbMeasurements(target_stamp,
                                             UWB_TIME_ASSOCIATION_MAX_AGE_S,
                                             estimator.td);
                selected_uwb_measurements.reset(new UwbSelectedMeasurementSet());
                if (!selectThreeNearestUwbMeasurements(
                        aligned_uwb_measurements, selected_uwb_measurements.get()))
                    selected_uwb_measurements.reset();
                if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
                    selected_uwb_measurements && estimator.uwb_range_constraints.active())
                {
                    for (const auto &measurement : selected_uwb_measurements->measurements)
                    {
                        if (!measurement.source || measurement.source->range_status != 0 ||
                            measurement.source_stamp != measurement.source->header.stamp ||
                            measurement.time_alignment_mode != "latest_past" ||
                            measurement.aligned_range_m != measurement.source->precision_range_m)
                            continue;
                        UwbRawRangeObservation observation;
                        observation.target_timestamp_ns = target_stamp.toNSec();
                        observation.source_timestamp_ns = measurement.source_stamp.toNSec();
                        observation.responder_id = measurement.responder_id;
                        observation.measured_range_m = measurement.source->precision_range_m;
                        observation.lever_map = UwbExternalCorrector::leverInMap(
                            Eigen::Quaterniond(estimator.Rs[WINDOW_SIZE]), P_UWB_IMU,
                            estimator.uwb_range_constraints.frame().yaw_rad);
                        estimator.uwb_range_constraints.enqueue(
                            observation, UWB_TIME_ASSOCIATION_MAX_AGE_S);
                    }
                }
            }

            if (USE_UWB_INTERNAL_CORRECTION != 0 && uwb_external_gate_allows_current_image &&
                !system_rebooted_this_image && uwb_external_corrector &&
                estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            {
                UwbExternalCorrectionOutput correction_output;
                correction_output.image_header = estimator.Headers[WINDOW_SIZE];
                correction_output.target_stamp = estimator.Headers[WINDOW_SIZE].stamp;
                correction_output.vio_position = estimator.Ps[WINDOW_SIZE];
                correction_output.corrected_position = estimator.Ps[WINDOW_SIZE];
                correction_output.vio_orientation = Eigen::Quaterniond(estimator.Rs[WINDOW_SIZE]);
                correction_output.vio_velocity = estimator.Vs[WINDOW_SIZE];
                correction_output.generation = uwb_external_corrector->generation();
                correction_output.reason = "fewer_than_three_aligned_responders";
                if (selected_uwb_measurements)
                {
                UwbExternalCorrectionInput correction_input;
                correction_input.image_header = estimator.Headers[WINDOW_SIZE];
                correction_input.target_stamp = selected_uwb_measurements->target_stamp;
                correction_input.vio_position = estimator.Ps[WINDOW_SIZE];
                correction_input.vio_orientation = Eigen::Quaterniond(estimator.Rs[WINDOW_SIZE]);
                correction_input.vio_velocity = estimator.Vs[WINDOW_SIZE];
                correction_input.selected_measurements = *selected_uwb_measurements;
                    uwb_external_corrector->process(correction_input, &correction_output);
                }
                const UwbPreviewRateLimitOutput preview_output =
                    publishUwbInternalDiagnostic(correction_output);
                if (UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT != 0 &&
                    uwb_writeback_experiment && correction_output.success &&
                    uwb_external_corrector->hasUsableMapTransform() &&
                    correction_output.generation == uwb_external_corrector->generation() &&
                    estimator.Headers[WINDOW_SIZE - 1].stamp == correction_output.target_stamp &&
                    estimator.Headers[WINDOW_SIZE].stamp == correction_output.target_stamp)
                {
                    const Eigen::Vector3d previous_before = estimator.Ps[WINDOW_SIZE - 1];
                    const Eigen::Vector3d latest_before = estimator.Ps[WINDOW_SIZE];
                    const Eigen::Vector3d last_p_before = estimator.last_P;
                    const Eigen::Vector3d key_previous =
                        estimator.key_poses.size() > WINDOW_SIZE - 1 ?
                        estimator.key_poses[WINDOW_SIZE - 1] : Eigen::Vector3d::Zero();
                    const Eigen::Vector3d key_latest =
                        estimator.key_poses.size() > WINDOW_SIZE ?
                        estimator.key_poses[WINDOW_SIZE] : Eigen::Vector3d::Zero();
                    if (uwb_writeback_experiment->apply(
                            true, correction_output.generation,
                            correction_output.target_stamp.toNSec(),
                            correction_output.delta_p_vins,
                            &estimator.Ps[WINDOW_SIZE - 1], &estimator.Ps[WINDOW_SIZE]))
                    {
                        auto &probe = estimator.uwb_writeback_probe;
                        probe = Estimator::UwbWritebackPropagationProbe();
                        probe.pending = true;
                        probe.generation = correction_output.generation;
                        probe.target_stamp = correction_output.target_stamp;
                        probe.applied_delta_vins = correction_output.delta_p_vins;
                        probe.position_after_writeback = estimator.Ps[WINDOW_SIZE - 1];
                        if (uwb_writeback_events_csv.is_open())
                            uwb_writeback_events_csv << std::fixed << std::setprecision(9)
                                << correction_output.generation << ','
                                << correction_output.target_stamp.toNSec() << ','
                                << correction_output.delta_p_map.x() << ','
                                << correction_output.delta_p_map.y() << ','
                                << correction_output.delta_p_vins.x() << ','
                                << correction_output.delta_p_vins.y() << ','
                                << preview_output.published_delta_p_vins.x() << ','
                                << preview_output.published_delta_p_vins.y() << ','
                                << previous_before.x() << ',' << previous_before.y() << ','
                                << previous_before.z() << ','
                                << estimator.Ps[WINDOW_SIZE - 1].x() << ','
                                << estimator.Ps[WINDOW_SIZE - 1].y() << ','
                                << estimator.Ps[WINDOW_SIZE - 1].z() << ','
                                << latest_before.x() << ',' << latest_before.y() << ','
                                << latest_before.z() << ','
                                << estimator.Ps[WINDOW_SIZE].x() << ','
                                << estimator.Ps[WINDOW_SIZE].y() << ','
                                << estimator.Ps[WINDOW_SIZE].z() << ','
                                << key_previous.x() << ',' << key_previous.y() << ','
                                << key_latest.x() << ',' << key_latest.y() << ','
                                << last_p_before.x() << ',' << last_p_before.y() << '\n';
                    }
                }
            }

            double whole_t = t_s.toc();
            printStatistics(estimator, whole_t);
            std_msgs::Header header = img_msg->header;
            header.frame_id = "world";

            pubOdometry(estimator, header);
            pubKeyPoses(estimator, header);
            pubCameraPose(estimator, header);
            pubPointCloud(estimator, header);
            pubTF(estimator, header);
            pubKeyframe(estimator);
            if (relo_msg != NULL)
                pubRelocalization(estimator);
            //ROS_ERROR("end: %f, at %f", img_msg->header.stamp.toSec(), ros::Time::now().toSec());
        }
        m_estimator.unlock();
        m_buf.lock();
        m_state.lock();
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            update();
        m_state.unlock();
        m_buf.unlock();
    }
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "vins_estimator");
    ros::NodeHandle n("~");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);
    readParameters(n);
    if (UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR)
    {
        ROS_FATAL("Invalid UWB time alignment configuration; estimator startup aborted");
        return 1;
    }
    estimator.setParameter();
#ifdef EIGEN_DONT_PARALLELIZE
    ROS_DEBUG("EIGEN_DONT_PARALLELIZE");
#endif
    ROS_WARN("waiting for image and imu...");

    registerPub(n);
    pub_internal_reboot = n.advertise<std_msgs::Header>("internal_reboot", 10, false);

    ros::Subscriber sub_imu = n.subscribe(IMU_TOPIC, 2000, imu_callback, ros::TransportHints().tcpNoDelay());
    ros::Subscriber sub_image = n.subscribe("/feature_tracker/feature", 2000, feature_callback);
    ros::Subscriber sub_restart = n.subscribe("/feature_tracker/restart", 2000, restart_callback);
    ros::Subscriber sub_relo_points = n.subscribe("/pose_graph/match_points", 2000, relocalization_callback);
    ros::Subscriber sub_uwb;
    ros::Subscriber sub_uwb_map_transform;
    ros::WallTimer uwb_consumer_timer;
    if (USE_UWB != 0)
    {
        initializeUwbExternalGate();
        UwbCorrectorConfig corrector_config;
        corrector_config.range_sigma_m = UWB_RANGE_SIGMA_M;
        corrector_config.prior_sigma_x_m = UWB_PRIOR_SIGMA_X_M;
        corrector_config.prior_sigma_y_m = UWB_PRIOR_SIGMA_Y_M;
        corrector_config.smooth_sigma_x_m = UWB_SMOOTH_SIGMA_X_M;
        corrector_config.smooth_sigma_y_m = UWB_SMOOTH_SIGMA_Y_M;
        corrector_config.huber_delta_m = UWB_HUBER_DELTA_M;
        corrector_config.max_abs_dp_m = UWB_MAX_ABS_DP_M;
        corrector_config.max_adjacent_dp_change_m = UWB_MAX_ADJACENT_DP_CHANGE_M;
        corrector_config.tag_height_m = UWB_TAG_HEIGHT_M;
        corrector_config.max_age_s = UWB_TIME_ASSOCIATION_MAX_AGE_S;
        uwb_external_corrector.reset(new UwbExternalCorrector(
            UWB_ANCHORS, P_UWB_IMU, corrector_config));
        uwb_preview_rate_limiter.reset(new UwbPreviewRateLimiter(
            UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT != 0,
            UwbPreviewRateLimiter::kValidatedRateLimitMps,
            UwbPreviewRateLimiter::kContinuityGapS));
        uwb_writeback_experiment.reset(new UwbWritebackPropagationExperiment());
        uwb_writeback_experiment->setEnabled(
            UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT != 0);
        if (USE_UWB_INTERNAL_CORRECTION != 0)
        {
            pub_uwb_internal_baseline_odometry = n.advertise<nav_msgs::Odometry>(
                "/vins_estimator/uwb_internal_baseline_odometry", 1000);
            pub_uwb_internal_preview_odometry = n.advertise<nav_msgs::Odometry>(
                "/vins_estimator/uwb_internal_preview_odometry", 1000);
            sub_uwb_map_transform = n.subscribe(
                "/vins_estimator/uwb_map_transform", 10, uwb_map_transform_callback);
            std::string csv_path = VINS_RESULT_PATH;
            const std::string suffix = "vins_result_no_loop.csv";
            if (csv_path.size() >= suffix.size())
                csv_path.replace(csv_path.size() - suffix.size(), suffix.size(),
                                 "uwb_internal_correction_diagnostic.csv");
            uwb_internal_diagnostic_csv.open(csv_path, std::ios::out | std::ios::trunc);
            if (!uwb_internal_diagnostic_csv.is_open())
                ROS_ERROR("Failed to open UWB internal diagnostic CSV '%s'", csv_path.c_str());
            else
                uwb_internal_diagnostic_csv << "target_timestamp_ns,time_alignment_mode,generation,scale,yaw_rad,translation_x_m,translation_y_m,responder_ids,source_timestamps_ns,source_ages_s,aligned_ranges_m,interpolation_source_timestamps_ns,interpolation_source_ranges_m,dp_map_x,dp_map_y,dp_vins_x,dp_vins_y,initial_cost,final_cost,accepted,reason,baseline_x,baseline_y,baseline_z,preview_x,preview_y,preview_z,published_dp_vins_x,published_dp_vins_y,preview_accept_rate_limit_enabled,preview_rate_limited,preview_rate_limit_state,published_to_accepted_dp_distance_m\n";
            if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0)
            {
                const std::string suffix = "uwb_internal_correction_diagnostic.csv";
                const std::string stem = csv_path.substr(0, csv_path.size() - suffix.size());
                uwb_range_factor_experiment_csv.open(
                    stem + "uwb_internal_range_factor_experiment.csv", std::ios::out | std::ios::trunc);
                if (!uwb_range_factor_experiment_csv)
                {
                    ROS_FATAL("Cannot open UWB range-factor experiment CSV");
                    return 1;
                }
                uwb_range_factor_experiment_csv << "generation,target_timestamp_ns,optimization_timestamp_ns,matched_state_index,factor_count,factors_entering_prior,source_identities,position_before_x,position_before_y,position_after_x,position_after_y,initial_cost,final_cost\n";
                uwb_range_factor_events_csv.open(
                    stem + "uwb_internal_range_factor_events.csv", std::ios::out | std::ios::trunc);
                uwb_range_factor_lifecycle_csv.open(
                    stem + "uwb_internal_range_factor_lifecycle.csv", std::ios::out | std::ios::trunc);
                if (!uwb_range_factor_events_csv || !uwb_range_factor_lifecycle_csv)
                {
                    ROS_FATAL("Cannot open UWB range-factor event CSVs");
                    return 1;
                }
                uwb_range_factor_events_csv << "generation,optimization_timestamp_ns,target_timestamp_ns,source_timestamp_ns,responder_id,state_index,disposition,position_before_x,position_before_y,position_after_x,position_after_y,residual_before_m,residual_after_m\n";
                uwb_range_factor_lifecycle_csv << "event,wall_time_ns,image_timestamp_ns,generation,requires_reset,blocked_image_count,detail\n";
                uwb_range_factor_rebase_csv.open(
                    stem + "uwb_internal_range_factor_rebase_comparison.csv",
                    std::ios::out | std::ios::trunc);
                if (!uwb_range_factor_rebase_csv)
                {
                    ROS_FATAL("Cannot open UWB range-factor rebase comparison CSV");
                    return 1;
                }
                uwb_range_factor_rebase_csv << "generation,optimization_timestamp_ns,target_timestamp_ns,source_timestamp_ns,responder_id,state_index,measured_range_m,anchor_x_m,anchor_y_m,anchor_z_m,lever_map_x_m,lever_map_y_m,lever_map_z_m,tag_height_m,range_sigma_m,d_scale,d_yaw_rad,d_translation_x_m,d_translation_y_m,ceres_pose_x,ceres_pose_y,ceres_pose_z,ps_pose_x,ps_pose_y,ps_pose_z,rot_diff_00,rot_diff_01,rot_diff_02,rot_diff_10,rot_diff_11,rot_diff_12,rot_diff_20,rot_diff_21,rot_diff_22,rebase_translation_x,rebase_translation_y,rebase_translation_z,special_rotation_branch,predicted_range_ceres_m,predicted_range_ps_m,residual_ceres_m,residual_ps_m\n";
            }
            if (UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT != 0)
            {
                const std::string diagnostic_suffix = "uwb_internal_correction_diagnostic.csv";
                if (csv_path.size() < diagnostic_suffix.size() ||
                    csv_path.compare(csv_path.size() - diagnostic_suffix.size(),
                                     diagnostic_suffix.size(), diagnostic_suffix) != 0)
                {
                    ROS_FATAL("Cannot derive UWB writeback experiment CSV paths");
                    return 1;
                }
                const std::string stem = csv_path.substr(
                    0, csv_path.size() - diagnostic_suffix.size());
                uwb_writeback_events_csv.open(
                    stem + "uwb_internal_writeback_events.csv", std::ios::out | std::ios::trunc);
                uwb_writeback_optimization_csv.open(
                    stem + "uwb_internal_writeback_next_optimization.csv",
                    std::ios::out | std::ios::trunc);
                if (!uwb_writeback_events_csv || !uwb_writeback_optimization_csv)
                {
                    ROS_FATAL("Cannot open UWB writeback experiment CSV files");
                    return 1;
                }
                uwb_writeback_events_csv << "generation,target_timestamp_ns,raw_dp_map_x,raw_dp_map_y,raw_dp_vins_x,raw_dp_vins_y,published_preview_dp_vins_x,published_preview_dp_vins_y,ps9_before_x,ps9_before_y,ps9_before_z,ps9_after_x,ps9_after_y,ps9_after_z,ps10_before_x,ps10_before_y,ps10_before_z,ps10_after_x,ps10_after_y,ps10_after_z,key_pose9_x,key_pose9_y,key_pose10_x,key_pose10_y,last_p_x,last_p_y\n";
                uwb_writeback_optimization_csv << "generation,target_timestamp_ns,next_image_timestamp_ns,matched_state_index,applied_dp_vins_x,applied_dp_vins_y,position_after_writeback_x,position_after_writeback_y,next_optimization_before_x,next_optimization_before_y,next_optimization_after_x,next_optimization_after_y,retained_projection_fraction,has_prior,prior_residual_norm_before,prior_residual_norm_after\n";
            }
        }
        sub_uwb = n.subscribe(UWB_TOPIC, static_cast<uint32_t>(UWB_BUFFER_CAPACITY), uwb_callback);
        uwb_consumer_timer = n.createWallTimer(ros::WallDuration(0.02), uwb_consumer_timer_callback);
        ROS_INFO("Subscribing to UWB topic '%s' with buffer capacity %d; internal=%d diagnostic_only=%d writeback=%d writeback_experiment=%d preview_accept_rate_limit=%d preview_rate_mps=%.4f preview_gap_s=%.6f time_alignment_mode=%s",
                 UWB_TOPIC.c_str(), UWB_BUFFER_CAPACITY,
                 USE_UWB_INTERNAL_CORRECTION,
                 UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY,
                 UWB_INTERNAL_CORRECTION_WRITEBACK,
                 UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT,
                 UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT,
                 UwbPreviewRateLimiter::kValidatedRateLimitMps,
                 UwbPreviewRateLimiter::kContinuityGapS,
                 UWB_TIME_ALIGNMENT_MODE.c_str());
    }

    std::thread measurement_process{process};
    ros::spin();

    measurement_process_running.store(false);
    con.notify_all();
    if (measurement_process.joinable())
        measurement_process.join();

    if (USE_UWB != 0)
    {
        uwb_consumer_timer.stop();
        consumeUwbMeasurements();
        logFinalUwbStatistics();
        logFinalUwbExternalGateStatistics();
        if (uwb_external_corrector)
            uwb_external_corrector->logFinalStatistics();
        if (uwb_internal_diagnostic_csv.is_open())
            uwb_internal_diagnostic_csv.close();
        if (uwb_writeback_events_csv.is_open()) uwb_writeback_events_csv.close();
        if (uwb_writeback_optimization_csv.is_open())
            uwb_writeback_optimization_csv.close();
        if (uwb_range_factor_experiment_csv.is_open()) uwb_range_factor_experiment_csv.close();
        if (uwb_range_factor_events_csv.is_open()) uwb_range_factor_events_csv.close();
        if (uwb_range_factor_lifecycle_csv.is_open()) uwb_range_factor_lifecycle_csv.close();
        if (uwb_range_factor_rebase_csv.is_open()) uwb_range_factor_rebase_csv.close();
    }

    return 0;
}
