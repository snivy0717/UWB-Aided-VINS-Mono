#include "parameters.h"
#include <cmath>
#include <limits>

double INIT_DEPTH;
double MIN_PARALLAX;
double ACC_N, ACC_W;
double GYR_N, GYR_W;

std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;

Eigen::Vector3d G{0.0, 0.0, 9.8};

double BIAS_ACC_THRESHOLD;
double BIAS_GYR_THRESHOLD;
double SOLVER_TIME;
int NUM_ITERATIONS;
int ESTIMATE_EXTRINSIC;
int ESTIMATE_TD;
int ROLLING_SHUTTER;
std::string EX_CALIB_RESULT_PATH;
std::string VINS_RESULT_PATH;
std::string IMU_TOPIC;
int USE_UWB = 0;
std::string UWB_TOPIC = "";
int UWB_BUFFER_CAPACITY = 0;
double UWB_TIME_ASSOCIATION_MAX_AGE_S = 0.0;
std::string UWB_CALIB_PATH = "";
std::string UWB_CORRECTED_ODOMETRY_TOPIC = "";
int UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY = 0;
double UWB_EXTERNAL_CORRECTION_START_STAMP_S = 0.0;
int USE_UWB_INTERNAL_CORRECTION = 0;
int UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY = 1;
int UWB_INTERNAL_CORRECTION_WRITEBACK = 0;
int UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT = 0;
int UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT = 0;
int UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = 0;
double UWB_TAG_HEIGHT_M = 0.0;
double UWB_RANGE_SIGMA_M = 0.0;
double UWB_PRIOR_SIGMA_X_M = 0.0, UWB_PRIOR_SIGMA_Y_M = 0.0;
double UWB_SMOOTH_SIGMA_X_M = 0.0, UWB_SMOOTH_SIGMA_Y_M = 0.0;
double UWB_HUBER_DELTA_M = 0.0;
double UWB_MAX_ABS_DP_M = 0.0, UWB_MAX_ADJACENT_DP_CHANGE_M = 0.0;
std::string UWB_TIME_ALIGNMENT_MODE = "";
bool UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR = false;
Eigen::Vector3d P_UWB_IMU = Eigen::Vector3d::Zero();
std::map<uint32_t, Eigen::Vector3d> UWB_ANCHORS;
double ROW, COL;
double TD, TR;

namespace
{
std::string directoryName(const std::string &path)
{
    const std::string::size_type separator = path.find_last_of("/\\");
    if (separator == std::string::npos)
        return ".";
    if (separator == 0)
        return "/";
    return path.substr(0, separator);
}

bool readRequiredFiniteCoordinate(const cv::FileNode &parent,
                                  const std::string &parent_name,
                                  const char *coordinate,
                                  double *value)
{
    const cv::FileNode node = parent[coordinate];
    if (node.empty())
    {
        ROS_ERROR("UWB calibration key '%s.%s' is missing", parent_name.c_str(), coordinate);
        return false;
    }
    if (!node.isInt() && !node.isReal())
    {
        ROS_ERROR("UWB calibration key '%s.%s' must be numeric", parent_name.c_str(), coordinate);
        return false;
    }
    *value = static_cast<double>(node);
    if (!std::isfinite(*value))
    {
        ROS_ERROR("UWB calibration key '%s.%s' must be finite", parent_name.c_str(), coordinate);
        return false;
    }
    return true;
}

bool loadUwbCalibration(const std::string &config_file,
                        const std::string &calibration_file)
{
    UWB_CALIB_PATH = directoryName(config_file) + "/" + calibration_file;
    cv::FileStorage calibration(UWB_CALIB_PATH, cv::FileStorage::READ);
    if (!calibration.isOpened())
    {
        ROS_ERROR("UWB calibration file '%s' could not be opened", UWB_CALIB_PATH.c_str());
        return false;
    }

    std::string anchor_frame;
    const cv::FileNode anchor_frame_node = calibration["anchor_frame"];
    if (anchor_frame_node.empty())
    {
        ROS_ERROR("UWB calibration key 'anchor_frame' is missing");
        return false;
    }
    if (!anchor_frame_node.isString())
    {
        ROS_ERROR("UWB calibration key 'anchor_frame' must be a string");
        return false;
    }
    anchor_frame_node >> anchor_frame;
    if (anchor_frame != "map")
    {
        ROS_ERROR("UWB calibration key 'anchor_frame' must equal 'map', got '%s'",
                  anchor_frame.c_str());
        return false;
    }

    std::string lever_arm_convention;
    const cv::FileNode convention_node = calibration["lever_arm_convention"];
    if (convention_node.empty())
    {
        ROS_ERROR("UWB calibration key 'lever_arm_convention' is missing");
        return false;
    }
    if (!convention_node.isString())
    {
        ROS_ERROR("UWB calibration key 'lever_arm_convention' must be a string");
        return false;
    }
    convention_node >> lever_arm_convention;
    if (lever_arm_convention != "body_origin_to_uwb_tag_in_body")
    {
        ROS_ERROR("UWB calibration key 'lever_arm_convention' must equal 'body_origin_to_uwb_tag_in_body', got '%s'",
                  lever_arm_convention.c_str());
        return false;
    }

    const cv::FileNode lever_arm_node = calibration["P_UWB_IMU"];
    if (lever_arm_node.empty() || !lever_arm_node.isMap())
    {
        ROS_ERROR("UWB calibration key 'P_UWB_IMU' must be a mapping");
        return false;
    }
    double lever_x, lever_y, lever_z;
    if (!readRequiredFiniteCoordinate(lever_arm_node, "P_UWB_IMU", "x", &lever_x) ||
        !readRequiredFiniteCoordinate(lever_arm_node, "P_UWB_IMU", "y", &lever_y) ||
        !readRequiredFiniteCoordinate(lever_arm_node, "P_UWB_IMU", "z", &lever_z))
        return false;

    const cv::FileNode anchors_node = calibration["Anchors"];
    if (anchors_node.empty() || !anchors_node.isSeq())
    {
        ROS_ERROR("UWB calibration key 'Anchors' must be a sequence");
        return false;
    }

    std::map<uint32_t, Eigen::Vector3d> anchors;
    size_t anchor_index = 0;
    for (cv::FileNodeIterator it = anchors_node.begin(); it != anchors_node.end(); ++it, ++anchor_index)
    {
        const cv::FileNode anchor_node = *it;
        const std::string anchor_name = "Anchors[" + std::to_string(anchor_index) + "]";
        if (!anchor_node.isMap())
        {
            ROS_ERROR("UWB calibration entry '%s' must be a mapping", anchor_name.c_str());
            return false;
        }

        const cv::FileNode responder_node = anchor_node["responder_id"];
        if (responder_node.empty())
        {
            ROS_ERROR("UWB calibration key '%s.responder_id' is missing", anchor_name.c_str());
            return false;
        }
        if (!responder_node.isInt() && !responder_node.isReal())
        {
            ROS_ERROR("UWB calibration key '%s.responder_id' must be numeric", anchor_name.c_str());
            return false;
        }
        const double responder_value = static_cast<double>(responder_node);
        if (!std::isfinite(responder_value) || responder_value < 0.0 ||
            responder_value > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
            std::floor(responder_value) != responder_value)
        {
            ROS_ERROR("UWB calibration key '%s.responder_id' must convert losslessly to uint32_t",
                      anchor_name.c_str());
            return false;
        }
        const uint32_t responder_id = static_cast<uint32_t>(responder_value);
        if (static_cast<double>(responder_id) != responder_value)
        {
            ROS_ERROR("UWB calibration key '%s.responder_id' loses precision when converted to uint32_t",
                      anchor_name.c_str());
            return false;
        }

        double x, y, z;
        if (!readRequiredFiniteCoordinate(anchor_node, anchor_name, "x", &x) ||
            !readRequiredFiniteCoordinate(anchor_node, anchor_name, "y", &y) ||
            !readRequiredFiniteCoordinate(anchor_node, anchor_name, "z", &z))
            return false;
        if (!anchors.emplace(responder_id, Eigen::Vector3d(x, y, z)).second)
        {
            ROS_ERROR("UWB calibration contains duplicate responder_id %u", responder_id);
            return false;
        }
    }

    if (anchors.size() != 6)
    {
        ROS_ERROR("UWB calibration key 'Anchors' must contain exactly 6 unique anchors, got %zu",
                  anchors.size());
        return false;
    }

    const cv::FileNode alignment_mode_node = calibration["uwb_time_alignment_mode"];
    if (alignment_mode_node.empty() || !alignment_mode_node.isString())
    {
        UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR = true;
        ROS_ERROR("UWB calibration key 'uwb_time_alignment_mode' is missing or not a string");
        return false;
    }
    alignment_mode_node >> UWB_TIME_ALIGNMENT_MODE;
    if (UWB_TIME_ALIGNMENT_MODE != "latest_past" &&
        UWB_TIME_ALIGNMENT_MODE != "cubic_past_4")
    {
        UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR = true;
        ROS_ERROR("UWB calibration key 'uwb_time_alignment_mode' must equal 'latest_past' or 'cubic_past_4', got '%s'",
                  UWB_TIME_ALIGNMENT_MODE.c_str());
        return false;
    }

    P_UWB_IMU = Eigen::Vector3d(lever_x, lever_y, lever_z);
    const char *positive_keys[] = {"tag_height_m", "range_sigma_m", "prior_sigma_x_m",
        "prior_sigma_y_m", "smooth_sigma_x_m", "smooth_sigma_y_m", "huber_delta_m",
        "max_abs_dp_m", "max_adjacent_dp_change_m"};
    double *positive_values[] = {&UWB_TAG_HEIGHT_M, &UWB_RANGE_SIGMA_M, &UWB_PRIOR_SIGMA_X_M,
        &UWB_PRIOR_SIGMA_Y_M, &UWB_SMOOTH_SIGMA_X_M, &UWB_SMOOTH_SIGMA_Y_M,
        &UWB_HUBER_DELTA_M, &UWB_MAX_ABS_DP_M, &UWB_MAX_ADJACENT_DP_CHANGE_M};
    for (size_t i = 0; i < sizeof(positive_keys) / sizeof(positive_keys[0]); ++i)
    {
        const cv::FileNode node = calibration[positive_keys[i]];
        if (node.empty() || (!node.isInt() && !node.isReal()))
        {
            ROS_ERROR("UWB calibration key '%s' is missing or not numeric", positive_keys[i]);
            return false;
        }
        *positive_values[i] = static_cast<double>(node);
        if (!std::isfinite(*positive_values[i]) || *positive_values[i] <= 0.0)
        {
            ROS_ERROR("UWB calibration key '%s' must be finite and positive", positive_keys[i]);
            return false;
        }
    }
    UWB_ANCHORS.swap(anchors);
    ROS_INFO("Loaded UWB calibration '%s' with %zu anchors, time alignment mode '%s', and body-to-tag lever arm [%.6f, %.6f, %.6f] m",
             UWB_CALIB_PATH.c_str(), UWB_ANCHORS.size(),
             UWB_TIME_ALIGNMENT_MODE.c_str(),
             P_UWB_IMU.x(), P_UWB_IMU.y(), P_UWB_IMU.z());
    return true;
}
} // namespace

template <typename T>
T readParam(ros::NodeHandle &n, std::string name)
{
    T ans;
    if (n.getParam(name, ans))
    {
        ROS_INFO_STREAM("Loaded " << name << ": " << ans);
    }
    else
    {
        ROS_ERROR_STREAM("Failed to load " << name);
        n.shutdown();
    }
    return ans;
}

void readParameters(ros::NodeHandle &n)
{
    std::string config_file;
    config_file = readParam<std::string>(n, "config_file");
    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings" << std::endl;
    }

    fsSettings["imu_topic"] >> IMU_TOPIC;
    //UWB参数和标定读取
    USE_UWB = 0;
    USE_UWB_INTERNAL_CORRECTION = 0;
    UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY = 1;
    UWB_INTERNAL_CORRECTION_WRITEBACK = 0;
    UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT = 0;
    UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT = 0;
    UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = 0;
    UWB_TOPIC = "";
    UWB_BUFFER_CAPACITY = 0;
    UWB_TIME_ASSOCIATION_MAX_AGE_S = 0.0;
    UWB_CALIB_PATH = "";
    UWB_TIME_ALIGNMENT_MODE = "";
    UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR = false;
    UWB_CORRECTED_ODOMETRY_TOPIC = "";
    UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY = 0;
    UWB_EXTERNAL_CORRECTION_START_STAMP_S = 0.0;
    P_UWB_IMU.setZero();
    UWB_ANCHORS.clear();
    cv::FileNode use_uwb_node = fsSettings["use_uwb"];
    if (!use_uwb_node.empty())
        USE_UWB = (int)use_uwb_node;
    cv::FileNode internal_node = fsSettings["use_uwb_internal_correction"];
    if (!internal_node.empty()) USE_UWB_INTERNAL_CORRECTION = (int)internal_node;
    cv::FileNode internal_diag_node = fsSettings["uwb_internal_correction_diagnostic_only"];
    if (!internal_diag_node.empty()) UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY = (int)internal_diag_node;
    cv::FileNode writeback_node = fsSettings["uwb_internal_correction_writeback"];
    if (!writeback_node.empty()) UWB_INTERNAL_CORRECTION_WRITEBACK = (int)writeback_node;
    cv::FileNode writeback_experiment_node =
        fsSettings["uwb_internal_writeback_propagation_experiment"];
    if (!writeback_experiment_node.empty())
        UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT = (int)writeback_experiment_node;
    cv::FileNode preview_rate_limit_node =
        fsSettings["uwb_internal_preview_accept_rate_limit"];
    if (!preview_rate_limit_node.empty())
        UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT = (int)preview_rate_limit_node;
    cv::FileNode range_factor_node = fsSettings["uwb_internal_range_factor_experiment"];
    if (!range_factor_node.empty())
        UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = (int)range_factor_node;
    const bool valid_internal_switches =
        (USE_UWB_INTERNAL_CORRECTION == 0 || USE_UWB_INTERNAL_CORRECTION == 1) &&
        (UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY == 0 ||
         UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY == 1) &&
        (UWB_INTERNAL_CORRECTION_WRITEBACK == 0 ||
         UWB_INTERNAL_CORRECTION_WRITEBACK == 1) &&
        (UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT == 0 ||
         UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT == 1) &&
        (UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT == 0 ||
         UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT == 1) &&
        (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT == 0 ||
         UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT == 1);
    if (!valid_internal_switches)
    {
        ROS_ERROR("UWB internal correction switches must each equal 0 or 1");
        USE_UWB_INTERNAL_CORRECTION = 0;
        UWB_INTERNAL_CORRECTION_WRITEBACK = 0;
        UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT = 0;
        UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT = 0;
        UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = 0;
    }
    if (USE_UWB_INTERNAL_CORRECTION != 0 && USE_UWB == 0)
    {
        ROS_ERROR("use_uwb_internal_correction requires use_uwb=1");
        USE_UWB_INTERNAL_CORRECTION = 0;
    }
    if (UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY != 0 && UWB_INTERNAL_CORRECTION_WRITEBACK != 0)
    {
        ROS_ERROR("diagnostic-only UWB correction cannot enable writeback");
        USE_UWB_INTERNAL_CORRECTION = 0;
    }
    if (UWB_INTERNAL_CORRECTION_WRITEBACK != 0)
    {
        ROS_ERROR("UWB internal writeback is not implemented in this diagnostic-only revision");
        USE_UWB_INTERNAL_CORRECTION = 0;
    }
    if (UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT != 0 &&
        (USE_UWB_INTERNAL_CORRECTION == 0 || UWB_INTERNAL_CORRECTION_WRITEBACK != 0 ||
         UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY == 0))
    {
        ROS_ERROR("writeback propagation experiment requires internal diagnostic correction and formal writeback disabled");
        UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT = 0;
    }
    if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
        (USE_UWB_INTERNAL_CORRECTION == 0 || UWB_INTERNAL_CORRECTION_WRITEBACK != 0 ||
         UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT != 0))
    {
        ROS_ERROR("UWB range-factor experiment requires internal correction and both writeback modes disabled");
        UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = 0;
    }

    if (USE_UWB != 0)
    {
        bool valid_uwb_config = true;
        cv::FileNode uwb_topic_node = fsSettings["uwb_topic"];
        if (uwb_topic_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_topic' is missing");
            valid_uwb_config = false;
        }
        else
        {
            uwb_topic_node >> UWB_TOPIC;
            if (UWB_TOPIC.empty())
            {
                ROS_ERROR("UWB is enabled, but 'uwb_topic' is empty");
                valid_uwb_config = false;
            }
        }

        cv::FileNode uwb_capacity_node = fsSettings["uwb_buffer_capacity"];
        if (uwb_capacity_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_buffer_capacity' is missing");
            valid_uwb_config = false;
        }
        else if (!uwb_capacity_node.isInt())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_buffer_capacity' must be an integer");
            valid_uwb_config = false;
        }
        else
        {
            UWB_BUFFER_CAPACITY = (int)uwb_capacity_node;
            if (UWB_BUFFER_CAPACITY <= 0)
            {
                ROS_ERROR("UWB is enabled, but 'uwb_buffer_capacity' must be a positive integer");
                valid_uwb_config = false;
            }
        }

        cv::FileNode uwb_max_age_node = fsSettings["uwb_time_association_max_age_s"];
        if (uwb_max_age_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_time_association_max_age_s' is missing");
            valid_uwb_config = false;
        }
        else if (!uwb_max_age_node.isInt() && !uwb_max_age_node.isReal())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_time_association_max_age_s' must be an integer or floating-point number");
            valid_uwb_config = false;
        }
        else
        {
            UWB_TIME_ASSOCIATION_MAX_AGE_S = (double)uwb_max_age_node;
            if (!std::isfinite(UWB_TIME_ASSOCIATION_MAX_AGE_S) || UWB_TIME_ASSOCIATION_MAX_AGE_S <= 0.0)
            {
                ROS_ERROR("UWB is enabled, but 'uwb_time_association_max_age_s' must be finite and greater than zero");
                valid_uwb_config = false;
            }
        }

        cv::FileNode corrected_topic_node = fsSettings["uwb_corrected_odometry_topic"];
        if (corrected_topic_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_corrected_odometry_topic' is missing");
            valid_uwb_config = false;
        }
        else if (!corrected_topic_node.isString())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_corrected_odometry_topic' must be a string");
            valid_uwb_config = false;
        }
        else
        {
            corrected_topic_node >> UWB_CORRECTED_ODOMETRY_TOPIC;
            if (UWB_CORRECTED_ODOMETRY_TOPIC.empty())
            {
                ROS_ERROR("UWB is enabled, but 'uwb_corrected_odometry_topic' is empty");
                valid_uwb_config = false;
            }
        }

        cv::FileNode diagnostic_only_node = fsSettings["uwb_external_correction_diagnostic_only"];
        if (diagnostic_only_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_external_correction_diagnostic_only' is missing");
            valid_uwb_config = false;
        }
        else if (!diagnostic_only_node.isInt())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_external_correction_diagnostic_only' must be an integer 0 or 1");
            valid_uwb_config = false;
        }
        else
        {
            UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY = (int)diagnostic_only_node;
            if (UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY != 0 &&
                UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY != 1)
            {
                ROS_ERROR("UWB is enabled, but 'uwb_external_correction_diagnostic_only' must equal 0 or 1");
                valid_uwb_config = false;
            }
        }

        cv::FileNode start_stamp_node = fsSettings["uwb_external_correction_start_stamp_s"];
        if (start_stamp_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_external_correction_start_stamp_s' is missing");
            valid_uwb_config = false;
        }
        else if (!start_stamp_node.isInt() && !start_stamp_node.isReal())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_external_correction_start_stamp_s' must be numeric");
            valid_uwb_config = false;
        }
        else
        {
            UWB_EXTERNAL_CORRECTION_START_STAMP_S = (double)start_stamp_node;
            if (!std::isfinite(UWB_EXTERNAL_CORRECTION_START_STAMP_S) ||
                UWB_EXTERNAL_CORRECTION_START_STAMP_S < 0.0)
            {
                ROS_ERROR("UWB is enabled, but 'uwb_external_correction_start_stamp_s' must be finite and not less than zero");
                valid_uwb_config = false;
            }
        }

        cv::FileNode uwb_calib_node = fsSettings["uwb_calib"];
        if (uwb_calib_node.empty())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_calib' is missing");
            valid_uwb_config = false;
        }
        else if (!uwb_calib_node.isString())
        {
            ROS_ERROR("UWB is enabled, but 'uwb_calib' must be a string");
            valid_uwb_config = false;
        }
        else
        {
            std::string uwb_calibration_file;
            uwb_calib_node >> uwb_calibration_file;
            if (uwb_calibration_file.empty())
            {
                ROS_ERROR("UWB is enabled, but 'uwb_calib' is empty");
                valid_uwb_config = false;
            }
            else if (!loadUwbCalibration(config_file, uwb_calibration_file))
            {
                valid_uwb_config = false;
            }
        }

        if (!valid_uwb_config)
        {
            USE_UWB = 0;
            UWB_CALIB_PATH = "";
            UWB_CORRECTED_ODOMETRY_TOPIC = "";
            UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY = 0;
            UWB_EXTERNAL_CORRECTION_START_STAMP_S = 0.0;
            P_UWB_IMU.setZero();
            UWB_ANCHORS.clear();
        }
    }

    if (UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT != 0 &&
        (USE_UWB == 0 || UWB_TIME_ALIGNMENT_MODE != "latest_past"))
    {
        ROS_ERROR("UWB range-factor experiment requires valid UWB calibration with latest_past raw ranges");
        UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT = 0;
    }

    SOLVER_TIME = fsSettings["max_solver_time"];
    NUM_ITERATIONS = fsSettings["max_num_iterations"];
    MIN_PARALLAX = fsSettings["keyframe_parallax"];
    MIN_PARALLAX = MIN_PARALLAX / FOCAL_LENGTH;

    std::string OUTPUT_PATH;
    fsSettings["output_path"] >> OUTPUT_PATH;
    VINS_RESULT_PATH = OUTPUT_PATH + "/vins_result_no_loop.csv";
    std::cout << "result path " << VINS_RESULT_PATH << std::endl;

    // create folder if not exists
    FileSystemHelper::createDirectoryIfNotExists(OUTPUT_PATH.c_str());

    std::ofstream fout(VINS_RESULT_PATH, std::ios::out);
    fout.close();

    ACC_N = fsSettings["acc_n"];
    ACC_W = fsSettings["acc_w"];
    GYR_N = fsSettings["gyr_n"];
    GYR_W = fsSettings["gyr_w"];
    G.z() = fsSettings["g_norm"];
    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];
    ROS_INFO("ROW: %f COL: %f ", ROW, COL);

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (ESTIMATE_EXTRINSIC == 2)
    {
        ROS_WARN("have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_PATH + "/extrinsic_parameter.csv";

    }
    else 
    {
        if ( ESTIMATE_EXTRINSIC == 1)
        {
            ROS_WARN(" Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_PATH + "/extrinsic_parameter.csv";
        }
        if (ESTIMATE_EXTRINSIC == 0)
            ROS_WARN(" fix extrinsic param ");

        cv::Mat cv_R, cv_T;
        fsSettings["extrinsicRotation"] >> cv_R;
        fsSettings["extrinsicTranslation"] >> cv_T;
        Eigen::Matrix3d eigen_R;
        Eigen::Vector3d eigen_T;
        cv::cv2eigen(cv_R, eigen_R);
        cv::cv2eigen(cv_T, eigen_T);
        Eigen::Quaterniond Q(eigen_R);
        eigen_R = Q.normalized();
        RIC.push_back(eigen_R);
        TIC.push_back(eigen_T);
        ROS_INFO_STREAM("Extrinsic_R : " << std::endl << RIC[0]);
        ROS_INFO_STREAM("Extrinsic_T : " << std::endl << TIC[0].transpose());
        
    } 

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    TD = fsSettings["td"];
    ESTIMATE_TD = fsSettings["estimate_td"];
    if (ESTIMATE_TD)
        ROS_INFO_STREAM("Unsynchronized sensors, online estimate time offset, initial td: " << TD);
    else
        ROS_INFO_STREAM("Synchronized sensors, fix time offset: " << TD);

    ROLLING_SHUTTER = fsSettings["rolling_shutter"];
    if (ROLLING_SHUTTER)
    {
        TR = fsSettings["rolling_shutter_tr"];
        ROS_INFO_STREAM("rolling shutter camera, read out time per line: " << TR);
    }
    else
    {
        TR = 0;
    }
    
    fsSettings.release();
}
