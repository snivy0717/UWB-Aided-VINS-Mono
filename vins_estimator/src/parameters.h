#pragma once

#include <ros/ros.h>
#include <vector>
#include <eigen3/Eigen/Dense>
#include "utility/utility.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fstream>
#include <cstdint>
#include <map>
//全局UWB参数声明
const double FOCAL_LENGTH = 460.0;
const int WINDOW_SIZE = 10;
const int NUM_OF_CAM = 1;
const int NUM_OF_F = 1000;
//#define UNIT_SPHERE_ERROR

extern double INIT_DEPTH;
extern double MIN_PARALLAX;
extern int ESTIMATE_EXTRINSIC;

extern double ACC_N, ACC_W;
extern double GYR_N, GYR_W;

extern std::vector<Eigen::Matrix3d> RIC;
extern std::vector<Eigen::Vector3d> TIC;
extern Eigen::Vector3d G;

extern double BIAS_ACC_THRESHOLD;
extern double BIAS_GYR_THRESHOLD;
extern double SOLVER_TIME;
extern int NUM_ITERATIONS;
extern std::string EX_CALIB_RESULT_PATH;
extern std::string VINS_RESULT_PATH;
extern std::string IMU_TOPIC;
extern int USE_UWB;
extern std::string UWB_TOPIC;
extern int UWB_BUFFER_CAPACITY;
extern double UWB_TIME_ASSOCIATION_MAX_AGE_S;
extern std::string UWB_CALIB_PATH;
extern std::string UWB_CORRECTED_ODOMETRY_TOPIC;
extern int UWB_EXTERNAL_CORRECTION_DIAGNOSTIC_ONLY;
extern double UWB_EXTERNAL_CORRECTION_START_STAMP_S;
extern int USE_UWB_INTERNAL_CORRECTION;
extern int UWB_INTERNAL_CORRECTION_DIAGNOSTIC_ONLY;
extern int UWB_INTERNAL_CORRECTION_WRITEBACK;
extern int UWB_INTERNAL_WRITEBACK_PROPAGATION_EXPERIMENT;
extern int UWB_INTERNAL_PREVIEW_ACCEPT_RATE_LIMIT;
extern int UWB_INTERNAL_RANGE_FACTOR_EXPERIMENT;
extern double UWB_TAG_HEIGHT_M;
extern double UWB_RANGE_SIGMA_M;
extern double UWB_PRIOR_SIGMA_X_M, UWB_PRIOR_SIGMA_Y_M;
extern double UWB_SMOOTH_SIGMA_X_M, UWB_SMOOTH_SIGMA_Y_M;
extern double UWB_HUBER_DELTA_M;
extern double UWB_MAX_ABS_DP_M, UWB_MAX_ADJACENT_DP_CHANGE_M;
extern std::string UWB_TIME_ALIGNMENT_MODE;
extern bool UWB_TIME_ALIGNMENT_CONFIGURATION_ERROR;
extern Eigen::Vector3d P_UWB_IMU;
extern std::map<uint32_t, Eigen::Vector3d> UWB_ANCHORS;
extern double TD;
extern double TR;
extern int ESTIMATE_TD;
extern int ROLLING_SHUTTER;
extern double ROW, COL;


void readParameters(ros::NodeHandle &n);

enum SIZE_PARAMETERIZATION
{
    SIZE_POSE = 7,
    SIZE_SPEEDBIAS = 9,
    SIZE_FEATURE = 1
};

enum StateOrder
{
    O_P = 0,
    O_R = 3,
    O_V = 6,
    O_BA = 9,
    O_BG = 12
};

enum NoiseOrder
{
    O_AN = 0,
    O_GN = 3,
    O_AW = 6,
    O_GW = 9
};
