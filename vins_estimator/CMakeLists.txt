cmake_minimum_required(VERSION 2.8.3)
project(vins_estimator)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "-std=c++14")
#-DEIGEN_USE_MKL_ALL")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(catkin REQUIRED COMPONENTS
    roscpp
    rospy
    std_msgs
    geometry_msgs
    nav_msgs
    tf
    cv_bridge
    visualization_msgs
    message_generation
    )

find_package(OpenCV 4 REQUIRED)

# message(WARNING "OpenCV_VERSION: ${OpenCV_VERSION}")

find_package(Ceres REQUIRED)

include_directories(${catkin_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS})

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)
# 消息生成、C++修正器编译、Python节点安装
add_message_files(
    FILES
    UWBRange.msg
    UWBMapTransform.msg
)

generate_messages(
    DEPENDENCIES
    std_msgs
)

catkin_package(
    CATKIN_DEPENDS message_runtime std_msgs
)

add_executable(vins_estimator
    src/estimator_node.cpp
    src/parameters.cpp
    src/estimator.cpp
    src/uwb/uwb_external_corrector.cpp
    src/feature_manager.cpp
    src/factor/pose_local_parameterization.cpp
    src/factor/projection_factor.cpp
    src/factor/projection_td_factor.cpp
    src/factor/marginalization_factor.cpp
    src/utility/utility.cpp
    src/utility/visualization.cpp
    src/utility/CameraPoseVisualization.cpp
    src/initial/solve_5pts.cpp
    src/initial/initial_aligment.cpp
    src/initial/initial_sfm.cpp
    src/initial/initial_ex_rotation.cpp
    )

add_dependencies(vins_estimator ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

target_link_libraries(vins_estimator ${catkin_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES}) 

add_executable(uwb_online_2d_corrector_self_test
    test/test_uwb_online_2d_corrector.cpp
    src/uwb/uwb_external_corrector.cpp)
add_dependencies(uwb_online_2d_corrector_self_test
    ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(uwb_online_2d_corrector_self_test
    ${catkin_LIBRARIES} ${CERES_LIBRARIES})

add_executable(uwb_range_constraint_experiment_self_test
    src/uwb/uwb_range_constraint_experiment_self_test.cpp
    src/factor/marginalization_factor.cpp)
target_link_libraries(uwb_range_constraint_experiment_self_test
    ${catkin_LIBRARIES} ${CERES_LIBRARIES})

# Offline-only UWB range sliding-window optimizer.  It does not link against or
# mutate Estimator and is never launched by the runtime launch files.
find_package(OpenSSL REQUIRED)
add_executable(offline_uwb_sliding_window_optimizer
    src/uwb/offline_uwb_sliding_window_optimizer.cpp)
target_link_libraries(offline_uwb_sliding_window_optimizer
    ${CERES_LIBRARIES} ${OpenCV_LIBS} OpenSSL::Crypto)

catkin_install_python(PROGRAMS
    scripts/uwb_dynamic_map_diagnostic_node.py
    DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
