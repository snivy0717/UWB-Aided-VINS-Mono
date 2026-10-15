#include "../factor/uwb_map_range_factor.h"
#include "uwb_range_constraint_experiment.h"
#include "../factor/marginalization_factor.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>

namespace
{
struct PoseXDifference
{
    template <typename T> bool operator()(const T *const first, const T *const second,
                                           T *residual) const
    {
        residual[0] = second[0] - first[0];
        return true;
    }
};

void testResidualAndJacobian()
{
    const Eigen::Vector2d translation(1.0, 2.0);
    const Eigen::Vector3d lever_map(0.0, 1.0, 0.0);
    const Eigen::Vector3d anchor(3.0, 5.0, 1.0);
    // At body (1,1), scale=2 and yaw=90 degrees: body map=(-1,4), lever map=(0,1).
    const double expected = 4.0;
    std::unique_ptr<ceres::CostFunction> cost(makeUwbMapRangeCost(
        2.0, M_PI / 2.0, translation, lever_map, anchor, 1.0, expected, 1.0));
    assert(cost->num_residuals() == 1 && cost->parameter_block_sizes().size() == 1 &&
           cost->parameter_block_sizes()[0] == 7);
    double pose[7] = {1.0, 1.0, 99.0, 0.0, 0.0, 0.0, 1.0};
    const double *blocks[] = {pose};
    double residual[1], jacobian[7];
    double *jacobians[] = {jacobian};
    assert(cost->Evaluate(blocks, residual, jacobians));
    assert(std::abs(residual[0]) < 1e-12);
    assert(jacobian[2] == 0.0); // UWB does not target VINS z.
    for (int axis = 3; axis < 7; ++axis) assert(jacobian[axis] == 0.0);
    for (int axis = 0; axis < 2; ++axis)
    {
        const double epsilon = 1e-6;
        pose[axis] += epsilon;
        double right[1]; assert(cost->Evaluate(blocks, right, nullptr));
        pose[axis] -= 2.0 * epsilon;
        double left[1]; assert(cost->Evaluate(blocks, left, nullptr));
        pose[axis] += epsilon;
        assert(std::abs(jacobian[axis] - (right[0] - left[0]) / (2.0 * epsilon)) < 1e-6);
    }
    pose[2] += 1000.0;
    double changed_z[1]; assert(cost->Evaluate(blocks, changed_z, nullptr));
    assert(std::abs(changed_z[0]) < 1e-12);
}

void testQueueAndReset()
{
    assert(!UwbRangeConstraintExperiment::canCarrySecondNewestFactor(true, false));
    assert(UwbRangeConstraintExperiment::canCarrySecondNewestFactor(true, true));
    assert(UwbRangeConstraintExperiment::canCarrySecondNewestFactor(false, false));
    UwbRangeConstraintExperiment experiment;
    UwbRawRangeObservation observation;
    observation.responder_id = 103;
    observation.target_timestamp_ns = 1000000000ULL;
    observation.source_timestamp_ns = 900000000ULL;
    observation.measured_range_m = 4.0;
    assert(!experiment.enqueue(observation, 0.24)); // Default-off, no D.
    UwbFrozenMapFrame frame;
    frame.scale = 1.5;
    frame.generation = 0; // Initial generation is valid.
    assert(experiment.freeze(frame));
    assert(experiment.enqueue(observation, 0.24));
    const uint64_t stamps[] = {500000000ULL, 1000000000ULL, 1010000000ULL};
    assert(UwbRangeConstraintExperiment::matchTarget(stamps, 3, observation.target_timestamp_ns) == 1);
    assert(UwbRangeConstraintExperiment::matchTarget(stamps, 3, 999000000ULL) == -1);
    const uint64_t duplicate_stamps[] = {1000000000ULL, 1000000000ULL};
    assert(UwbRangeConstraintExperiment::matchTarget(duplicate_stamps, 2, 1000000000ULL) == -1);
    observation.target_timestamp_ns += 10000000ULL;
    assert(!experiment.enqueue(observation, 0.24)); // Same physical source, later VINS state.
    observation.source_timestamp_ns = observation.target_timestamp_ns + 1;
    assert(!experiment.enqueue(observation, 0.24)); // Future source.
    observation.source_timestamp_ns = 700000000ULL;
    assert(!experiment.enqueue(observation, 0.24)); // Stale source.
    assert(experiment.observations().size() == 1);
    UwbFrozenMapFrame changed = frame;
    changed.scale = 1.6;
    assert(!experiment.freeze(changed));
    experiment.keepTargets({1000000000ULL});
    assert(experiment.observations().size() == 1);
    experiment.keepTargets({1010000000ULL});
    assert(experiment.observations().empty());
    observation.target_timestamp_ns = 1100000000ULL;
    observation.source_timestamp_ns = 900000000ULL;
    assert(!experiment.enqueue(observation, 0.24)); // Marginalized source stays used.
    experiment.reset();
    assert(!experiment.active());
    assert(experiment.freeze(changed));
    assert(experiment.enqueue(observation, 0.24));
}

void testCeresPositionChange()
{
    double pose[7] = {0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 1.0};
    ceres::Problem problem;
    problem.AddParameterBlock(pose, 7, new ceres::SubsetParameterization(7, {1, 2, 3, 4, 5, 6}));
    problem.AddResidualBlock(makeUwbMapRangeCost(
        1.0, 0.0, Eigen::Vector2d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(10.0, 0.0, 1.0), 1.0, 8.0, 1.0),
        new ceres::HuberLoss(2.0), pose);
    ceres::Solver::Options options;
    options.max_num_iterations = 20;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    assert(summary.IsSolutionUsable());
    assert(summary.final_cost < summary.initial_cost);
    assert(std::abs(pose[0] - 2.0) < 1e-5);
    assert(pose[2] == 10.0);
    std::cout << "synthetic VINS pose x: 0 -> " << pose[0]
              << ", Ceres cost: " << summary.initial_cost << " -> "
              << summary.final_cost << '\n';
}

void testRangeCarriedIntoMarginalization()
{
    double old_pose[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    double kept_pose[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    MarginalizationInfo information;
    information.addResidualBlockInfo(new ResidualBlockInfo(
        new ceres::AutoDiffCostFunction<PoseXDifference, 1, 7, 7>(new PoseXDifference()),
        nullptr, {old_pose, kept_pose}, {0}));
    information.addResidualBlockInfo(new ResidualBlockInfo(
        makeUwbMapRangeCost(1.0, 0.0, Eigen::Vector2d::Zero(), Eigen::Vector3d::Zero(),
                            Eigen::Vector3d(10.0, 0.0, 1.0), 1.0, 8.0, 1.0),
        new ceres::HuberLoss(2.0), {old_pose}, {0}));
    information.preMarginalize();
    information.marginalize();
    std::unordered_map<long, double *> shift;
    shift[reinterpret_cast<long>(kept_pose)] = kept_pose;
    const auto blocks = information.getParameterBlocks(shift);
    assert(blocks.size() == 1 && blocks.front() == kept_pose);
    MarginalizationFactor prior(&information);
    const double *parameters[] = {kept_pose};
    std::vector<double> residual(prior.num_residuals());
    assert(prior.Evaluate(parameters, residual.data(), nullptr));
    const double original_norm = Eigen::Map<Eigen::VectorXd>(residual.data(), residual.size()).norm();
    kept_pose[0] = 2.0;
    assert(prior.Evaluate(parameters, residual.data(), nullptr));
    const double moved_norm = Eigen::Map<Eigen::VectorXd>(residual.data(), residual.size()).norm();
    assert(moved_norm < original_norm);
}

void testSolvedGaugeFeedback()
{
    const Eigen::Vector3d solved_origin(1.0, 2.0, 0.3);
    const Eigen::Vector3d solved_target(4.0, 5.0, 0.7);
    for (int branch = 0; branch < 3; ++branch)
    {
        const double angle_deg = branch == 0 ? 15.0 : (branch == 1 ? 89.5 : -89.5);
        const Eigen::Vector3d axis = branch == 0 ? Eigen::Vector3d::UnitZ()
                                                   : Eigen::Vector3d::UnitY();
        Eigen::Matrix3d rotation = Eigen::AngleAxisd(angle_deg * M_PI / 180.0,
                                                       axis).toRotationMatrix();
        Eigen::Vector3d origin(9.0, 8.0, 7.0);
        const Eigen::Matrix3d original_rotation = rotation;
        const Eigen::Vector3d original_origin = origin;
        assert(!UwbRangeConstraintExperiment::keepSolvedGauge(false, true, true,
                  solved_origin, rotation, origin));
        assert((rotation - original_rotation).norm() == 0.0);
        assert((origin - original_origin).norm() == 0.0);
        assert(!UwbRangeConstraintExperiment::keepSolvedGauge(true, false, true,
                  solved_origin, rotation, origin));
        assert(!UwbRangeConstraintExperiment::keepSolvedGauge(true, true, false,
                  solved_origin, rotation, origin));
        assert(UwbRangeConstraintExperiment::keepSolvedGauge(true, true, true,
                  solved_origin, rotation, origin));
        const Eigen::Vector3d feedback = rotation * (solved_target - solved_origin) + origin;
        assert((feedback - solved_target).norm() < 1e-12);
        assert(feedback.z() == solved_target.z());

        UwbMapRangeResidual factor(1.3, 0.4, Eigen::Vector2d(2.0, -1.0),
                                   Eigen::Vector3d(0.1, -0.2, 0.0),
                                   Eigen::Vector3d(6.0, 4.0, 1.0), 0.3, 5.0, 1.0);
        double solved_pose[7] = {solved_target.x(), solved_target.y(), solved_target.z(), 0, 0, 0, 1};
        double feedback_pose[7] = {feedback.x(), feedback.y(), feedback.z(), 0, 0, 0, 1};
        double solved_residual = 0.0, feedback_residual = 0.0;
        assert(factor(solved_pose, &solved_residual));
        assert(factor(feedback_pose, &feedback_residual));
        assert(std::abs(solved_residual - feedback_residual) < 1e-12);
    }
}
}

int main()
{
    testResidualAndJacobian();
    testQueueAndReset();
    testCeresPositionChange();
    testRangeCarriedIntoMarginalization();
    testSolvedGaugeFeedback();
    std::cout << "UWB range constraint experiment self-test passed\n";
    return 0;
}
