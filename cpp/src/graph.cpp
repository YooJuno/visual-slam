#include "visual_slam/core.hpp"

#include <Eigen/SVD>
#include <Eigen/SparseCholesky>
#include <ceres/ceres.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vslam {
namespace {

std::vector<LoopEdge> collect_edges(const FeatureMap& map, const GraphOptions& options) {
    Tracker tracker(map.camera, 2400);
    const auto& keys = map.keys;
    std::vector<LoopEdge> edges;
    for (std::size_t j = 1; j < keys.size(); ++j) {
        for (std::size_t i = j > 3 ? j-3 : 0; i < j; ++i) {
            const Pose relative = keys[i].pose.inverse() * keys[j].pose;
            const auto match = tracker.estimate(keys[i].landmarks, keys[j].observation, {27, 0.24, 0.008});
            if (match) {
                const Pose consistency = relative.inverse() * match->ref_from_query;
                if (consistency.translation().norm() <= 0.18 && angle_degrees(consistency) <= 10) {
                    edges.push_back({i, j, match->ref_from_query, std::clamp(std::sqrt(match->inliers / 70.0), 0.6, 2.0)});
                    continue;
                }
            }
            if (i == j-1) edges.push_back({i, j, relative, 0.55});
        }
    }
    if (!options.loop) return edges;
    const Retrieval retrieval(map);
    std::vector<double> travel(keys.size());
    for (std::size_t i = 1; i < keys.size(); ++i) {
        travel[i] = travel[i-1] + (keys[i].pose.translation() - keys[i-1].pose.translation()).norm();
    }
    std::optional<double> last_loop;
    for (std::size_t j = 1; j < keys.size(); ++j) {
        if (last_loop && keys[j].frame.stamp - *last_loop < 1.0) continue;
        std::vector<int> earlier;
        for (std::size_t i = 0; i < j; ++i) {
            if (keys[j].frame.stamp - keys[i].frame.stamp >= options.min_time
                && travel[j] - travel[i] >= options.min_travel) earlier.push_back(static_cast<int>(i));
        }
        if (earlier.empty()) continue;
        for (const int i : retrieval.rank(keys[j].signature, std::move(earlier), 8)) {
            const auto forward = tracker.estimate(keys[i].landmarks, keys[j].observation, {48, 0.40, 0.055});
            if (!forward || forward->median_error > 1.6 || forward->ref_from_query.translation().norm() > options.max_distance
                || angle_degrees(forward->ref_from_query) > options.max_angle) continue;
            const auto reverse = tracker.estimate(keys[j].landmarks, keys[i].observation, {48, 0.40, 0.055});
            if (!reverse || reverse->median_error > 1.6) continue;
            const Pose residual = forward->ref_from_query * reverse->ref_from_query;
            if (residual.translation().norm() > 0.7 || angle_degrees(residual) > 3) continue;
            edges.push_back({static_cast<std::size_t>(i), j, forward->ref_from_query, 3.0,
                             std::min(forward->inliers, reverse->inliers)});
            last_loop = keys[j].frame.stamp;
            break;
        }
    }
    return edges;
}

Eigen::MatrixXd solve_system(int rows, int columns, const std::vector<Eigen::Triplet<double>>& coefficients,
                             const Eigen::MatrixXd& targets) {
    Eigen::SparseMatrix<double> A(rows, columns);
    A.setFromTriplets(coefficients.begin(), coefficients.end());
    const Eigen::SparseMatrix<double> normal = A.transpose() * A;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(normal);
    if (solver.info() != Eigen::Success) throw std::runtime_error("Singular pose graph initialization");
    const Eigen::MatrixXd result = solver.solve(A.transpose() * targets);
    if (solver.info() != Eigen::Success || !result.allFinite()) {
        throw std::runtime_error("Could not initialize poses");
    }
    return result;
}

std::vector<Pose> initialize(const std::vector<Keyframe>& keys, const std::vector<LoopEdge>& edges) {
    const Eigen::Matrix3d first_r = keys.front().pose.linear();
    const Eigen::Vector3d first_t = keys.front().pose.translation();
    std::vector<Eigen::Triplet<double>> coefficients;
    Eigen::MatrixXd target = Eigen::MatrixXd::Zero(3 * edges.size(), 3);
    for (std::size_t k = 0; k < edges.size(); ++k) {
        const auto& edge = edges[k];
        const Eigen::Matrix3d rotation = edge.relative.linear().transpose();
        for (int r = 0; r < 3; ++r) {
            const int row = 3*k + r;
            coefficients.emplace_back(row, 3*(edge.query - 1) + r, edge.weight);
            if (edge.reference == 0) {
                target.row(row) = edge.weight * rotation.row(r) * first_r.transpose();
            } else {
                for (int c = 0; c < 3; ++c) {
                    coefficients.emplace_back(row, 3*(edge.reference - 1) + c, -edge.weight * rotation(r,c));
                }
            }
        }
    }
    const auto rows = solve_system(3*edges.size(), 3*(keys.size()-1), coefficients, target);
    std::vector<Pose> poses(keys.size(), Pose::Identity());
    poses.front() = keys.front().pose;
    for (std::size_t i = 1; i < poses.size(); ++i) {
        const Eigen::Matrix3d relaxed = rows.middleRows(3*(i-1), 3).transpose();
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(relaxed, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d u = svd.matrixU();
        if ((u * svd.matrixV().transpose()).determinant() < 0) u.col(2) *= -1;
        poses[i].linear() = u * svd.matrixV().transpose();
    }
    target.resize(edges.size(), 3);
    coefficients.clear();
    for (std::size_t k = 0; k < edges.size(); ++k) {
        const auto& edge = edges[k];
        const Eigen::Vector3d delta = poses[edge.reference].linear() * edge.relative.translation();
        coefficients.emplace_back(k, edge.query-1, edge.weight);
        target.row(k) = edge.weight * delta.transpose();
        if (edge.reference == 0) {
            target.row(k) += edge.weight * first_t.transpose();
        } else {
            coefficients.emplace_back(k, edge.reference-1, -edge.weight);
        }
    }
    const auto translations = solve_system(edges.size(), keys.size()-1, coefficients, target);
    for (std::size_t i = 1; i < poses.size(); ++i) poses[i].translation() = translations.row(i-1).transpose();
    return poses;
}

struct Parameters {
    Eigen::Vector3d translation;
    Eigen::Quaterniond rotation;
};

struct Residual {
    Eigen::Vector3d translation;
    Eigen::Quaterniond rotation;
    double weight;

    template <class T>
    bool operator()(const T* const ta, const T* const qa, const T* const tb, const T* const qb, T* output) const {
        const Eigen::Map<const Eigen::Quaternion<T>> a(qa), b(qb);
        const Eigen::Map<const Eigen::Matrix<T,3,1>> pa(ta), pb(tb);
        const Eigen::Quaternion<T> error = rotation.cast<T>().conjugate() * a.conjugate() * b;
        const T hemisphere = error.w() >= T(0) ? T(1) : T(-1);
        Eigen::Map<Eigen::Matrix<T,6,1>> residuals(output);
        residuals.template head<3>() = T(weight) * (a.conjugate() * (pb-pa) - translation.cast<T>());
        residuals.template tail<3>() = T(2 * weight) * hemisphere * error.vec();
        return true;
    }
};

std::vector<Pose> solve_pose_graph(const std::vector<Pose>& initial,
                                   const std::vector<LoopEdge>& edges, int threads) {
    std::vector<Parameters> poses;
    poses.reserve(initial.size());
    for (const Pose& pose : initial) poses.push_back({pose.translation(), Eigen::Quaterniond(pose.linear())});
    ceres::Problem problem;
    auto* manifold = new ceres::EigenQuaternionManifold;
    auto* loss = new ceres::SoftLOneLoss(0.04);
    for (auto& pose : poses) {
        problem.AddParameterBlock(pose.translation.data(), 3);
        problem.AddParameterBlock(pose.rotation.coeffs().data(), 4, manifold);
    }
    for (const auto& edge : edges) {
        auto& a = poses[edge.reference];
        auto& b = poses[edge.query];
        auto* cost = new ceres::AutoDiffCostFunction<Residual,6,3,4,3,4>(
            new Residual{edge.relative.translation(), Eigen::Quaterniond(edge.relative.linear()), edge.weight});
        problem.AddResidualBlock(cost, loss, a.translation.data(), a.rotation.coeffs().data(),
                                            b.translation.data(), b.rotation.coeffs().data());
    }
    problem.SetParameterBlockConstant(poses[0].translation.data());
    problem.SetParameterBlockConstant(poses[0].rotation.coeffs().data());
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = 70;
    options.num_threads = threads;
    ceres::Solver::Summary report;
    ceres::Solve(options, &problem, &report);
    if (!report.IsSolutionUsable()) throw std::runtime_error(report.BriefReport());
    std::vector<Pose> result;
    for (const auto& pose : poses) {
        Pose output = Pose::Identity();
        output.linear() = pose.rotation.normalized().toRotationMatrix();
        output.translation() = pose.translation;
        result.push_back(output);
    }
    return result;
}

}  // namespace

void optimize_graph(Mapping& mapping, const GraphOptions& options, int threads) {
    auto& keys = mapping.map.keys;
    if (keys.size() < 3) return;
    mapping.edges = collect_edges(mapping.map, options);
    if (mapping.edges.size() < keys.size()) return;
    const auto refined = solve_pose_graph(initialize(keys, mapping.edges), mapping.edges, threads);
    for (auto& edge : mapping.edges) {
        if (!edge.inliers) continue;
        edge.raw_error = (edge.relative.inverse() * keys[edge.reference].pose.inverse()
                         * keys[edge.query].pose).translation().norm();
        edge.corrected_error = (edge.relative.inverse() * refined[edge.reference].inverse()
                               * refined[edge.query]).translation().norm();
    }
    std::vector<Pose> correction;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        correction.push_back(refined[i] * keys[i].pose.inverse());
        keys[i].pose = refined[i];
    }
    std::size_t high = 1;
    for (auto& row : mapping.trajectory) {
        if (!row.raw) continue;
        while (high+1 < keys.size() && row.frame.stamp > keys[high].frame.stamp) ++high;
        const double alpha = std::clamp((row.frame.stamp - keys[high-1].frame.stamp)
                                     / (keys[high].frame.stamp - keys[high-1].frame.stamp), 0.0, 1.0);
        const Pose& a = correction[high-1];
        const Pose& b = correction[high];
        Pose interpolated;
        interpolated.setIdentity();
        interpolated.linear() = Eigen::Quaterniond(a.linear()).slerp(alpha, Eigen::Quaterniond(b.linear()))
                                .toRotationMatrix();
        interpolated.translation() = (1-alpha)*a.translation() + alpha*b.translation();
        row.corrected = interpolated * *row.raw;
    }
}

}  // namespace vslam
