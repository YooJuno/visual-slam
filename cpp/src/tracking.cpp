#include "visual_slam/core.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace vslam {
namespace {

constexpr float missing_depth = std::numeric_limits<float>::quiet_NaN();

float depth_at(const cv::Mat& depth, const cv::Point2f& point, const Camera& camera, bool check_edge) {
    if (depth.empty()) return missing_depth;
    const int x = cvRound(point.x), y = cvRound(point.y);
    if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) return missing_depth;
    const float z = depth.at<float>(y,x);
    if (!camera.valid(z)) return missing_depth;
    if (check_edge) {
        for (const auto& step : {cv::Point(-1,0), {1,0}, {0,-1}, {0,1}}) {
            const auto neighbor = depth.at<float>(std::clamp(y + step.y, 0, depth.rows - 1),
                                                  std::clamp(x + step.x, 0, depth.cols - 1));
            if (neighbor != 0 && std::abs(neighbor - z) >= 0.08 + 0.03 * z) return missing_depth;
        }
    }
    return z;
}

Pose camera_transform(const cv::Vec3d& rvec, const cv::Vec3d& tvec) {
    cv::Matx33d r;
    cv::Rodrigues(rvec, r);
    Pose result = Pose::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) result.linear()(i,j) = r(i,j);
        result.translation()[i] = tvec[i];
    }
    return result;
}

}  // namespace

Tracker::Tracker(const Camera& camera, int count)
    : camera_(camera), orb_(cv::ORB::create(count, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12)),
      matcher_(cv::NORM_HAMMING) {}

Observation Tracker::extract(const cv::Mat& gray, const cv::Mat& depth) const {
    std::vector<cv::KeyPoint> keypoints;
    Observation result;
    orb_->detectAndCompute(gray, cv::noArray(), keypoints, result.descriptors);
    result.pixels.reserve(keypoints.size());
    result.depths.reserve(keypoints.size());
    for (const auto& point : keypoints) {
        result.pixels.push_back(point.pt);
        result.depths.push_back(depth_at(depth, point.pt, camera_, true));
    }
    return result;
}

Landmarks Tracker::lift(const Observation& observed) const {
    Landmarks result;
    std::vector<float> depths;
    for (int i = 0; i < observed.descriptors.rows; ++i) {
        if (!std::isfinite(observed.depths[i])) continue;
        result.pixels.push_back(observed.pixels[i]);
        depths.push_back(observed.depths[i]);
        result.descriptors.push_back(observed.descriptors.row(i));
    }
    result.points = camera_.lift(result.pixels, depths);
    return result;
}

std::optional<Match> Tracker::estimate(const Landmarks& reference, const Observation& current,
                                       MatchPolicy policy, bool record) const {
    if (reference.descriptors.rows < policy.min_inliers || current.descriptors.rows < policy.min_inliers) {
        return std::nullopt;
    }
    std::vector<std::vector<cv::DMatch>> pairs;
    matcher_.knnMatch(current.descriptors, reference.descriptors, pairs, 2);
    std::vector<cv::DMatch> good;
    for (const auto& pair : pairs) {
        if (pair.size() == 2 && pair[0].distance < 72 && pair[0].distance < 0.78 * pair[1].distance) {
            good.push_back(pair[0]);
        }
    }
    std::stable_sort(good.begin(), good.end(),
                     [](const auto& a, const auto& b) { return a.distance < b.distance; });
    std::vector<bool> used(reference.points.size(), false);
    Landmarks candidates;
    Observation matched;
    for (const auto& m : good) {
        if (used[m.trainIdx]) continue;
        used[m.trainIdx] = true;
        candidates.points.push_back(reference.points[m.trainIdx]);
        if (record) candidates.pixels.push_back(reference.pixels[m.trainIdx]);
        matched.pixels.push_back(current.pixels[m.queryIdx]);
        matched.depths.push_back(current.depths[m.queryIdx]);
    }
    return solve(candidates, matched, policy, record);
}

std::optional<Match> Tracker::solve(const Landmarks& candidates, const Observation& matches,
                                    MatchPolicy policy, bool record) const {
    if (candidates.points.size() < static_cast<std::size_t>(policy.min_inliers)) return std::nullopt;
    cv::Vec3d rvec, tvec;
    std::vector<int> indices;
    if (!cv::solvePnPRansac(candidates.points, matches.pixels, camera_.matrix(), camera_.distortion,
                            rvec, tvec, false, 120, 2.8, 0.995, indices, cv::SOLVEPNP_EPNP)) {
        return std::nullopt;
    }
    const Pose query_from_reference = camera_transform(rvec, tvec);
    std::vector<cv::Point3f> object;
    std::vector<cv::Point2f> target;
    Match result;
    for (const int i : indices) {
        const auto& p = candidates.points[i];
        const double predicted = (query_from_reference * Eigen::Vector3d(p.x,p.y,p.z)).z();
        const double measured = matches.depths[i];
        const double tolerance = 0.10 + 0.04 * measured + camera_.stereo_uncertainty * measured * measured;
        if (predicted <= 0 || (std::isfinite(measured) && std::abs(predicted - measured) > tolerance)) continue;
        object.push_back(p);
        target.push_back(matches.pixels[i]);
        if (record) result.previous.push_back(candidates.pixels[i]);
    }
    result.inliers = static_cast<int>(object.size());
    result.ratio = static_cast<double>(object.size()) / candidates.points.size();
    if (result.inliers < policy.min_inliers || result.ratio < policy.min_ratio) return std::nullopt;
    std::vector<cv::Point2f> hull;
    cv::convexHull(target, hull);
    if (cv::contourArea(hull) < policy.min_area * camera_.width * camera_.height) return std::nullopt;
    cv::solvePnPRefineLM(object, target, camera_.matrix(), camera_.distortion, rvec, tvec);
    std::vector<cv::Point2f> projected;
    cv::projectPoints(object, rvec, tvec, camera_.matrix(), camera_.distortion, projected);
    std::vector<double> residuals;
    for (std::size_t i = 0; i < target.size(); ++i) residuals.push_back(cv::norm(target[i] - projected[i]));
    result.median_error = median(std::move(residuals));
    result.ref_from_query = camera_transform(rvec, tvec).inverse();
    if (!result.ref_from_query.matrix().allFinite() || !std::isfinite(result.median_error)) return std::nullopt;
    if (record) result.current = std::move(target);
    return result;
}

std::optional<Match> Tracker::flow(const Observation& reference, const cv::Mat& before, const cv::Mat& after,
                                   const cv::Mat& depth, bool record) const {
    std::vector<cv::Point2f> source, forward, reverse;
    std::vector<float> depths, accepted;
    for (std::size_t i = 0; i < reference.pixels.size(); ++i) {
        if (!std::isfinite(reference.depths[i])) continue;
        source.push_back(reference.pixels[i]);
        depths.push_back(reference.depths[i]);
    }
    if (source.size() < 24) return std::nullopt;
    std::vector<unsigned char> valid_forward, valid_reverse;
    cv::calcOpticalFlowPyrLK(before, after, source, forward, valid_forward, cv::noArray(), {25,25}, 3);
    cv::calcOpticalFlowPyrLK(after, before, forward, reverse, valid_reverse, cv::noArray(), {25,25}, 3);
    Landmarks landmarks;
    Observation observed;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const auto& p = forward[i];
        if (!valid_forward[i] || !valid_reverse[i] || cv::norm(reverse[i] - source[i]) > 1.2
            || p.x < 1 || p.x >= camera_.width-1 || p.y < 1 || p.y >= camera_.height-1) continue;
        landmarks.pixels.push_back(source[i]);
        accepted.push_back(depths[i]);
        observed.pixels.push_back(p);
        observed.depths.push_back(depth_at(depth, p, camera_, false));
    }
    landmarks.points = camera_.lift(landmarks.pixels, accepted);
    return solve(landmarks, observed, {24, 0.34, 0.016}, record);
}

cv::Mat orb_signature(const cv::Mat& descriptors) {
    // Stable bit positions from the Python baseline, with one 256-word histogram per group.
    constexpr int bits[12][8] = {
        {145,83,255,126,58,109,27,19}, {40,139,11,158,171,210,198,108},
        {84,57,185,114,203,181,253,148}, {16,50,131,77,81,117,143,110},
        {236,206,252,149,170,56,111,63}, {20,91,214,200,194,12,67,197},
        {118,155,28,30,211,34,230,154}, {93,188,10,48,136,29,15,102},
        {70,99,120,209,180,90,94,199}, {151,86,212,129,7,247,101,217},
        {14,88,147,244,165,92,240,173}, {204,229,159,35,231,177,23,47}
    };
    cv::Mat hist = cv::Mat::zeros(1, 3072, CV_32F);
    auto* bins = hist.ptr<float>();
    for (int i = 0; i < descriptors.rows; ++i) {
        const auto* row = descriptors.ptr<unsigned char>(i);
        for (int group = 0; group < 12; ++group) {
            int word = 0;
            for (int j = 0; j < 8; ++j) {
                const int bit = bits[group][j];
                word |= ((row[bit / 8] >> (7-bit%8)) & 1) << j;
            }
            ++bins[256 * group + word];
        }
    }
    cv::sqrt(hist, hist);
    return hist;
}

Retrieval::Retrieval(const FeatureMap& map) {
    for (const auto& key : map.keys) index_.push_back(key.signature);
    weights_ = cv::Mat::zeros(1, index_.cols, CV_32F);
    for (int col = 0; col < index_.cols; ++col) {
        weights_.at<float>(col) = std::log1p(static_cast<float>(index_.rows) /
                                            (1 + cv::countNonZero(index_.col(col))));
    }
    for (int i = 0; i < index_.rows; ++i) {
        cv::Mat row = index_.row(i);
        cv::multiply(row, weights_, row);
        row /= std::max(cv::norm(row), 1e-6);
    }
}

std::vector<int> Retrieval::rank(const cv::Mat& signature, std::vector<int> candidates, int limit) const {
    const cv::Mat query = signature.mul(weights_);
    std::vector<std::pair<double,int>> scores;
    scores.reserve(candidates.size());
    for (int i : candidates) scores.emplace_back(-index_.row(i).dot(query), i);
    if (limit > 0 && scores.size() > static_cast<std::size_t>(limit)) {
        std::partial_sort(scores.begin(), scores.begin() + limit, scores.end());
        scores.resize(limit);
    } else {
        std::sort(scores.begin(), scores.end());
    }
    candidates.clear();
    for (const auto& entry : scores) candidates.push_back(entry.second);
    return candidates;
}

Mapping track(const std::vector<Frame>& frames, const Camera& camera, const TrackingOptions& options,
              std::ostream* matches, std::ostream* trace) {
    Mapping result;
    result.map.camera = camera;
    auto& keys = result.map.keys;
    Tracker tracker(camera, options.features);
    std::optional<Keyframe> last;
    cv::Mat last_image;
    const auto begin = std::chrono::steady_clock::now();
    if (matches) *matches << "timestamp_s,reference_timestamp_s,previous_x,previous_y,current_x,current_y\n";
    if (trace) *trace << "timestamp_s,tracked,pnp_inliers,reference_timestamp_s,method\n";
    for (const Frame& frame : frames) {
        const auto image = read_color(frame, camera, true);
        const auto depth = read_depth(frame, camera);
        Keyframe current;
        current.frame = frame;
        current.observation = tracker.extract(image, depth);
        current.landmarks = tracker.lift(current.observation);
        std::optional<Pose> pose;
        std::optional<Match> match;
        const Keyframe* reference = nullptr;
        const char* method = "lost";
        if (current.landmarks.points.size() >= 20) {
            if (!last) {
                pose = current.pose;
                method = "initial";
            } else {
                match = tracker.estimate(last->landmarks, current.observation, {}, matches != nullptr);
                if (match) reference = &*last;
                const auto recent = std::min<std::size_t>(3, keys.size());
                for (std::size_t i = 0; !match && i < recent; ++i) {
                    const auto& key = keys[keys.size() - 1 - i];
                    if (key.frame.stamp == last->frame.stamp) continue;
                    match = tracker.estimate(key.landmarks, current.observation, {}, matches != nullptr);
                    if (match) reference = &key;
                }
                if (match) method = "orb";
                if (!match && frame.stamp - last->frame.stamp <= 0.45) {
                    match = tracker.flow(last->observation, last_image, image, depth, matches != nullptr);
                    if (match) {
                        reference = &*last;
                        ++result.optical_flow;
                        method = "flow";
                    }
                }
                if (reference) pose = reference->pose * match->ref_from_query;
            }
        }
        result.trajectory.push_back({frame, pose, pose});
        if (trace) {
            *trace << std::fixed << std::setprecision(6) << frame.stamp << ',' << (pose ? "true" : "false")
                   << ',' << (match ? match->inliers : 0) << ',';
            if (reference) *trace << reference->frame.stamp;
            *trace << ',' << method << '\n';
        }
        if (matches && match && reference) {
            for (std::size_t i = 0; i < match->previous.size(); ++i) {
                *matches << std::fixed << std::setprecision(6) << frame.stamp << ',' << reference->frame.stamp
                         << ',' << std::setprecision(3) << match->previous[i].x << ',' << match->previous[i].y
                         << ',' << match->current[i].x << ',' << match->current[i].y << '\n';
            }
        }
        if (!pose) continue;
        current.pose = *pose;
        if (keys.empty() || [&] {
                const Pose relative = keys.back().pose.inverse() * current.pose;
                return relative.translation().norm() >= options.keyframe_m || angle_degrees(relative) >= 9
                    || frame.stamp - keys.back().frame.stamp >= 0.9;
            }()) {
            current.signature = orb_signature(current.observation.descriptors);
            keys.push_back(current);
        }
        last = std::move(current);
        last_image = image;
    }
    if (keys.empty()) throw std::runtime_error("Could not initialize from any RGB-D frame");
    result.front_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count()
        / frames.size();
    return result;
}

}  // namespace vslam
