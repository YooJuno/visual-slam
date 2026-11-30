#pragma once

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <vector>

namespace vslam {
namespace fs = std::filesystem;
using Pose = Eigen::Isometry3d;

struct Camera {
    double fx = 0, fy = 0, cx = 0, cy = 0;
    int width = 0, height = 0;
    double units = 1000, min_depth = 0.25, max_depth = 6, stereo_uncertainty = 0;
    std::vector<double> distortion;

    cv::Matx33d matrix() const;
    bool valid(float z) const;
    std::vector<cv::Point3f> lift(const std::vector<cv::Point2f>& pixels,
                                 const std::vector<float>& depths) const;
};

struct Frame {
    double stamp;
    fs::path image;
    fs::path depth;
};

struct Observation {
    std::vector<cv::Point2f> pixels;
    cv::Mat descriptors;
    std::vector<float> depths;
};

struct Landmarks {
    std::vector<cv::Point3f> points;
    std::vector<cv::Point2f> pixels;
    cv::Mat descriptors;
};

struct Keyframe {
    Frame frame{};
    Pose pose = Pose::Identity();
    Landmarks landmarks;
    cv::Mat signature;
    Observation observation;
};

struct FeatureMap {
    Camera camera;
    std::vector<Keyframe> keys;
};

struct Match {
    Pose ref_from_query = Pose::Identity();
    int inliers = 0;
    double ratio = 0;
    double median_error = 0;
    std::vector<cv::Point2f> previous;
    std::vector<cv::Point2f> current;
};

struct MatchPolicy {
    int min_inliers = 16;
    double min_ratio = 0.24;
    double min_area = 0.008;
};

struct TrajectoryRow {
    Frame frame;
    std::optional<Pose> raw;
    std::optional<Pose> corrected;
};

struct TrackingOptions {
    int features = 2400;
    double keyframe_m = 3;
};

struct GraphOptions {
    bool loop = true;
    double min_time = 20;
    double min_travel = 60;
    double max_distance = 10;
    double max_angle = 30;
};

struct GridOptions {
    double resolution = 0.5, range = 24, min_height = 0.35, max_height = 2.2;
    std::optional<double> camera_height;
    std::optional<double> example_time;
};

struct LoopEdge {
    std::size_t reference, query;
    Pose relative;
    double weight;
    int inliers = 0;
    double raw_error = 0;
    double corrected_error = 0;
};

struct Mapping {
    FeatureMap map;
    std::vector<TrajectoryRow> trajectory;
    std::vector<LoopEdge> edges;
    int optical_flow = 0;
    double front_ms = 0;
};

class Tracker {
public:
    Tracker(const Camera& camera, int count);
    Observation extract(const cv::Mat& gray, const cv::Mat& depth) const;
    Landmarks lift(const Observation& observed) const;
    std::optional<Match> estimate(const Landmarks& reference, const Observation& current,
                                  MatchPolicy policy = {}, bool record = false) const;
    std::optional<Match> flow(const Observation& reference, const cv::Mat& before, const cv::Mat& after,
                              const cv::Mat& depth, bool record) const;
private:
    std::optional<Match> solve(const Landmarks& candidates, const Observation& matches,
                               MatchPolicy policy, bool record) const;
    const Camera& camera_;
    cv::Ptr<cv::ORB> orb_;
    cv::BFMatcher matcher_;
};

Camera load_camera(const fs::path& file);
std::vector<Frame> load_frames(const fs::path& root, bool require_depth, double tolerance = 0.02);
cv::Mat read_color(const Frame& frame, const Camera& camera, bool gray);
cv::Mat read_depth(const Frame& frame, const Camera& camera);
void prepare_stereo(const fs::path& source, const fs::path& output, int limit, const fs::path& reference,
                    int depth_stride = 1);
void save_feature_map(const FeatureMap& map, const fs::path& file);
FeatureMap open_feature_map(const fs::path& file);
void write_pose(std::ostream& out, double stamp, const Pose& pose);
double angle_degrees(const Pose& pose);
double median(std::vector<double> values);

cv::Mat orb_signature(const cv::Mat& descriptors);
class Retrieval {
public:
    explicit Retrieval(const FeatureMap& map);
    std::vector<int> rank(const cv::Mat& signature, std::vector<int> candidates, int limit) const;
private:
    cv::Mat index_, weights_;
};

Mapping track(const std::vector<Frame>& frames, const Camera& camera, const TrackingOptions& options,
              std::ostream* matches = nullptr, std::ostream* trace = nullptr);
void optimize_graph(Mapping& mapping, const GraphOptions& options, int threads);
void export_geometry(const FeatureMap& map, const fs::path& output, const GridOptions* grid,
                     std::optional<double> voxel);

}  // namespace vslam
