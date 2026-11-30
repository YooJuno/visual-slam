#include "visual_slam/core.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace vslam {

cv::Matx33d Camera::matrix() const {
    return {fx, 0, cx, 0, fy, cy, 0, 0, 1};
}

bool Camera::valid(float z) const { return z >= min_depth && z <= max_depth; }

std::vector<cv::Point3f> Camera::lift(const std::vector<cv::Point2f>& pixels,
                                     const std::vector<float>& depths) const {
    std::vector<cv::Point2f> rays;
    if (!distortion.empty() && !pixels.empty()) {
        cv::undistortPoints(pixels, rays, matrix(), distortion);
    }
    std::vector<cv::Point3f> result;
    result.reserve(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto ray = distortion.empty()
            ? cv::Point2f((pixels[i].x - cx) / fx, (pixels[i].y - cy) / fy) : rays[i];
        result.emplace_back(ray.x * depths[i], ray.y * depths[i], depths[i]);
    }
    return result;
}

namespace {

Camera read_camera(const cv::FileNode& node) {
    Camera camera;
    node["fx"] >> camera.fx; node["fy"] >> camera.fy;
    node["cx"] >> camera.cx; node["cy"] >> camera.cy;
    node["width"] >> camera.width; node["height"] >> camera.height;
    node["depth_units_per_meter"] >> camera.units;
    if (!node["min_depth_m"].empty()) node["min_depth_m"] >> camera.min_depth;
    if (!node["max_depth_m"].empty()) node["max_depth_m"] >> camera.max_depth;
    if (!node["stereo_depth_uncertainty"].empty()) node["stereo_depth_uncertainty"] >> camera.stereo_uncertainty;
    if (!node["distortion"].empty()) node["distortion"] >> camera.distortion;
    if (!std::isfinite(camera.cx) || !std::isfinite(camera.cy) || !std::isfinite(camera.fx)
        || !std::isfinite(camera.fy) || !std::isfinite(camera.units) || !std::isfinite(camera.max_depth)
        || !std::isfinite(camera.stereo_uncertainty) || camera.stereo_uncertainty < 0
        || !(camera.fx > 0 && camera.fy > 0 && camera.units > 0 && camera.width > 0 && camera.height > 0
             && camera.min_depth > 0 && camera.max_depth > camera.min_depth)) {
        throw std::runtime_error("Invalid camera intrinsics or depth range");
    }
    return camera;
}

void write_camera(cv::FileStorage& out, const Camera& camera) {
    out << "fx" << camera.fx << "fy" << camera.fy << "cx" << camera.cx << "cy" << camera.cy
        << "width" << camera.width << "height" << camera.height << "depth_units_per_meter" << camera.units
        << "min_depth_m" << camera.min_depth << "max_depth_m" << camera.max_depth
        << "stereo_depth_uncertainty" << camera.stereo_uncertainty << "distortion" << "[";
    for (double coefficient : camera.distortion) out << coefficient;
    out << "]";
}

using Index = std::vector<std::pair<double, fs::path>>;
Index read_index(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path.string());
    Index rows;
    std::string line;
    while (std::getline(file, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
        std::istringstream stream(line);
        double time;
        std::string name;
        if (!(stream >> time >> name) || !std::isfinite(time)) {
            throw std::runtime_error("Invalid timestamp index: " + path.string());
        }
        rows.emplace_back(time, name);
    }
    std::sort(rows.begin(), rows.end());
    for (std::size_t i = 1; i < rows.size(); ++i) {
        if (rows[i].first <= rows[i-1].first) throw std::runtime_error("Duplicate timestamp in " + path.string());
    }
    return rows;
}

cv::Matx44d matrix(const Pose& pose) {
    cv::Matx44d m;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) m(i,j) = pose.matrix()(i,j);
    return m;
}

Pose pose_from(const cv::Mat& m) {
    if (m.rows != 4 || m.cols != 4 || m.type() != CV_64F || !cv::checkRange(m)) {
        throw std::runtime_error("Invalid pose in saved feature map");
    }
    Pose pose;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) pose.matrix()(i,j) = m.at<double>(i,j);
    return pose;
}

}  // namespace

Camera load_camera(const fs::path& file) {
    const cv::FileStorage storage(file.string(), cv::FileStorage::READ);
    if (!storage.isOpened()) throw std::runtime_error("Cannot read " + file.string());
    return read_camera(storage.root());
}

std::vector<Frame> load_frames(const fs::path& root, bool require_depth, double tolerance) {
    const auto images = read_index(root / "rgb.txt");
    const auto depths = fs::exists(root / "depth.txt") ? read_index(root / "depth.txt") : Index{};
    std::vector<std::tuple<double, std::size_t, std::size_t>> candidates;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const double time = images[i].first;
        const auto start = std::lower_bound(depths.begin(), depths.end(), time - tolerance,
            [](const auto& row, double stamp) { return row.first < stamp; });
        for (auto it = start; it != depths.end() && it->first <= time + tolerance; ++it) {
            candidates.emplace_back(std::abs(time - it->first), i, it - depths.begin());
        }
    }
    std::sort(candidates.begin(), candidates.end());
    std::vector<fs::path> assigned(images.size());
    std::vector<bool> used(depths.size(), false);
    for (const auto& [difference, i, j] : candidates) {
        (void)difference;
        if (assigned[i].empty() && !used[j]) {
            assigned[i] = root / depths[j].second;
            used[j] = true;
        }
    }
    std::vector<Frame> frames;
    for (std::size_t i = 0; i < images.size(); ++i) {
        if (!require_depth || !assigned[i].empty()) {
            frames.push_back({images[i].first, root / images[i].second, assigned[i]});
        }
    }
    if (frames.empty()) throw std::runtime_error("No usable frames in " + root.string());
    return frames;
}

cv::Mat read_color(const Frame& frame, const Camera& camera, bool gray) {
    const auto image = cv::imread(frame.image.string(), gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR);
    if (image.size() != cv::Size(camera.width, camera.height)) {
        throw std::runtime_error("Unreadable image or wrong dimensions: " + frame.image.string());
    }
    return image;
}

cv::Mat read_depth(const Frame& frame, const Camera& camera) {
    if (frame.depth.empty()) return {};
    const auto encoded = cv::imread(frame.depth.string(), cv::IMREAD_UNCHANGED);
    if (encoded.size() != cv::Size(camera.width, camera.height) || encoded.type() != CV_16UC1) {
        throw std::runtime_error("Expected aligned 16-bit depth: " + frame.depth.string());
    }
    cv::Mat depth;
    encoded.convertTo(depth, CV_32F, 1 / camera.units);
    return depth;
}

void write_pose(std::ostream& out, double stamp, const Pose& pose) {
    const Eigen::Quaterniond q(pose.linear());
    out << std::fixed << std::setprecision(6) << stamp << std::setprecision(9)
        << ' ' << pose.translation().x() << ' ' << pose.translation().y() << ' ' << pose.translation().z()
        << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
}

double angle_degrees(const Pose& pose) {
    return Eigen::AngleAxisd(pose.linear()).angle() * (180 / CV_PI);
}

double median(std::vector<double> values) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const auto mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : (values[mid] + values[mid-1]) * 0.5;
}

void save_feature_map(const FeatureMap& map, const fs::path& file) {
    const auto temporary = file.parent_path() / ".feature_map.tmp.yml.gz";
    cv::FileStorage out(temporary.string(), cv::FileStorage::WRITE | cv::FileStorage::BASE64);
    if (!out.isOpened()) throw std::runtime_error("Cannot write " + temporary.string());
    out << "format_version" << 1 << "camera" << "{";
    write_camera(out, map.camera);
    out << "}" << "keyframes" << "[";
    for (const auto& key : map.keys) {
        out << "{" << "timestamp" << key.frame.stamp << "pose" << cv::Mat(matrix(key.pose))
            << "points" << cv::Mat(key.landmarks.points) << "descriptors" << key.landmarks.descriptors
            << "signature" << key.signature << "}";
    }
    out << "]";
    out.release();
    fs::rename(temporary, file);
}

FeatureMap open_feature_map(const fs::path& file) {
    const cv::FileStorage in(file.string(), cv::FileStorage::READ);
    if (!in.isOpened() || static_cast<int>(in["format_version"]) != 1 || !in["keyframes"].isSeq()) {
        throw std::runtime_error("Cannot open a version 1 C++ feature map: " + file.string());
    }
    FeatureMap result{read_camera(in["camera"]), {}};
    for (const auto& node : in["keyframes"]) {
        Keyframe key;
        cv::Mat points, pose;
        node["timestamp"] >> key.frame.stamp;
        node["pose"] >> pose;
        node["points"] >> points;
        node["descriptors"] >> key.landmarks.descriptors;
        node["signature"] >> key.signature;
        if (points.type() != CV_32FC3 || points.cols != 1 || !cv::checkRange(points)
            || key.landmarks.descriptors.rows != points.rows || key.landmarks.descriptors.cols != 32
            || key.landmarks.descriptors.type() != CV_8U || key.signature.size() != cv::Size(3072, 1)
            || key.signature.type() != CV_32F || !cv::checkRange(key.signature)) {
            throw std::runtime_error("Invalid landmarks or signature in feature map");
        }
        key.landmarks.points.assign(points.begin<cv::Point3f>(), points.end<cv::Point3f>());
        key.pose = pose_from(pose);
        result.keys.push_back(std::move(key));
    }
    if (result.keys.empty()) throw std::runtime_error("Empty feature map");
    return result;
}

void prepare_stereo(const fs::path& source, const fs::path& output, int limit, const fs::path& reference,
                    int depth_stride) {
    std::ifstream time_file(source / "times.txt"), calib(source / "calib.txt");
    if (!time_file || !calib || fs::exists(output)) {
        throw std::runtime_error("stereo requires KITTI calib.txt/times.txt and a new output directory");
    }
    std::ifstream truth;
    if (!reference.empty()) {
        truth.open(reference);
        if (!truth) throw std::runtime_error("Cannot read KITTI poses: " + reference.string());
    }
    cv::Matx34d left_matrix, right_matrix;
    bool left_read = false, right_read = false;
    std::string line;
    while (std::getline(calib, line)) {
        std::istringstream row(line);
        std::string name;
        row >> name;
        if (name != "P0:" && name != "P1:") continue;
        auto& projection = name == "P0:" ? left_matrix : right_matrix;
        for (double& v : projection.val) {
            if (!(row >> v) || !std::isfinite(v)) throw std::runtime_error("Invalid KITTI projection");
        }
        (name == "P0:" ? left_read : right_read) = true;
    }
    const auto example = cv::imread((source / "image_0/000000.png").string(), cv::IMREAD_GRAYSCALE);
    if (!left_read || !right_read || example.empty()) throw std::runtime_error("Missing KITTI stereo data");
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < (r == 0 ? 3 : 4); ++col) {
            if (std::abs(left_matrix(r,col) - right_matrix(r,col)) > 1e-7) {
                throw std::runtime_error("Expected rectified kit with shared intrinsics");
            }
        }
    }
    Camera camera{left_matrix(0,0), left_matrix(1,1), left_matrix(0,2), left_matrix(1,2),
                  example.cols, example.rows, 1000, 3.5, 60.0, 0.001, {}};
    const double fb = left_matrix(0,3) - right_matrix(0,3);
    const int span = 16 * static_cast<int>(std::ceil(fb / camera.min_depth / 16));
    if (span <= 0 || span >= camera.width) throw std::runtime_error("Invalid stereo baseline");

    const auto make = [span](int start) {
        return cv::StereoSGBM::create(start, span, 5, 8*25, 32*25, 1, 0, 11, 70, 2,
                                      cv::StereoSGBM::MODE_SGBM_3WAY);
    };
    const auto left = make(0), right = make(-span);
    const auto tag = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto staging = output.parent_path() / ("." + output.filename().string() + "." + std::to_string(tag));
    fs::create_directories(staging.parent_path().empty() ? fs::path(".") : staging.parent_path());
    if (!fs::create_directory(staging)) throw std::runtime_error("Cannot create stereo staging directory");
    struct Cleanup {
        fs::path directory;
        ~Cleanup() { std::error_code ec; fs::remove_all(directory,ec); }
    } cleanup{staging};
    fs::create_directory(staging / "rgb");
    fs::create_directory(staging / "depth");
    cv::FileStorage camera_file((staging / "camera.json").string(), cv::FileStorage::WRITE);
    write_camera(camera_file, camera);
    camera_file.release();
    std::ofstream rgb(staging / "rgb.txt"), depth(staging / "depth.txt"), groundtruth;
    if (truth.is_open()) {
        groundtruth.open(staging / "groundtruth.txt");
        groundtruth << "# timestamp tx ty tz qx qy qz qw\n";
    }
    double ts, first_stamp = 0, last_stamp = -std::numeric_limits<double>::infinity();
    std::vector<double> coverage;
    int index = 0;
    for (; (limit <= 0 || index < limit) && time_file >> ts; ++index) {
        if (!std::isfinite(ts) || ts <= last_stamp) throw std::runtime_error("Invalid KITTI timestamp order");
        if (index == 0) first_stamp = ts;
        last_stamp = ts;
        std::ostringstream name;
        name << std::setfill('0') << std::setw(6) << index << ".png";
        const auto left_path = source / "image_0" / name.str();
        const auto first = cv::imread(left_path.string(), cv::IMREAD_GRAYSCALE);
        if (first.size() != example.size()) {
            throw std::runtime_error("Missing or malformed left image " + name.str());
        }
        if (index % depth_stride == 0) {
            const auto second = cv::imread((source / "image_1" / name.str()).string(), cv::IMREAD_GRAYSCALE);
            if (second.size() != example.size()) {
                throw std::runtime_error("Missing or malformed right image " + name.str());
            }
            cv::Mat dl, dr;
            left->compute(first, second, dl);
            right->compute(second, first, dr);
            cv::Mat encoded(first.size(), CV_16U, cv::Scalar(0));
            for (int y = 0; y < first.rows; ++y) {
                for (int x = 0; x < first.cols; ++x) {
                    const double disparity = dl.at<short>(y,x) / 16.0;
                    const int u = static_cast<int>(std::nearbyint(x - disparity));
                    if (disparity <= 0 || u < 0 || u >= first.cols) continue;
                    const double reverse = dr.at<short>(y,u) / 16.0;
                    const float z = static_cast<float>(fb / disparity);
                    if (reverse >= -span && std::abs(disparity + reverse) <= 1.25 && camera.valid(z)) {
                        encoded.at<unsigned short>(y,x) = static_cast<unsigned short>(std::nearbyint(camera.units * z));
                    }
                }
            }
            if (!cv::imwrite((staging / "depth" / name.str()).string(), encoded, {cv::IMWRITE_PNG_COMPRESSION, 1})) {
                throw std::runtime_error("Cannot write stereo depth");
            }
            depth << std::fixed << std::setprecision(6) << ts << " depth/" << name.str() << '\n';
            coverage.push_back(static_cast<double>(cv::countNonZero(encoded)) / encoded.total());
        }
        fs::copy_file(left_path, staging / "rgb" / name.str());
        rgb << std::fixed << std::setprecision(6) << ts << " rgb/" << name.str() << '\n';
        if (truth.is_open()) {
            Pose pose = Pose::Identity();
            for (int r = 0; r < 3; ++r) for (int col = 0; col < 4; ++col) {
                if (!(truth >> pose.matrix()(r,col)) || !std::isfinite(pose.matrix()(r,col))) {
                    throw std::runtime_error("Incomplete KITTI pose at index " + std::to_string(index));
                }
            }
            write_pose(groundtruth,ts,pose);
        }
    }
    rgb.close();
    depth.close();
    if (groundtruth.is_open()) groundtruth.close();
    std::ofstream meta(staging / "stereo.json");
    meta << std::setprecision(12) << "{\n  \"sequence\": \"" << source.lexically_normal().filename().string()
         << "\",\n  \"pairs\": " << index << ",\n  \"first_frame\": 0,\n  \"stride\": 1,\n  \"baseline_m\": "
         << fb / camera.fx << ",\n  \"depth_stride\": " << depth_stride << ",\n  \"depth_pairs\": " << coverage.size()
         << ",\n  \"duration_s\": " << last_stamp - first_stamp
         << ",\n  \"median_valid_depth_fraction\": " << median(std::move(coverage)) << "\n}\n";
    meta.close();
    if (index == 0 || !rgb || !depth || !groundtruth || !meta) throw std::runtime_error("Could not write stereo sequence");
    fs::rename(staging,output);
}

}  // namespace vslam
