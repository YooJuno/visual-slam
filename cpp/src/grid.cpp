#include "visual_slam/core.hpp"

#include <Eigen/SVD>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

namespace vslam {
namespace {

struct Samples {
    std::vector<cv::Point3f> points;
    std::vector<cv::Point2f> pixels;
};

Samples sample(const Camera& camera, const cv::Mat& depth, int step) {
    Samples result;
    std::vector<float> z;
    for (int y = 0; y < depth.rows; y += step) {
        for (int x = 0; x < depth.cols; x += step) {
            const float value = depth.at<float>(y,x);
            if (!camera.valid(value)) continue;
            result.pixels.emplace_back(x,y);
            z.push_back(value);
        }
    }
    result.points = camera.lift(result.pixels, z);
    return result;
}

Eigen::Vector3d vector(const cv::Point3f& p) { return {p.x,p.y,p.z}; }

struct Ground {
    Eigen::Vector3d up;
    double height;
};

std::optional<Ground> estimate_ground(const Samples& depth_samples, std::optional<double> expected = {}) {
    std::vector<Eigen::Vector3d> candidates;
    for (const auto& p : depth_samples.points) {
        if (p.z > 1.2 && p.z < 14 && p.y > 0.22 && std::abs(p.x) < 0.44*p.z) {
            candidates.push_back(vector(p));
        }
    }
    if (candidates.size() < 60) return std::nullopt;
    std::mt19937 rng(29);
    if (candidates.size() > 1300) {
        std::shuffle(candidates.begin(), candidates.end(), rng);
        candidates.resize(1300);
    }
    const double vertical = std::cos(20*CV_PI / 180);
    std::uniform_int_distribution<std::size_t> index(0,candidates.size()-1);
    std::vector<std::size_t> best;
    const auto valid = [&](const Eigen::Vector3d& normal, double height) {
        return -normal.y() > vertical && height > 0.30 && height < 3.8
            && (!expected || std::abs(*expected-height) <= 0.45);
    };
    for (int k = 0; k < 160; ++k) {
        const auto& a = candidates[index(rng)];
        const auto& b = candidates[index(rng)];
        const auto& c = candidates[index(rng)];
        Eigen::Vector3d normal = (b-a).cross(c-a);
        if (normal.norm() < 0.02) continue;
        normal.normalize();
        if (normal.y() > 0) normal *= -1;
        const double height = -normal.dot(a);
        if (!valid(normal,height)) continue;
        std::vector<std::size_t> inliers;
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            if (std::abs(normal.dot(candidates[j]) + height) < 0.07 + 0.008*candidates[j].z()) inliers.push_back(j);
        }
        if (inliers.size() > best.size()) best = std::move(inliers);
    }
    if (best.size() < std::max<std::size_t>(45, 0.15*candidates.size())) return std::nullopt;
    Eigen::MatrixXd plane(best.size(),3);
    for (std::size_t i = 0; i < best.size(); ++i) plane.row(i) = candidates[best[i]].transpose();
    const Eigen::Vector3d center = plane.colwise().mean();
    plane.rowwise() -= center.transpose();
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(plane,Eigen::ComputeThinV);
    Eigen::Vector3d normal = svd.matrixV().col(2);
    if (normal.y() > 0) normal *= -1;
    const double height = -normal.dot(center);
    if (svd.singularValues()[1] < 1.5 || !valid(normal,height)) return std::nullopt;
    return Ground{normal,height};
}

struct GridFrame {
    Eigen::Vector2d origin;
    std::vector<Eigen::Vector2d> ground;
    std::vector<Eigen::Vector2d> obstacles;
};

using Cell = std::array<int,2>;
using Voxel = std::array<int,3>;
struct AccumulatedPoint {
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    Eigen::Vector3d rgb = Eigen::Vector3d::Zero();
    unsigned count = 0;
};

void save_ply(const fs::path& file, const std::map<Voxel,AccumulatedPoint>& cloud) {
    std::ofstream out(file);
    out << "ply\nformat ascii 1.0\nelement vertex " << cloud.size()
        << "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    out << std::fixed << std::setprecision(5);
    for (const auto& [cell, point] : cloud) {
        (void)cell;
        const Eigen::Vector3d p = point.xyz / point.count;
        const Eigen::Vector3i rgb = (point.rgb / point.count).array().round().cast<int>();
        out << p.x() << ' ' << p.y() << ' ' << p.z() << ' ' << rgb.x() << ' ' << rgb.y() << ' ' << rgb.z() << '\n';
    }
    if (!out) throw std::runtime_error("Cannot write " + file.string());
}

void save_grid(const fs::path& output, const std::vector<GridFrame>& observations,
               const std::vector<Eigen::Vector2d>& trajectory, const GridOptions& options,
               const Ground& origin_ground, const Eigen::Matrix3d& axes, int fitted) {
    if (observations.empty()) throw std::runtime_error("No ground or obstacle observations for the grid");
    Eigen::Vector2d low = trajectory.front(), high = trajectory.front();
    const auto extend = [&](const Eigen::Vector2d& p) { low = low.cwiseMin(p); high = high.cwiseMax(p); };
    for (const auto& p : trajectory) extend(p);
    for (const auto& row : observations) {
        for (const auto& p : row.ground) extend(p);
        for (const auto& p : row.obstacles) extend(p);
    }
    const Eigen::Array2d origin = (low.array()/options.resolution).floor()-1;
    const Eigen::Array2d size = (high.array()/options.resolution).floor()-origin+2;
    if (!size.isFinite().all() || (size <= 0).any() || size.prod() > 4000000) {
        throw std::runtime_error("Grid exceeds four million cells; use a coarser resolution");
    }
    const int w = static_cast<int>(size.x()), h = static_cast<int>(size.y());
    const auto cell = [&](const Eigen::Vector2d& p) {
        const Eigen::Vector2i a = ((p.array()/options.resolution).floor()-origin).cast<int>();
        return Cell{a.x(),a.y()};
    };
    cv::Mat hits = cv::Mat::zeros(h,w,CV_32S), misses = cv::Mat::zeros(h,w,CV_32S);
    cv::Mat free;
    for (const auto& row : observations) {
        free = cv::Mat::zeros(h,w,CV_8U);
        const auto from = cell(row.origin);
        std::set<Cell> ground, occupied;
        for (const auto& point : row.ground) ground.insert(cell(point));
        for (const auto& point : row.obstacles) occupied.insert(cell(point));
        for (const auto& to : ground) cv::line(free,{from[0],from[1]},{to[0],to[1]},cv::Scalar(1),1,cv::LINE_8);
        for (const auto& to : occupied) {
            free.at<unsigned char>(to[1],to[0]) = 0;
            ++hits.at<int>(to[1],to[0]);
        }
        cv::add(misses,free,misses,cv::noArray(),CV_32S);
    }
    cv::Mat grid(h,w,CV_8U);
    int unknown = 0, clear = 0, occupied = 0;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const int count = hits.at<int>(y,x);
        const int score = 3*count-misses.at<int>(y,x);
        auto& value = grid.at<unsigned char>(h-1-y,x);
        if (score <= -2) { value = 254; ++clear; }
        else if (count >= 2 && score >= 2) { value = 0; ++occupied; }
        else { value = 205; ++unknown; }
    }
    cv::Mat preview;
    cv::cvtColor(grid,preview,cv::COLOR_GRAY2BGR);
    std::vector<cv::Point> path;
    for (const auto& p : trajectory) {
        const auto i = cell(p);
        path.emplace_back(i[0],h-1-i[1]);
    }
    if (path.size() > 1) cv::polylines(preview,path,false,{148,87,0},2,cv::LINE_AA);
    cv::circle(preview,path.front(),4,{88,127,0},-1,cv::LINE_AA);
    cv::circle(preview,path.back(),4,{24,67,192},-1,cv::LINE_AA);
    if (!cv::imwrite((output / "occupancy.pgm").string(),grid)
        || !cv::imwrite((output / "occupancy-preview.png").string(),preview)) {
        throw std::runtime_error("Cannot write the occupancy raster");
    }
    const Eigen::Vector2d metres = origin * options.resolution;
    std::ofstream yaml(output / "occupancy.yaml");
    yaml << std::setprecision(10) << "image: occupancy.pgm\nmode: trinary\nresolution: " << options.resolution
         << "\norigin: [" << metres.x() << ", " << metres.y() << ", 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n";
    std::ofstream json(output / "occupancy.json");
    json << std::setprecision(12) << "{\n  \"resolution_m\": " << options.resolution
         << ",\n  \"origin_xy_m\": [" << metres.x() << ", " << metres.y() << "]"
         << ",\n  \"width_cells\": " << w << ",\n  \"height_cells\": " << h
         << ",\n  \"ground_fit_keyframes\": " << fitted
         << ",\n  \"integrated_keyframes\": " << observations.size()
         << ",\n  \"camera_height_m\": " << origin_ground.height
         << ",\n  \"max_range_m\": " << options.range
         << ",\n  \"obstacle_height_m\": [" << options.min_height << ", " << options.max_height << "]"
         << ",\n  \"unknown_cells\": " << unknown << ",\n  \"free_cells\": " << clear
         << ",\n  \"occupied_cells\": " << occupied << ",\n  \"optical_map_from_grid\": [";
    const Eigen::Vector3d floor = -origin_ground.up * origin_ground.height;
    for (int r = 0; r < 3; ++r) {
        json << "\n    [" << axes(r,0) << ", " << axes(r,1) << ", " << axes(r,2) << ", " << floor[r] << "],";
    }
    json << "\n    [0, 0, 0, 1]\n  ]\n}\n";
    if (!yaml || !json) throw std::runtime_error("Cannot write grid metadata");
}

}  // namespace

void export_geometry(const FeatureMap& map, const fs::path& output, const GridOptions* grid,
                     std::optional<double> voxel) {
    std::optional<Ground> initial;
    Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
    const Keyframe* example = nullptr;
    if (grid) {
        const auto depth = read_depth(map.keys.front().frame,map.camera);
        initial = grid->camera_height ? std::make_optional(Ground{{0,-1,0},*grid->camera_height})
                                      : estimate_ground(sample(map.camera,depth,7));
        if (!initial) throw std::runtime_error("Could not estimate the first ground plane; set --camera-height or --no-grid");
        const auto& up = initial->up;
        axes.col(0) = (Eigen::Vector3d::UnitZ() - up*up.z()).normalized();
        axes.col(1) = up.cross(axes.col(0));
        axes.col(2) = up;
        if (grid->example_time) {
            example = &*std::min_element(map.keys.begin(),map.keys.end(),[&](const auto& a, const auto& b) {
                return std::abs(a.frame.stamp-*grid->example_time) < std::abs(b.frame.stamp-*grid->example_time);
            });
        }
    }
    std::map<Voxel,AccumulatedPoint> cloud;
    std::vector<GridFrame> observations;
    std::vector<Eigen::Vector2d> trajectory;
    int fits = 0;
    for (const auto& key : map.keys) {
        const auto depth = read_depth(key.frame,map.camera);
        if (voxel) {
            const auto image = read_color(key.frame,map.camera,false);
            const Samples points = sample(map.camera,depth,6);
            for (std::size_t i = 0; i < points.points.size(); ++i) {
                const Eigen::Vector3d p = key.pose * vector(points.points[i]);
                const Eigen::Vector3i bin = (p.array()/ *voxel).floor().cast<int>();
                auto& vertex = cloud[{bin.x(),bin.y(),bin.z()}];
                const auto color = image.at<cv::Vec3b>(cvRound(points.pixels[i].y),cvRound(points.pixels[i].x));
                vertex.xyz += p;
                vertex.rgb += Eigen::Vector3d(color[2],color[1],color[0]);
                ++vertex.count;
            }
        }
        if (!grid) continue;
        const Samples samples = sample(map.camera,depth,7);
        const auto local = grid->camera_height ? std::nullopt : estimate_ground(samples,initial->height);
        if (local) ++fits;
        GridFrame row;
        const auto basis = axes.leftCols<2>().transpose();
        row.origin = basis * key.pose.translation();
        trajectory.push_back(row.origin);
        std::ofstream debug;
        if (&key == example) {
            debug.open(output / "grid-example.csv");
            if (!debug) throw std::runtime_error("Cannot open grid-example.csv");
            debug << "u,v,x_m,y_m,height_m,class\n" << std::setprecision(12);
        }
        for (std::size_t i = 0; i < samples.points.size(); ++i) {
            const Eigen::Vector3d camera = vector(samples.points[i]);
            const Eigen::Vector3d world = key.pose * camera;
            const Eigen::Vector2d xy = basis * world;
            if ((xy-row.origin).norm() > grid->range) continue;
            const double height = local ? local->up.dot(camera)+local->height
                                        : initial->up.dot(world)+initial->height;
            const bool ground = height >= -0.19 && height < grid->min_height;
            const bool obstacle = height >= grid->min_height && height <= grid->max_height;
            if (ground) row.ground.push_back(xy);
            if (obstacle) row.obstacles.push_back(xy);
            if (&key == example && (ground || obstacle)) {
                debug << samples.pixels[i].x << ',' << samples.pixels[i].y << ',' << xy.x() << ',' << xy.y()
                      << ',' << height << ',' << (ground ? "ground" : "obstacle") << '\n';
            }
        }
        if (&key == example) {
            debug.close();
            cv::FileStorage meta((output / "grid-example.json").string(),cv::FileStorage::WRITE);
            if (!debug || !meta.isOpened()) throw std::runtime_error("Cannot write the grid example");
            meta << "timestamp_s" << key.frame.stamp << "camera_xy_m" << "[" << row.origin.x() << row.origin.y() << "]"
                 << "local_ground_fit" << static_cast<int>(local.has_value())
                 << "ground_samples" << static_cast<int>(row.ground.size())
                 << "obstacle_samples" << static_cast<int>(row.obstacles.size());
        }
        if (!row.ground.empty() || !row.obstacles.empty()) observations.push_back(std::move(row));
    }
    if (voxel) save_ply(output / "map.ply",cloud);
    if (grid) save_grid(output,observations,trajectory,*grid,*initial,axes,fits);
}

}  // namespace vslam
