#include "visual_slam/core.hpp"

#include <opencv2/core/version.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace vslam {
namespace {

constexpr const char* usage = R"(visual_slam stereo KITTI_SEQUENCE OUTPUT [--limit N] [--threads N] [--reference FILE]
    [--depth-stride N]  Keep all left images and compute depth every N frames
visual_slam map RGBD_DATASET OUTPUT [--camera FILE] [--stride N] [--offset N] [--limit N]
    [--loop off|global] [--loop-min-s S] [--loop-min-m M] [--keyframe-m M]
    [--features N] [--threads N] [--trace] [--no-grid] [--voxel-m M]
    [--grid-resolution M] [--grid-range M] [--obstacle-min M] [--camera-height M] [--grid-example-s S]
visual_slam grid RGBD_DATASET FEATURE_MAP OUTPUT [--threads N] [--grid-resolution M]
    [--grid-range M] [--obstacle-min M] [--camera-height M] [--grid-example-s S]
visual_slam localize DATASET FEATURE_MAP OUTPUT [--camera FILE] [--stride N] [--offset N]
    [--limit N] [--features N] [--threads N] [--candidates N] [--rgb-only]
)";

struct Options {
    std::string command;
    fs::path dataset, output, saved_map, calibration, reference;
    int stride = 1, offset = 0, limit = 0, threads = 2, candidates = 16, depth_stride = 1;
    bool grid = true, rgb_only = false, trace = false;
    double voxel = 0.25;
    TrackingOptions tracking;
    GraphOptions graph;
    GridOptions occupancy;
};

Options parse(int argc, char** argv) {
    Options options;
    if (argc < 4) throw std::runtime_error(usage);
    options.command = argv[1];
    options.dataset = argv[2];
    int next = 4;
    if (options.command == "localize" || options.command == "grid") {
        if (argc < 5) throw std::runtime_error(usage);
        options.saved_map = argv[3];
        next = 5;
    } else if (options.command != "map" && options.command != "stereo") {
        throw std::runtime_error(usage);
    }
    options.output = argv[next-1];
    const bool mapping = options.command == "map", localization = options.command == "localize";
    const bool grid = options.command == "grid" || mapping;
    for (int i = next; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto value = [&]() {
            if (++i >= argc) throw std::runtime_error("Missing value for " + std::string(flag));
            return std::string(argv[i]);
        };
        const auto real = [&](bool allow_zero = false) {
            const auto text = value();
            std::size_t end;
            const double x = std::stod(text, &end);
            if (end != text.size() || !std::isfinite(x) || x < 0 || (!allow_zero && x == 0)) {
                throw std::runtime_error("Invalid number for " + std::string(flag));
            }
            return x;
        };
        const auto integer = [&](int minimum) {
            const auto text = value();
            std::size_t end;
            const auto x = std::stoll(text, &end);
            if (end != text.size() || x < minimum || x > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Invalid integer for " + std::string(flag));
            }
            return static_cast<int>(x);
        };
        if (flag == "--threads") options.threads = integer(1);
        else if (flag == "--limit") options.limit = integer(1);
        else if (flag == "--reference" && options.command == "stereo") options.reference = value();
        else if (flag == "--depth-stride" && options.command == "stereo") options.depth_stride = integer(1);
        else if (flag == "--features" && (mapping || localization)) options.tracking.features = integer(30);
        else if (flag == "--stride" && (mapping || localization)) options.stride = integer(1);
        else if (flag == "--offset" && (mapping || localization)) options.offset = integer(0);
        else if (flag == "--camera" && (mapping || localization)) options.calibration = value();
        else if (flag == "--loop" && mapping) {
            const auto mode = value();
            if (mode != "global" && mode != "off") throw std::runtime_error("Expected --loop off or global");
            options.graph.loop = mode == "global";
        }
        else if (flag == "--loop-min-s" && mapping) options.graph.min_time = real();
        else if (flag == "--loop-min-m" && mapping) options.graph.min_travel = real();
        else if (flag == "--keyframe-m" && mapping) options.tracking.keyframe_m = real();
        else if (flag == "--voxel-m" && mapping) options.voxel = real();
        else if (flag == "--grid-resolution" && grid) options.occupancy.resolution = real();
        else if (flag == "--grid-range" && grid) options.occupancy.range = real();
        else if (flag == "--obstacle-min" && grid) options.occupancy.min_height = real();
        else if (flag == "--camera-height" && grid) options.occupancy.camera_height = real();
        else if (flag == "--grid-example-s" && grid) options.occupancy.example_time = real(true);
        else if (flag == "--no-grid" && mapping) options.grid = false;
        else if (flag == "--trace" && mapping) options.trace = true;
        else if (flag == "--rgb-only" && localization) options.rgb_only = true;
        else if (flag == "--candidates" && localization) options.candidates = integer(1);
        else throw std::runtime_error("Unknown option " + std::string(flag));
    }
    if (options.occupancy.min_height >= options.occupancy.max_height) {
        throw std::runtime_error("--obstacle-min must be below 2.2 m");
    }
    if (!options.grid && options.occupancy.example_time) throw std::runtime_error("Grid example needs grid export");
    return options;
}

std::vector<Frame> select_frames(const Options& options, bool require_depth) {
    const auto loaded = load_frames(options.dataset, require_depth);
    std::vector<Frame> result;
    for (std::size_t i = options.offset; i < loaded.size(); i += options.stride) {
        result.push_back(loaded[i]);
        if (options.limit > 0 && static_cast<int>(result.size()) == options.limit) break;
    }
    if (result.empty()) throw std::runtime_error("Frame selection is empty");
    return result;
}

std::ofstream output_file(const fs::path& path, const char* first_line = "") {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open " + path.string());
    out << first_line;
    return out;
}

constexpr const char* tum_header = "# timestamp tx ty tz qx qy qz qw\n";

void run_map(const Options& options) {
    const auto begin = std::chrono::steady_clock::now();
    const Camera camera = load_camera(options.calibration.empty() ? options.dataset / "camera.json" : options.calibration);
    const auto frames = select_frames(options, true);
    fs::create_directories(options.output);
    std::ofstream matches, trace;
    if (options.trace) {
        matches = output_file(options.output / "matches.csv");
        trace = output_file(options.output / "tracking.csv");
    }
    auto result = track(frames,camera,options.tracking,options.trace ? &matches : nullptr,
                        options.trace ? &trace : nullptr);
    if (options.trace) {
        matches.close();
        trace.close();
        if (!matches || !trace) throw std::runtime_error("Could not write tracking trace");
    }
    optimize_graph(result,options.graph,options.threads);
    int tracked = 0, loops = 0;
    auto raw = output_file(options.output / "odometry-raw.txt",tum_header);
    auto corrected = output_file(options.output / "odometry.txt",tum_header);
    for (const auto& row : result.trajectory) {
        if (!row.raw) continue;
        ++tracked;
        write_pose(raw,row.frame.stamp,*row.raw);
        write_pose(corrected,row.frame.stamp,*row.corrected);
    }
    if (!raw || !corrected) throw std::runtime_error("Could not write trajectory");
    auto constraints = output_file(options.output / "loop-closures.json","[");
    for (const auto& edge : result.edges) {
        if (!edge.inliers) continue;
        if (loops++) constraints << ',';
        constraints << std::fixed << std::setprecision(6)
            << "\n  {\"reference_timestamp_s\": " << result.map.keys[edge.reference].frame.stamp
            << ", \"query_timestamp_s\": " << result.map.keys[edge.query].frame.stamp
            << ", \"inliers\": " << edge.inliers
            << ", \"verified_translation_m\": " << edge.relative.translation().norm()
            << ", \"raw_translation_residual_m\": " << edge.raw_error
            << ", \"optimized_translation_residual_m\": " << edge.corrected_error << "}";
    }
    constraints << "\n]\n";
    if (!constraints) throw std::runtime_error("Could not write loop constraints");
    save_feature_map(result.map,options.output / "feature_map.yml.gz");
    export_geometry(result.map,options.output,options.grid ? &options.occupancy : nullptr, options.voxel);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    auto metrics = output_file(options.output / "metrics.json");
    metrics << "{\n  \"frames\": " << frames.size() << ",\n  \"tracked\": " << tracked
            << ",\n  \"keyframes\": " << result.map.keys.size() << ",\n  \"edges\": " << result.edges.size()
            << ",\n  \"loop_edges\": " << loops << ",\n  \"flow_recoveries\": " << result.optical_flow
            << ",\n  \"frontend_mean_ms\": " << result.front_ms << ",\n  \"total_s\": " << elapsed
            << ",\n  \"opencv\": \"" << CV_VERSION << "\"\n}\n";
    if (!metrics) throw std::runtime_error("Could not write mapping metrics");
    std::cout << "Tracked " << tracked << '/' << frames.size() << ", "
              << result.map.keys.size() << " keyframes, " << loops << " loop edges\n";
}

void run_grid(const Options& options) {
    auto map = open_feature_map(options.saved_map);
    const auto frames = load_frames(options.dataset,true);
    for (auto& key : map.keys) {
        const double time = key.frame.stamp;
        const auto frame = std::lower_bound(frames.begin(),frames.end(),time-1e-6,
            [](const Frame& entry, double value) { return entry.stamp < value; });
        if (frame == frames.end() || std::abs(frame->stamp-time) > 1e-6) {
            throw std::runtime_error("Original depth frame missing for keyframe " + std::to_string(time));
        }
        key.frame = *frame;
    }
    fs::create_directories(options.output);
    export_geometry(map,options.output,&options.occupancy,std::nullopt);
}

void run_localization(const Options& options) {
    const auto map = open_feature_map(options.saved_map);
    const auto calib = options.calibration.empty() ? options.dataset / "camera.json" : options.calibration;
    const Camera camera = fs::exists(calib) || !options.calibration.empty() ? load_camera(calib) : map.camera;
    const auto frames = select_frames(options,false);
    const Tracker tracker(camera,options.tracking.features);
    const Retrieval retrieval(map);
    std::vector<int> candidates(map.keys.size());
    std::iota(candidates.begin(),candidates.end(),0);
    fs::create_directories(options.output);
    auto poses = output_file(options.output / "localization.txt",tum_header);
    auto csv = output_file(options.output / "queries.csv",
                           "timestamp_s,localized,reference_timestamp_s,inliers,reprojection_px,latency_ms\n");
    std::vector<double> latencies;
    std::size_t localized = 0;
    for (const auto& frame : frames) {
        const auto image = read_color(frame,camera,true);
        const auto depth = options.rgb_only ? cv::Mat() : read_depth(frame,camera);
        const auto begin = std::chrono::steady_clock::now();
        const auto observed = tracker.extract(image,depth);
        const auto order = retrieval.rank(orb_signature(observed.descriptors),candidates,options.candidates);
        int best_key = -1;
        std::optional<Match> best;
        double best_score = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            const int i = order[k];
            auto match = tracker.estimate(map.keys[i].landmarks,observed,{22,0.30,0.015});
            if (match) {
                const double score = match->inliers / (1 + match->median_error);
                if (score > best_score) {
                    best = std::move(match);
                    best_key = i;
                    best_score = score;
                }
            }
            if (best) {
                const bool strong = best->inliers >= 90 && best->ratio >= 0.60 && best->median_error <= 1.4;
                const bool sufficient = best->inliers >= 34 && best->ratio >= 0.42 && best->median_error <= 1.9;
                if (strong || (k+1 >= 6 && sufficient)) break;
            }
        }
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        latencies.push_back(ms);
        csv << std::fixed << std::setprecision(6) << frame.stamp << ',' << (best ? "true" : "false") << ',';
        if (best) {
            ++localized;
            const auto& key = map.keys[best_key];
            write_pose(poses,frame.stamp,key.pose * best->ref_from_query);
            csv << key.frame.stamp << ',' << best->inliers << ',' << best->median_error;
        } else {
            csv << ",,";
        }
        csv << ',' << ms << '\n';
    }
    if (!poses || !csv) throw std::runtime_error("Could not write independent queries");
    auto metrics = output_file(options.output / "metrics.json");
    metrics << "{\n  \"frames\": " << frames.size() << ",\n  \"localized\": " << localized
            << ",\n  \"median_ms\": " << median(latencies)
            << ",\n  \"rgb_only\": " << (options.rgb_only ? "true" : "false") << "\n}\n";
    if (!metrics) throw std::runtime_error("Could not write query metrics");
    std::cout << "Localized " << localized << '/' << frames.size() << " independent queries\n";
}

}  // namespace
}  // namespace vslam

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << vslam::usage;
        return 0;
    }
    try {
        const auto options = vslam::parse(argc,argv);
        cv::setNumThreads(options.threads);
        cv::setRNGSeed(17);
        if (options.command == "stereo") {
            vslam::prepare_stereo(options.dataset,options.output,options.limit,options.reference,options.depth_stride);
        }
        else if (options.command == "map") vslam::run_map(options);
        else if (options.command == "grid") vslam::run_grid(options);
        else vslam::run_localization(options);
    } catch (const std::exception& error) {
        std::cerr << "visual_slam: " << error.what() << '\n';
        return 1;
    }
}
