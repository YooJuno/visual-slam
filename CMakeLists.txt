cmake_minimum_required(VERSION 3.20)
project(visual_slam LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgcodecs imgproc features2d calib3d video)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(glog CONFIG QUIET)
find_package(Ceres 2.1 REQUIRED)

add_executable(visual_slam
    cpp/src/main.cpp
    cpp/src/dataset.cpp
    cpp/src/tracking.cpp
    cpp/src/graph.cpp
    cpp/src/grid.cpp
)
target_compile_features(visual_slam PRIVATE cxx_std_17)
target_include_directories(visual_slam PRIVATE cpp/include)
target_link_libraries(visual_slam PRIVATE Eigen3::Eigen Ceres::ceres ${OpenCV_LIBS})
if(MSVC)
    target_compile_options(visual_slam PRIVATE /W4)
else()
    target_compile_options(visual_slam PRIVATE -Wall -Wextra -Wpedantic)
endif()
