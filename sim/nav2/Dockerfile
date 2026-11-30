FROM ros:jazzy-ros-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3-numpy python3-yaml ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    && rm -rf /var/lib/apt/lists/*
