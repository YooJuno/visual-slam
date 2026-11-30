"""Ray-cast a saved occupancy map and drive only from Nav2 velocity commands."""

import argparse
import json
from math import atan2, cos, hypot, radians, sin
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import ParticleCloud
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


class World:
    def __init__(self, yaml_path: Path):
        meta = yaml.safe_load(yaml_path.read_text())
        self.resolution = float(meta["resolution"])
        self.origin = np.asarray(meta["origin"][:2], dtype=float)
        if meta["origin"][2] != 0:
            raise ValueError("The demo expects an axis-aligned occupancy grid")
        with (yaml_path.parent / meta["image"]).open("rb") as stream:
            if stream.readline().strip() != b"P5":
                raise ValueError("Expected a binary PGM map")
            line = stream.readline()
            while line.lstrip().startswith(b"#"):
                line = stream.readline()
            width, height = map(int, line.split())
            if stream.readline().strip() != b"255":
                raise ValueError("Expected an 8-bit PGM map")
            raster = np.frombuffer(stream.read(), dtype=np.uint8).reshape(height, width)[::-1]
        self.free = raster == 254
        self.occupied = raster == 0
        self.angles = np.linspace(-np.pi, np.pi, 181)
        self.distances = np.arange(0.125, 25.0, 0.125)
        theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        self.footprint = np.r_[[[0, 0]], 0.29 * np.column_stack((np.cos(theta), np.sin(theta)))]
        self.rng = np.random.default_rng(42)

    def cells(self, points):
        indices = np.floor((points - self.origin) / self.resolution).astype(int)
        x, y = indices[..., 0], indices[..., 1]
        h, w = self.occupied.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return np.clip(x, 0, w - 1), np.clip(y, 0, h - 1), inside

    def clear(self, x, y):
        xs, ys, inside = self.cells(np.array([x, y]) + self.footprint)
        return bool(np.all(inside & self.free[ys, xs]))

    def scan(self, xy, yaw):
        angles = yaw + self.angles
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        points = xy + self.distances[None, :, None] * directions[:, None, :]
        x, y, inside = self.cells(points)
        hits = inside & self.occupied[y, x]
        has_range = hits.any(axis=1)
        ranges = np.full(len(angles), np.inf)
        found = self.distances[np.argmax(hits[has_range], axis=1)]
        ranges[has_range] = np.maximum(0.125, found + self.rng.normal(0, 0.045, len(found)))
        endpoints = xy + ranges[has_range, None] * directions[has_range]
        return ranges, endpoints


def quaternion(orientation, yaw):
    orientation.z, orientation.w = sin(yaw / 2), cos(yaw / 2)


def pose_values(message):
    q = message.orientation
    return [message.position.x, message.position.y, atan2(2 * (q.w * q.z + q.x * q.y),
                                                          1 - 2 * (q.y * q.y + q.z * q.z))]


def integrate(state, speed, turn, dt):
    heading = state[2] + turn * dt / 2
    return state + [speed * dt * cos(heading), speed * dt * sin(heading), turn * dt]


class Drive(Node):
    def __init__(self, world, start, goal):
        super().__init__("saved_map_simulator")
        self.world = world
        self.start = np.array(start, dtype=float)
        self.truth = self.start.copy()
        self.odom = np.zeros(3)
        self.goal = goal
        self.seed = self.start + [0.55, -0.30, radians(6)]
        if not (world.clear(*start[:2]) and world.clear(*goal[:2])):
            raise ValueError("Start and goal footprints must be entirely known free")
        now = monotonic()
        self.started = self.last_tick = now
        self.last_scan = self.last_seed = self.last_command = 0.0
        self.command = (0.0, 0.0)
        self.estimate = None
        self.estimates_received = 0
        self.particles = []
        self.particle_count = 0
        self.particle_updates = 0
        self.plan = []
        self.samples = []
        self.collisions = 0
        self.goal_sent_at = None
        self.navigator_active = False
        self.navigator_state_request = None
        self.last_state_poll = 0.0
        self.status = None
        self.finished = False
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        sensor_tf = TransformStamped()
        sensor_tf.header.stamp = self.get_clock().now().to_msg()
        sensor_tf.header.frame_id = "base_link"
        sensor_tf.child_frame_id = "laser"
        sensor_tf.transform.translation.z = 0.35
        sensor_tf.transform.rotation.w = 1.0
        self.static_tf.sendTransform(sensor_tf)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "scan", 10)
        self.seed_pub = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_command, 10)
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self.on_estimate, 10)
        self.create_subscription(ParticleCloud, "particle_cloud", self.on_particles, qos_profile_sensor_data)
        self.create_subscription(NavPath, "plan", self.on_plan, 10)
        self.navigator = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.navigator_state = self.create_client(GetState, "/bt_navigator/get_state")
        self.create_timer(1 / 30, self.tick)

    def on_command(self, message):
        self.command = (float(np.clip(message.linear.x, -1.25, 1.25)),
                        float(np.clip(message.angular.z, -1.4, 1.4)))
        self.last_command = monotonic()

    def on_estimate(self, message):
        self.estimate = pose_values(message.pose.pose)
        self.estimates_received += 1

    def on_particles(self, message):
        if message.header.frame_id != "map":
            return
        particles = message.particles
        self.particle_count = len(particles)
        self.particle_updates += 1
        selected = np.linspace(0, len(particles) - 1, min(len(particles), 120), dtype=int)
        self.particles = [[round(particles[i].pose.position.x, 4), round(particles[i].pose.position.y, 4)]
                          for i in selected]

    def on_plan(self, message):
        self.plan = [[p.pose.position.x, p.pose.position.y] for p in message.poses]

    def send_seed(self, stamp):
        message = PoseWithCovarianceStamped()
        message.header.stamp, message.header.frame_id = stamp, "map"
        message.pose.pose.position.x, message.pose.pose.position.y = self.seed[:2]
        quaternion(message.pose.pose.orientation, self.seed[2])
        for index, variance in ((0, 0.45 ** 2), (7, 0.45 ** 2), (35, radians(12) ** 2)):
            message.pose.covariance[index] = variance
        self.seed_pub.publish(message)

    def send_goal(self, stamp, elapsed):
        target = NavigateToPose.Goal()
        target.pose.header.stamp, target.pose.header.frame_id = stamp, "map"
        target.pose.pose.position.x, target.pose.pose.position.y = self.goal[:2]
        quaternion(target.pose.pose.orientation, self.goal[2])
        self.goal_sent_at = elapsed
        self.navigator.send_goal_async(target).add_done_callback(self.goal_accepted)

    def goal_accepted(self, future):
        handle = future.result()
        if handle.accepted:
            handle.get_result_async().add_done_callback(self.goal_finished)
        else:
            self.finished = True
            self.status = GoalStatus.STATUS_ABORTED

    def goal_finished(self, future):
        self.status = future.result().status
        self.finished = True

    def check_navigator(self, now):
        if self.navigator_state_request is not None:
            if self.navigator_state_request.done():
                state = self.navigator_state_request.result().current_state
                self.navigator_active = state.id == State.PRIMARY_STATE_ACTIVE
                self.navigator_state_request = None
        elif now - self.last_state_poll >= 0.5 and self.navigator_state.service_is_ready():
            self.navigator_state_request = self.navigator_state.call_async(GetState.Request())
            self.last_state_poll = now

    def publish_odometry(self, stamp, speed, turn):
        transform = TransformStamped()
        transform.header.stamp, transform.header.frame_id = stamp, "odom"
        transform.child_frame_id = "base_link"
        transform.transform.translation.x, transform.transform.translation.y = self.odom[:2]
        quaternion(transform.transform.rotation, self.odom[2])
        self.tf.sendTransform(transform)
        message = Odometry()
        message.header, message.child_frame_id = transform.header, transform.child_frame_id
        message.pose.pose.position.x, message.pose.pose.position.y = self.odom[:2]
        message.pose.pose.orientation = transform.transform.rotation
        message.twist.twist.linear.x, message.twist.twist.angular.z = speed, turn
        self.odom_pub.publish(message)

    def tick(self):
        now = monotonic()
        elapsed = now - self.started
        dt = min(0.12, now - self.last_tick)
        self.last_tick = now
        speed, turn = self.command if now - self.last_command < 0.40 else (0.0, 0.0)
        proposal = integrate(self.truth, speed, turn, dt)
        if not self.world.clear(*proposal[:2]):
            speed = 0.0
            self.collisions += 1
            proposal = integrate(self.truth, speed, turn, dt)
        self.truth = proposal
        wheel_speed, wheel_turn = 1.07 * speed, 1.025 * turn + 0.011 * speed
        self.odom = integrate(self.odom, wheel_speed, wheel_turn, dt)
        stamp = self.get_clock().now().to_msg()
        self.publish_odometry(stamp, wheel_speed, wheel_turn)
        if now - self.last_scan >= 0.09:
            self.last_scan = now
            self.publish_scan(stamp, elapsed, speed, turn)
        if self.estimate is None and now - self.last_seed > 1.5 and self.seed_pub.get_subscription_count():
            self.send_seed(stamp)
            self.last_seed = now
        if self.estimate is not None and self.goal_sent_at is None:
            self.check_navigator(now)
            if self.navigator_active and self.navigator.server_is_ready():
                self.send_goal(stamp, elapsed)

    def publish_scan(self, stamp, elapsed, speed, turn):
        ranges, hits = self.world.scan(self.truth[:2], self.truth[2])
        message = LaserScan()
        message.header.stamp, message.header.frame_id = stamp, "laser"
        message.angle_min, message.angle_max = self.world.angles[[0, -1]]
        message.angle_increment = self.world.angles[1] - self.world.angles[0]
        message.range_min, message.range_max = 0.12, 25.0
        message.scan_time = 0.10
        message.ranges = ranges.tolist()
        self.scan_pub.publish(message)
        x, y, yaw = self.odom
        c, s = cos(self.start[2]), sin(self.start[2])
        odom_in_map = [self.start[0] + c * x - s * y, self.start[1] + s * x + c * y,
                       self.start[2] + yaw]
        self.samples.append({"t": elapsed, "truth": self.truth.tolist(), "amcl": self.estimate,
                             "odom": odom_in_map, "cmd": [speed, turn], "plan": self.plan,
                             "amcl_update": self.estimates_received, "particles": self.particles,
                             "particle_count": self.particle_count,
                             "scan": hits[::2].round(3).tolist()})

    def save(self, output):
        final_error = hypot(self.truth[0] - self.goal[0], self.truth[1] - self.goal[1])
        reached = self.status == GoalStatus.STATUS_SUCCEEDED and not self.collisions
        moving = [row for row in self.samples if row["amcl"] is not None and
                  self.goal_sent_at is not None and row["t"] >= self.goal_sent_at]
        errors = {}
        for method in ("amcl", "odom"):
            if moving:
                difference = [np.asarray(row[method][:2]) - row["truth"][:2] for row in moving]
                errors[f"{method}_rmse_m"] = float(np.sqrt(np.mean(np.sum(np.square(difference), axis=1))))
        path = np.array([row["truth"][:2] for row in self.samples]).reshape(-1, 2)
        travel = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        elapsed = self.samples[-1]["t"] if self.samples else 0
        summary = {"reached_goal": reached, "nav2_action_status": self.status, "start": self.start.tolist(),
                   "initial_pose": self.seed.tolist(), "goal": self.goal, "final_pose": self.truth.tolist(),
                   "goal_error_m": final_error, "blocked_motion_attempts": self.collisions,
                   "elapsed_s": elapsed, "travel_m": travel,
                   "goal_sent_at_s": self.goal_sent_at, "amcl_pose_updates": self.estimates_received,
                   "particle_cloud_updates": self.particle_updates,
                   "sample_count": len(self.samples), **errors}
        output.mkdir(parents=True, exist_ok=True)
        (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output / "samples.json").write_text(json.dumps(self.samples, separators=(",", ":")) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return reached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, nargs=3, default=[101.25, 96.25, 27.0], metavar=("X", "Y", "DEG"))
    parser.add_argument("--goal", type=float, nargs=3, default=[105.25, 130.25, 128.0], metavar=("X", "Y", "DEG"))
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    for route_pose in (args.start, args.goal):
        route_pose[2] = radians(route_pose[2])
    rclpy.init()
    driver = Drive(World(args.map), args.start, args.goal)
    try:
        deadline = monotonic() + args.timeout
        while rclpy.ok() and not driver.finished and monotonic() < deadline:
            rclpy.spin_once(driver, timeout_sec=0.1)
        succeeded = driver.save(args.output)
    finally:
        driver.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
