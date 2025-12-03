#!/usr/bin/env python3
"""
Cleaned localization_node.py
Particle filter-based global localization for Project 4.

Subscribes:

* cmd_vel (geometry_msgs/Twist)    -> motion updates (topic name is a parameter)
* compass (example_interfaces/Float32) -> heading observation (topic name param)
* floor_sensor (example_interfaces/UInt8) -> brightness / color reading (topic name param)
* /floor (nav_msgs/OccupancyGrid) -> map

Publishes:

* /estimated_pose (geometry_msgs/Pose2D) every publish_period (param)
* /particles (visualization_msgs/MarkerArray) frequently for RViz

Parameters (with defaults):

* N_particles: 1000
* topic_cmd_vel: /cmd_vel
* topic_color: /floor_sensor
* topic_compass: /compass
* publish_period: 2.0
* map_frame: world
* sensor_sigma: 30.0     (std dev for floor sensor likelihood)
* lin_noise_scale: 0.02  (linear noise scale)
* ang_noise_scale: 0.02  (angular noise scale)
* min_lin_noise: 0.01
* min_ang_noise: 0.005
  """

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose2D
from example_interfaces.msg import Float32, UInt8
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from geometry_msgs.msg import PoseStamped
import numpy as np
import math
import random
import typing

# -------------------- helpers --------------------
"""Wrap angle to [-pi, pi)."""
def angle_wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    s = np.sum(weights * np.sin(angles))
    c = np.sum(weights * np.cos(angles))
    return math.atan2(s, c)

# -------------------- Node --------------------

class ParticleFilterNode(Node):
    def __init__(self):
        super().__init__('localization_node')
        # parameters
        self.declare_parameter('N_particles', 1000)
        self.declare_parameter('topic_cmd_vel', '/cmd_vel')
        self.declare_parameter('topic_color', '/floor_sensor')
        self.declare_parameter('topic_compass', '/compass')
        self.declare_parameter('publish_period', 2.0)
        self.declare_parameter('map_frame', 'world')
        self.declare_parameter('sensor_sigma', 30.0)
        self.declare_parameter('lin_noise_scale', 0.02)
        self.declare_parameter('ang_noise_scale', 0.02)
        self.declare_parameter('min_lin_noise', 0.01)
        self.declare_parameter('min_ang_noise', 0.005)
        self.declare_parameter('neff_ratio', 0.5)  # resample threshold fraction of N
        self.declare_parameter('compass_sigma', 0.2)

        # load params
        self.N = int(self.get_parameter('N_particles').value)
        self.topic_cmd_vel = self.get_parameter('topic_cmd_vel').value
        self.topic_color = self.get_parameter('topic_color').value
        self.topic_compass = self.get_parameter('topic_compass').value
        self.publish_period = float(self.get_parameter('publish_period').value)
        self.map_frame = self.get_parameter('map_frame').value

        self.sensor_sigma = float(self.get_parameter('sensor_sigma').value)
        self.lin_noise_scale = float(self.get_parameter('lin_noise_scale').value)
        self.ang_noise_scale = float(self.get_parameter('ang_noise_scale').value)
        self.min_lin_noise = float(self.get_parameter('min_lin_noise').value)
        self.min_ang_noise = float(self.get_parameter('min_ang_noise').value)
        self.neff_threshold = float(self.get_parameter('neff_ratio').value) * self.N
        self.compass_sigma = float(self.get_parameter('compass_sigma').value)

        # internal state
        self.particles: typing.Optional[np.ndarray] = None   # shape (N,3) columns: x,y,theta
        self.weights: typing.Optional[np.ndarray] = None     # shape (N,)
        self.map_msg: typing.Optional[OccupancyGrid] = None
        self.map_resolution = None
        self.map_width = None
        self.map_height = None
        self.map_data = None  # 2D numpy array (height x width) of occupancy values
        self.last_time = None
        self.last_compass = None

        # publishers / subscribers
        self.pose_pub = self.create_publisher(Pose2D, '/estimated_pose', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/particles', 1)
        # visualize the estimated pose in rviz2
        self.pose_stamped_pub = self.create_publisher(PoseStamped, '/estimated_pose_stamped', 10)

        # subscribe using parameterized topic names
        self.create_subscription(Twist, self.topic_cmd_vel, self.cmd_vel_cb, 10)
        self.create_subscription(UInt8, self.topic_color, self.color_cb, 10)
        self.create_subscription(Float32, self.topic_compass, self.compass_cb, 10)
        self.map_sub = self.create_subscription(OccupancyGrid, '/floor', self.map_cb, 1)

        # timers
        self.create_timer(self.publish_period, self.publish_pose_timer)
        self.create_timer(0.5, self.publish_particles_timer)

        self.get_logger().info(f"Particle filter started: N={self.N}, cmd_vel={self.topic_cmd_vel}, "
                            f"color={self.topic_color}, compass={self.topic_compass}")

    # -------------------- map --------------------
    def map_cb(self, msg: OccupancyGrid):
        """Receive occupancy grid and initialize particles (if not already)."""
        self.map_msg = msg
        self.map_resolution = msg.info.resolution
        self.map_width = int(msg.info.width)
        self.map_height = int(msg.info.height)
        # reshape map data into (height, width); incoming data is row-major starting at bottom row
        data = np.array(msg.data, dtype=np.int16)
        try:
            self.map_data = data.reshape((self.map_height, self.map_width))
        except Exception:
            # fallback safe reshape
            self.map_data = np.reshape(data, (self.map_height, self.map_width))
        if self.particles is None:
            self.initialize_particles_uniform()

    def initialize_particles_uniform(self):
        """Initialize particles uniformly over free-ish cells (anything not explicitly occupied=100)."""
        if self.map_data is None:
            self.get_logger().warning("initialize_particles_uniform called without map")
            return
        free_mask = (self.map_data != 100)
        ys, xs = np.where(free_mask)
        if len(xs) == 0:
            # fallback to whole grid
            xs_grid, ys_grid = np.meshgrid(np.arange(self.map_width), np.arange(self.map_height))
            xs = xs_grid.flatten()
            ys = ys_grid.flatten()
        # sample tiles with replacement
        idx = np.random.randint(0, len(xs), size=self.N)
        tile_x = xs[idx]
        tile_y = ys[idx]
        # jitter inside cell
        xs_world = (tile_x + np.random.rand(self.N)) * self.map_resolution
        ys_world = (tile_y + np.random.rand(self.N)) * self.map_resolution
        thetas = np.random.uniform(-np.pi, np.pi, size=self.N)
        self.particles = np.vstack([xs_world, ys_world, thetas]).T
        self.weights = np.ones(self.N) / self.N
        self.get_logger().info("Particles initialized uniformly over map.")

    # -------------------- motion --------------------
    def cmd_vel_cb(self, msg: Twist):
        """Motion update on incoming Twist messages. Integrate using ros time delta."""
        now = self.get_clock().now()
        if self.last_time is None:
            self.last_time = now
            return
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now
        if dt <= 0.0 or self.particles is None:
            return

        v = float(msg.linear.x)
        w = float(msg.angular.z)

        # compute noise stds
        lin_std = max(self.min_lin_noise, self.lin_noise_scale * abs(v) * dt)
        ang_std = max(self.min_ang_noise, self.ang_noise_scale * abs(w) * dt)

        # deterministic motion
        dx = v * dt * np.cos(self.particles[:, 2])
        dy = v * dt * np.sin(self.particles[:, 2])
        dtheta = w * dt

        # apply motion + noise
        self.particles[:, 0] += dx + np.random.normal(0.0, lin_std, size=self.N)
        self.particles[:, 1] += dy + np.random.normal(0.0, lin_std, size=self.N)
        self.particles[:, 2] = angle_wrap(self.particles[:, 2] + dtheta + np.random.normal(0.0, ang_std, size=self.N))

        # clamp to map bounds if map exists
        if self.map_data is not None:
            max_x = self.map_width * self.map_resolution
            max_y = self.map_height * self.map_resolution
            self.particles[:, 0] = np.clip(self.particles[:, 0], 0.0, max_x - 1e-6)
            self.particles[:, 1] = np.clip(self.particles[:, 1], 0.0, max_y - 1e-6)

    # -------------------- compass --------------------
    def comb_weight_from_compass(self, heading: float) -> None:
        """Multiply particle weights by compass likelihood (Gaussian)."""
        if self.particles is None or self.weights is None:
            return
        dtheta = angle_wrap(self.particles[:, 2] - heading)
        probs = np.exp(-0.5 * (dtheta ** 2) / (self.compass_sigma ** 2))
        self.weights *= probs
        self._normalize_or_reset_weights()

    def compass_cb(self, msg: Float32):
        """Compass callback: store last compass and use to weight headings."""
        heading = float(msg.data)
        heading = angle_wrap(heading)
        self.last_compass = heading
        # Use compass to weight particles (optional override)
        self.comb_weight_from_compass(heading)
        # also (optionally) set particle headings to compass to enforce tight heading:
        # uncomment the next two lines to directly overwrite headings (very strong assumption)
        # if self.particles is not None:
        #     self.particles[:,2] = heading

    # -------------------- color / floor sensor --------------------
    def color_cb(self, msg: UInt8):
        """Floor sensor callback. msg.data is expected 0..255 (UInt8)."""
        if self.particles is None or self.map_data is None or self.weights is None:
            return
        reading = float(msg.data)
        # Precompute expected brightness for map cells: pick heuristic values
        # Map occupancy values: 100 -> dark (#), 0 -> light (.) , -1 unknown
        # Choose expected brightness: dark ~ 30, light ~ 225
        expected_dark = 30.0
        expected_light = 225.0
        sigma = self.sensor_sigma

        # particle tile indices
        ix = np.floor(self.particles[:, 0] / self.map_resolution).astype(int)
        iy = np.floor(self.particles[:, 1] / self.map_resolution).astype(int)
        ix = np.clip(ix, 0, self.map_width - 1)
        iy = np.clip(iy, 0, self.map_height - 1)

        tile_vals = self.map_data[iy, ix]  # occupancy values
        # compute likelihood per particle
        # for unknown (-1) use medium likelihood
        probs = np.empty(self.N, dtype=float)
        # mask for dark cells
        mask_dark = (tile_vals == 100)
        mask_unknown = (tile_vals == -1)
        mask_light = ~(mask_dark | mask_unknown)

        # Gaussian likelihoods
        probs[mask_dark] = np.exp(-0.5 * ((reading - expected_dark) ** 2) / (sigma ** 2))
        probs[mask_light] = np.exp(-0.5 * ((reading - expected_light) ** 2) / (sigma ** 2))
        probs[mask_unknown] = 0.5  # arbitrary neutral likelihood

        # multiply weights and normalize
        self.weights *= probs
        self._normalize_or_reset_weights()

        # resample if needed
        neff = 1.0 / np.sum(np.square(self.weights))
        if neff < self.neff_threshold:
            self._resample()

    # -------------------- weights / resample helpers --------------------
    def _normalize_or_reset_weights(self):
        """Normalize weights vector; if degenerate, reset to uniform."""
        s = np.sum(self.weights)
        if s <= 0 or np.isnan(s):
            self.weights = np.ones(self.N) / self.N
        else:
            self.weights = self.weights / s

    def _systematic_resample_indices(self) -> np.ndarray:
        """Return resampled indices using systematic/low-variance resampling."""
        positions = (np.arange(self.N) + random.random()) / self.N
        cumulative = np.cumsum(self.weights)
        indexes = np.zeros(self.N, dtype=int)
        i, j = 0, 0
        while i < self.N:
            if positions[i] < cumulative[j]:
                indexes[i] = j
                i += 1
            else:
                j += 1
        return indexes

    def _resample(self):
        idx = self._systematic_resample_indices()
        self.particles = self.particles[idx, :].copy()
        # jitter slightly
        self.particles[:, 0:2] += np.random.normal(0.0, 0.01, size=(self.N, 2))
        self.particles[:, 2] = angle_wrap(self.particles[:, 2] + np.random.normal(0.0, 0.005, size=self.N))
        self.weights = np.ones(self.N) / self.N
        self.get_logger().debug("Resampled particles (systematic)")

    # -------------------- utilities --------------------
    def compute_best_estimate_pose(self) -> Pose2D:
        """Compute best estimate from weighted particles: weighted mean for x,y and circular mean for theta;
        prefer using last_compass for theta if available (compass is accurate)."""
        pose = Pose2D()
        if self.particles is None or self.weights is None:
            pose.x = 0.0; pose.y = 0.0; pose.theta = 0.0
            return pose
        # weighted mean x,y
        x = float(np.sum(self.particles[:, 0] * self.weights))
        y = float(np.sum(self.particles[:, 1] * self.weights))
        if self.last_compass is not None:
            theta = float(self.last_compass)
        else:
            theta = float(circular_mean(self.particles[:, 2], self.weights))
        pose.x = x
        pose.y = y
        pose.theta = angle_wrap(theta)
        return pose

    def publish_pose_timer(self):
        """Timer: compute and publish estimated_pose periodically."""
        pose = self.compute_best_estimate_pose()
        self.pose_pub.publish(pose)
        self.get_logger().debug(f"Published estimated_pose: x={pose.x:.2f} y={pose.y:.2f} th={pose.theta:.2f}")

        # Also publish estimated_pose_stamped for rviz2 visualization
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = pose.x
        ps.pose.position.y = pose.y
        ps.pose.position.z = 0.0

        qz = math.sin(pose.theta / 2.0)
        qw = math.cos(pose.theta / 2.0)
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw

        self.pose_stamped_pub.publish(ps)

    def publish_particles_timer(self):
        """Publish MarkerArray for RViz visualization."""
        if self.particles is None:
            return
        markers = MarkerArray()
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'particles'
        m.id = 0
        m.type = Marker.POINTS
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = 0.02
        m.scale.y = 0.02
        m.color.r = 1.0
        m.color.g = 1.0
        m.color.b = 1.0
        m.color.a = 0.5
        # add up to a limited number of points for performance
        limit = min(self.N, 2000)
        for i in range(limit):
            pt = Point()
            pt.x = float(self.particles[i, 0])
            pt.y = float(self.particles[i, 1])
            pt.z = 0.0
            m.points.append(pt)
        markers.markers.append(m)
        self.marker_pub.publish(markers)

# -------------------- main --------------------

def main(args=None):
    rclpy.init(args=args)
    node = ParticleFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
