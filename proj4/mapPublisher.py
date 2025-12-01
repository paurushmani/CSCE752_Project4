#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, MapMetaData
from std_msgs.msg import Header
import yaml
import textwrap
import os


class MapPublisher(Node):
    def __init__(self):
        super().__init__('map_publisher')
        self.declare_parameter('world_file', 'cave.world')
        self.declare_parameter('frame_id', 'world')
        self.declare_parameter('publish_period', 5.0)

        world_file = self.get_parameter('world_file').get_parameter_value().string_value
        self.frame_id = self.get_parameter('frame_id').get_parameter_value().string_value
        self.period = self.get_parameter('publish_period').get_parameter_value().double_value

        if not os.path.isabs(world_file):
            # relative path: assume current working dir or package root
            world_file = os.path.join(os.getcwd(), world_file)

        if not os.path.exists(world_file):
            self.get_logger().error(f"World file not found: {world_file}")
            raise FileNotFoundError(world_file)

        with open(world_file, 'r') as f:
            parsed = yaml.safe_load(f)

        if 'resolution' not in parsed or 'map' not in parsed:
            self.get_logger().error('World file missing resolution or map')
            raise RuntimeError('Invalid world file')

        resolution = float(parsed['resolution'])
        raw_map = parsed['map']

        # parse rows: remove blank lines and trailing spaces
        rows = [line for line in textwrap.dedent(raw_map).splitlines() if line.strip() != '']
        rows = [r.rstrip('\n') for r in rows]
        # The file lists rows from top to bottom; OccupancyGrid expects row-major starting from bottom row,
        # so flip the rows.
        rows_flip = list(reversed(rows))
        height = len(rows_flip)
        width = max(len(r) for r in rows_flip) if height > 0 else 0

        data = []
        for r in rows_flip:
            row = r.ljust(width)  # pad short lines with spaces
            for ch in row:
                if ch == '#':
                    data.append(100)  # occupied/dark
                elif ch == '.':
                    data.append(0)    # free/light
                else:
                    data.append(-1)   # unknown

        self.grid = OccupancyGrid()
        self.grid.header = Header()
        self.grid.header.frame_id = self.frame_id
        self.grid.info = MapMetaData()
        self.grid.info.resolution = resolution
        self.grid.info.width = width
        self.grid.info.height = height
        # origin bottom-left per spec
        self.grid.info.origin.position.x = 0.0
        self.grid.info.origin.position.y = 0.0
        self.grid.info.origin.position.z = 0.0
        self.grid.info.origin.orientation.w = 1.0
        self.grid.data = data

        self.pub = self.create_publisher(OccupancyGrid, '/floor', 1)
        self.logger = self.get_logger()
        self.logger.info(f"Loaded world '{world_file}' resolution={resolution} width={width} height={height}")
        self.timer = self.create_timer(self.period, self.timer_cb)

    def timer_cb(self):
        now = self.get_clock().now().to_msg()
        self.grid.header.stamp = now
        self.pub.publish(self.grid)
        self.get_logger().debug("Published OccupancyGrid")


def main(args=None):
    rclpy.init(args=args)
    node = MapPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
