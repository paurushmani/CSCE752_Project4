#!/usr/bin/env python3
from launch import LaunchDescription
from launch_ros.actions import Node
import os

def generate_launch_description():
    # Adjust default world file path if desired
    default_world = os.path.join(os.getcwd(), 'cave.world')

    map_node = Node(
        package='proj4',
        executable='map_publisher',
        name='map_publisher',
        parameters=[{
            'world_file': default_world,
            'frame_id': 'world',
            'publish_period': 5.0
        }],
        output='screen'
    )

    localizer_node = Node(
        package='proj4',
        executable='localization_node',
        name='localization_node',
        parameters=[{
            'N_particles': 1000,
            'topic_cmd_vel': '/cmd_vel',
            'topic_color': '/color_sensor',
            'topic_compass': '/compass',
            'publish_period': 2.0,
            'map_frame': 'world'
        }],
        output='screen'
    )

    return LaunchDescription([
        map_node,
        localizer_node
    ])
