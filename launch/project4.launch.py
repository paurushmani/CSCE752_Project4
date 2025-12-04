#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os

def generate_launch_description():
    # Adjust default world file path if desired
    #default_world = os.path.join(os.getcwd(), 'cave.world')
    
    # Declare a launch argument called world_file
    world_file_arg = DeclareLaunchArgument(
        'world_file',
        default_value='cave.world',
        description='World file to load'
    )

    # Use LaunchConfiguration to read the value at runtime
    world_file = LaunchConfiguration('world_file')

    map_node = Node(
        package='proj4',
        executable='map_publisher',
        name='map_publisher',
        parameters=[{
            'world_file': world_file,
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
            'N_particles': 10000,
            'topic_cmd_vel': '/cmd_vel',
            'topic_color': '/floor_sensor',
            'topic_compass': '/compass',
            'publish_period': 2.0,
            'map_frame': 'world'
        }],
        output='screen'
    )

    return LaunchDescription([
        world_file_arg,
        map_node,
        localizer_node
    ])
