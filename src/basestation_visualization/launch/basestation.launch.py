from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    camera_off = ParameterValue(LaunchConfiguration('camera_off'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('camera_off', default_value='false',
                              choices=['true', 'false']),
        # 1. Hardware Joystick Driver
        Node(
            package='joy',
            executable='joy_node',
            name='joy_node',
            parameters=[{
                'deadzone': 0.05,
                'autorepeat_rate': 20.0,
            }],
            output='screen'
        ),

        # 2. Basestation PyQt5 Visualizer
        Node(
            package='basestation_visualization',
            executable='gui_node',
            name='gui_node',
            parameters=[{'camera_off': camera_off}],
            output='screen'
        )
    ])
