"""Run Nav2 and live LiDAR mapping with optional robot and docking bringup."""
from datetime import datetime
from pathlib import Path
import math
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)
    share = Path(get_package_share_directory('motor_driver'))
    # Each run starts with an empty map and retains its database for analysis.
    database_dir = Path.home() / '.ros' / 'live_navigation'
    database_dir.mkdir(parents=True, exist_ok=True)
    database = database_dir / f'{datetime.now():%Y%m%d_%H%M%S_%f}.db'
    config = str(share / 'config/nav2.yaml')
    height, yaw = float(value('lidar_height')), float(value('lidar_yaw'))
    if not math.isfinite(height) or height <= 0 or not math.isfinite(yaw):
        raise ValueError('lidar_height must be positive and lidar_yaw finite')
    actions = []
    if value('start_robot') == 'true':
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch/robot_startup.launch.py')),
            launch_arguments={'enable_docking': value('enable_docking')}.items()))
    if value('publish_lidar_tf') == 'true':
        actions.append(Node(package='tf2_ros', executable='static_transform_publisher',
                            name='lidar_mount_tf', arguments=[
                                '--x', '0', '--y', '0', '--z', str(height),
                                '--roll', '0', '--pitch', '0', '--yaw', str(yaw),
                                '--frame-id', 'base_link', '--child-frame-id', value('lidar_frame')]))
    core = {'Reg/Strategy': '1', 'Reg/Force3DoF': 'true',
            'Icp/PointToPlane': 'true', 'Icp/VoxelSize': '.10', 'Icp/Iterations': '10',
            'Icp/MaxCorrespondenceDistance': '1', 'Icp/RangeMin': '.5',
            'Icp/RangeMax': '12', 'Icp/CorrespondenceRatio': '.1',
            'Icp/MaxTranslation': '.5', 'OdomF2M/ScanMaxSize': '15000',
            'OdomF2M/ScanSubtractRadius': '.10', 'Odom/ResetCountdown': '0'}
    params = {k: ParameterValue(v, value_type=str) for k, v in core.items()}
    params.update(frame_id='base_link', odom_frame_id='odom', publish_tf=True,
                  wait_for_transform=.3, qos=2, expected_update_rate=12.,
                  publish_null_when_lost=False)
    actions.extend([
        Node(package='rtabmap_odom', executable='icp_odometry', name='icp_odometry',
             output='screen', parameters=[params],
             # ICP selects whichever input arrives first. Reserve /scan for the Nav2 obstacle layers.
             remappings=[('scan_cloud', value('lidar_topic')),
                         ('scan', '~/unused_scan'), ('odom', '/odom')]),
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
             name='scan_converter', output='screen', parameters=[config],
             remappings=[('cloud_in', value('lidar_topic')), ('scan', '/scan')]),
        Node(package='rtabmap_slam', executable='rtabmap', name='live_slam',
             output='screen',
             parameters=[str(share / 'config/live_slam.yaml'),
                         {'database_path': str(database)}],
             remappings=[('scan_cloud', value('lidar_topic')), ('odom', '/odom'),
                         ('map', '/map')]),
    ])
    # Use just the servers needed here, independent of distro bringup additions.
    servers = [('nav2_planner', 'planner_server'), ('nav2_controller', 'controller_server'),
               ('nav2_smoother', 'smoother_server'), ('nav2_behaviors', 'behavior_server'),
               ('nav2_bt_navigator', 'bt_navigator'), ('nav2_waypoint_follower', 'waypoint_follower'),
               ('nav2_velocity_smoother', 'velocity_smoother')]
    drive_enabled = value('drive_enabled') == 'true'
    output = '/navigation/cmd_vel' if drive_enabled else '/navigation/cmd_vel_preview'
    actions.append(Node(package='motor_driver', executable='waypoint_return',
                        name='waypoint_return', output='screen',
                        parameters=[{'drive_enabled': drive_enabled}]))
    raw_velocity = '/navigation/cmd_vel_raw'
    velocity_remaps = {
        'controller_server': [('cmd_vel', raw_velocity)],
        'behavior_server': [('cmd_vel', raw_velocity)],
        'velocity_smoother': [('cmd_vel', raw_velocity), ('cmd_vel_smoothed', output)],
    }
    for package, executable in servers:
        parameters = [config]
        if executable == 'bt_navigator':
            parameters.append({'default_nav_to_pose_bt_xml': str(
                Path(get_package_share_directory('motor_driver')) / 'config/outbound_waypoint.xml')})
        actions.append(Node(package=package, executable=executable, name=executable,
                            output='screen', parameters=parameters,
                            remappings=velocity_remaps.get(executable, [])))
    actions.append(Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                        name='lifecycle_manager_navigation', output='screen',
                        parameters=[{'autostart': True, 'use_sim_time': False,
                                     'node_names': [name for _, name in servers]}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('start_robot', default_value='false', choices=['true', 'false'],
                              description='Start robot hardware and camera locally. Leave off with separate robot bringup.'),
        DeclareLaunchArgument('enable_docking', default_value='true', choices=['true', 'false'],
                              description='Enable perception and auto-docking when starting robot hardware here.'),
        DeclareLaunchArgument('drive_enabled', default_value='false', choices=['true', 'false'],
                              description='Forward Nav2 output to the router; GUI Nav2 mode also required.'),
        DeclareLaunchArgument('lidar_topic', default_value='/velodyne_points'),
        DeclareLaunchArgument('lidar_frame', default_value='velodyne'),
        DeclareLaunchArgument('lidar_height', default_value='.95'),
        DeclareLaunchArgument('lidar_yaw', default_value=str(math.pi)),
        DeclareLaunchArgument('publish_lidar_tf', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=launch_setup),
    ])
