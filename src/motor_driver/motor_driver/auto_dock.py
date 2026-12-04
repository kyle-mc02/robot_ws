#!/usr/bin/env python3
"""Approach the perceived lid, then execute an odometry-measured return."""
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


DOCK_FORWARD_SPEED = 0.12
DOCK_REVERSE_SPEED = -0.13
DOCK_TURN_SPEED = 0.44


class AutoDock(Node):
    def __init__(self):
        super().__init__('auto_dock')
        self.declare_parameter('front_offset', 0.26)
        self.declare_parameter('stop_clearance', 0.20)
        self.stop_clearance = self.get_parameter('stop_clearance').value
        self.front_offset = self.get_parameter('front_offset').value
        self.cmd_pub = self.create_publisher(Twist, '/docking/cmd_vel', 10)
        self.mission_pub = self.create_publisher(String, '/mission_control', 10)
        self.create_subscription(String, '/mission_control', self.control_callback, 10)
        self.create_subscription(PoseStamped, '/perception/dock_face', self.target_callback,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom_callback, qos_profile_sensor_data)
        self.target = None
        self.odom = None
        self.target_time = self.odom_time = float('-inf')
        self.phase = 'idle'
        self.create_timer(0.05, self.tick)

    def control_callback(self, msg):
        if msg.data == 'DOCK':
            self.target = None
            self.enter('approach')
        elif msg.data in ('ESTOP', 'MANUAL', 'NAV2'):
            self.phase = 'idle'
            self.cmd_pub.publish(Twist())

    def target_callback(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        nx = 2 * (q.x * q.z + q.w * q.y)
        ny = 2 * (q.y * q.z - q.w * q.x)
        if msg.header.frame_id != 'base_link' or not all(
            math.isfinite(value) for value in (p.x, p.y, nx, ny)
        ) or abs(nx) < 0.5:
            return
        # Intersect the observed face plane with the robot centerline at face height.
        clearance = p.x + ny * p.y / nx - self.front_offset
        self.target = (clearance, p.y)
        self.target_time = time.monotonic()

    def odom_callback(self, msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'base_link':
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        if all(math.isfinite(value) for value in (p.x, p.y, yaw)):
            self.odom = (p.x, p.y, yaw)
            self.odom_time = time.monotonic()

    def enter(self, phase):
        self.phase = phase
        self.phase_time = time.monotonic()
        self.origin = self.odom
        self.cmd_pub.publish(Twist())

    def finish(self, reason):
        self.get_logger().info(reason)
        self.enter('idle')
        self.mission_pub.publish(String(data='ESTOP'))

    def tick(self):
        if self.phase == 'idle':
            return

        now = time.monotonic()
        command = Twist()
        if now - self.phase_time > 45.0:
            self.finish(f'Docking timed out during {self.phase}')
            return
        if now - max(self.odom_time, self.phase_time) >= 1.25:
            self.finish(f'Docking stopped: odometry lost during {self.phase}')
            return
        if now - self.odom_time >= 0.75:
            self.cmd_pub.publish(command)
            return
        if self.phase == 'approach':
            if now - max(self.target_time, self.phase_time) >= 1.25:
                self.finish('Docking stopped: no fresh striped-face depth')
                return
            if self.target and now - self.target_time < 0.5:
                clearance, y = self.target
                if clearance <= self.stop_clearance:
                    if abs(y) <= 0.05:
                        self.enter('pause')
                    else:
                        self.finish('Docking stopped: lid too close to align')
                    return
                if abs(y) > 0.05:
                    command.angular.z = math.copysign(DOCK_TURN_SPEED, y)
                else:
                    command.linear.x = DOCK_FORWARD_SPEED
        elif self.phase == 'pause':
            if now - self.phase_time >= 0.5:
                self.enter('reverse')
                return
        else:
            x, y, yaw = self.odom
            start_x, start_y, start_yaw = self.origin
            travel = (x - start_x) * math.cos(start_yaw) + (y - start_y) * math.sin(start_yaw)
            if self.phase == 'reverse':
                if travel <= -1.0:
                    self.enter('turn')
                    return
                command.linear.x = DOCK_REVERSE_SPEED
            elif self.phase == 'turn':
                delta = yaw - start_yaw
                angle = math.atan2(math.sin(delta), math.cos(delta))
                if abs(angle) >= math.pi - math.radians(3):
                    self.enter('forward')
                    return
                command.angular.z = DOCK_TURN_SPEED
            else:
                if travel >= 1.0:
                    self.finish('Docking return complete')
                    return
                command.linear.x = DOCK_FORWARD_SPEED
        self.cmd_pub.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = AutoDock()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
