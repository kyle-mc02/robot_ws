#!/usr/bin/env python3
"""Approach the perceived lid, then execute an odometry-measured return."""
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


DOCK_FORWARD_SPEED = 0.12
DOCK_REVERSE_SPEED = -0.13
DOCK_TURN_SPEED = 0.44
APPROACH_TURN_LIMIT = 0.22
ALIGN_ENTER = math.radians(8)
ALIGN_EXIT = math.radians(3)
MIN_ALIGN_CLEARANCE = 0.35


class AutoDock(Node):
    def __init__(self):
        super().__init__('auto_dock')
        self.declare_parameter('front_offset', 0.26)
        self.front_offset = self.get_parameter('front_offset').value
        self.cmd_pub = self.create_publisher(Twist, '/docking/cmd_vel', 10)
        self.mission_pub = self.create_publisher(String, '/mission_control', 10)
        self.create_subscription(String, '/mission_control', self.control_callback, 10)
        self.create_subscription(PointStamped, '/perception/point_base', self.target_callback,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(PointStamped, '/perception/dock_depth', self.depth_callback,
                                 qos_profile_sensor_data)
        self.depth = None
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
        x, y = msg.point.x, msg.point.y
        if msg.header.frame_id == 'base_link' and math.isfinite(x) and math.isfinite(y):
            self.target = (x, y)
            self.target_time = time.monotonic()

    def depth_callback(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if msg.header.frame_id == 'base_link' and 0.0 <= age < 0.35 and math.isfinite(msg.point.x):
            self.depth = (msg.point.x, time.monotonic() - age)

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
        self.approach_aligned = False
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
            if self.target and now - self.target_time < 0.5:
                x, y = self.target
                clearance = x - self.front_offset
                if x <= 0.0:
                    self.finish('Docking stopped: target is behind the robot')
                    return
                bearing = math.atan2(y, x)
                if abs(bearing) >= ALIGN_ENTER:
                    self.approach_aligned = False
                elif abs(bearing) <= ALIGN_EXIT:
                    self.approach_aligned = True

                if clearance <= MIN_ALIGN_CLEARANCE and self.approach_aligned and abs(y) <= 0.05:
                    if self.depth and now - self.depth[1] < 0.25 and abs(self.depth[0] - x) <= 0.08:
                        self.enter('final_approach')
                    return
                if clearance <= MIN_ALIGN_CLEARANCE and abs(y) > 0.05:
                    self.finish("Docking stopped: target off center in final approach")
                    return
                if not self.approach_aligned:
                    if clearance <= MIN_ALIGN_CLEARANCE:
                        self.finish('Docking stopped: realign from farther back')
                        return
                    command.angular.z = max(-APPROACH_TURN_LIMIT, min(APPROACH_TURN_LIMIT, bearing))
                else:
                    command.linear.x = min(DOCK_FORWARD_SPEED, max(0.06, 0.4 * clearance))
                    # Taper steering toward zero on the final straight approach.
                    steering_scale = max(0.0, min(1.0, (clearance - MIN_ALIGN_CLEARANCE) / 0.25))
                    command.angular.z = steering_scale * bearing
            else:
                self.approach_aligned = False
        elif self.phase == 'final_approach':
            if self.depth and now - self.depth[1] < 0.25:
                clearance = self.depth[0] - self.front_offset
                if clearance <= 0.20:
                    self.enter('pause')
                    return
                if clearance > MIN_ALIGN_CLEARANCE + 0.08:
                    self.finish('Docking stopped: final depth moved outside the approach window')
                    return
                command.linear.x = 0.06
            elif now - max(self.phase_time, self.depth[1] if self.depth else 0.0) >= 1.0:
                self.finish('Docking stopped: final depth lost')
                return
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
