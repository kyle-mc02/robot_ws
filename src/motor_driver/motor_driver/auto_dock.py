#!/usr/bin/env python3
"""Approach the perceived lid, then execute an odometry-measured return."""
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from std_msgs.msg import String


DOCK_FORWARD_SPEED = 0.12
DOCK_REVERSE_SPEED = -0.13
DOCK_TURN_SPEED = 0.44
APPROACH_TURN_LIMIT = 0.22
ALIGN_ENTER = math.radians(8)
ALIGN_EXIT = math.radians(3)
MIN_ALIGN_CLEARANCE = 0.35
SAVED_APPROACH_CLEARANCE = 0.75
FINAL_ODOM_TIMEOUT = 0.60
DOCK_STOP_CLEARANCE = 0.15
TARGET_REACQUIRE_TIMEOUT = 12.0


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
        self.dock_pub = self.create_publisher(PointStamped, '/docking/saved_target', 10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.saved_target = None
        self.depth = None
        self.target = None
        self.odom = None
        self.target_time = self.odom_time = float('-inf')
        self.phase = 'idle'
        self.create_timer(0.05, self.tick)

    def control_callback(self, msg):
        if msg.data == 'DOCK':
            self.target = self.saved_target = self.depth = None
            self.target_time = float('-inf')
            self.enter('approach')
        elif msg.data in ('ESTOP', 'MANUAL', 'NAV2'):
            self.phase = 'idle'
            self.cmd_pub.publish(Twist())

    def target_callback(self, msg):
        x, y = msg.point.x, msg.point.y
        if msg.header.frame_id == 'base_link' and math.isfinite(x) and math.isfinite(y):
            stamp = Time.from_msg(msg.header.stamp)
            age = (self.get_clock().now() - stamp).nanoseconds / 1e9
            if 0.0 <= age < 0.5:
                self.target = msg
                self.target_time = time.monotonic() - age

    def depth_callback(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if msg.header.frame_id == 'base_link' and 0.0 <= age < 0.35 and math.isfinite(msg.point.x):
            self.depth = (msg.point.x, time.monotonic() - age)

    def save_target(self):
        target = self.target
        stamp = Time.from_msg(target.header.stamp)
        try:
            transform = self.buffer.lookup_transform('odom', target.header.frame_id, stamp)
        except TransformException:
            return False
        point = do_transform_point(target, transform)
        self.saved_target = (point.point.x, point.point.y)
        try:
            transform = self.buffer.lookup_transform('map', 'odom', stamp)
            point.header.stamp = target.header.stamp
            self.dock_pub.publish(do_transform_point(point, transform))
        except TransformException:
            self.dock_pub.publish(point)
        return True

    def odom_callback(self, msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'base_link':
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        if all(math.isfinite(value) for value in (p.x, p.y, yaw)):
            age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds / 1e9
            if 0.0 <= age < 0.75:
                self.odom = (p.x, p.y, yaw)
                self.odom_time = time.monotonic() - age

    def enter(self, phase):
        self.phase = phase
        self.phase_time = time.monotonic()
        self.origin = self.odom
        self.approach_aligned = False
        self.cmd_pub.publish(Twist())

    def finish(self, reason, *, completed=False):
        self.get_logger().info(reason)
        self.enter('idle')
        self.mission_pub.publish(String(data='NAV2' if completed else 'ESTOP'))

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
        odom_limit = FINAL_ODOM_TIMEOUT if self.phase == 'final_approach' else 0.75
        if now - self.odom_time >= odom_limit:
            self.cmd_pub.publish(command)
            return
        if self.phase == 'approach':
            if self.target and now - self.target_time < 0.5:
                x, y = self.target.point.x, self.target.point.y
                clearance = x - self.front_offset
                if x <= 0.0:
                    self.finish('Docking stopped: target is behind the robot')
                    return
                bearing = math.atan2(y, x)
                if abs(bearing) >= ALIGN_ENTER:
                    self.approach_aligned = False
                elif abs(bearing) <= ALIGN_EXIT:
                    self.approach_aligned = True

                if clearance <= SAVED_APPROACH_CLEARANCE and abs(bearing) <= ALIGN_EXIT and abs(y) <= 0.05:
                    if self.save_target():
                        self.get_logger().info(f'Saved dock target at {clearance:.2f} m clearance')
                        self.enter('final_approach')
                    else:
                        # Wait stopped while the camera-stamped target's odom TF catches up.
                        self.cmd_pub.publish(command)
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
                if now - max(self.phase_time, self.target_time) >= TARGET_REACQUIRE_TIMEOUT:
                    self.finish('Docking stopped: target lost before odometry handoff')
                    return
        elif self.phase == 'final_approach':
            x, y, yaw = self.odom
            dx, dy = self.saved_target[0] - x, self.saved_target[1] - y
            clearance = dx * math.cos(yaw) + dy * math.sin(yaw) - self.front_offset
            lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
            if abs(lateral) > 0.06 or clearance > SAVED_APPROACH_CLEARANCE + 0.08:
                self.finish('Docking stopped: saved target outside the straight approach corridor')
                return
            if self.depth and now - self.depth[1] < 0.25 and self.depth[0] - self.front_offset <= DOCK_STOP_CLEARANCE:
                self.enter('pause')
                return
            if clearance <= DOCK_STOP_CLEARANCE:
                self.enter('pause')
                return
            command.linear.x = 0.06
        elif self.phase == 'pause':
            if now - self.phase_time >= 8.0:
                self.enter('reverse')
                return
        else:
            x, y, yaw = self.odom
            start_x, start_y, start_yaw = self.origin
            travel = (x - start_x) * math.cos(start_yaw) + (y - start_y) * math.sin(start_yaw)
            if self.phase == 'reverse':
                if travel <= -0.50:
                    self.enter('turn')
                    return
                command.linear.x = DOCK_REVERSE_SPEED
            elif self.phase == 'turn':
                delta = yaw - start_yaw
                angle = math.atan2(math.sin(delta), math.cos(delta))
                if abs(angle) >= math.pi - math.radians(3):
                    self.finish('Docking return complete', completed=True)
                    return
                command.angular.z = DOCK_TURN_SPEED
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
