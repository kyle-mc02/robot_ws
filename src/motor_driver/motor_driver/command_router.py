"""Select manual or Nav2 velocity commands; start stopped."""
import math
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from .auto_dock import DOCK_REVERSE_SPEED

# Estimated from measured timed-course segments. These gains are open loop.
FORWARD_REQUEST_PER_MPS = 0.05 / (3.0 / 6.9)
TURN_REQUEST_PER_RAD_PER_SEC = 0.2 / ((math.pi / 2.0) / 1.92)

# Preserve the existing Nav2 command limits. These limits are body velocities.
NAV2_MAX_FORWARD = 0.40
NAV2_MAX_REVERSE = 0.10
NAV2_MAX_YAW_RATE = 0.55
NAV2_PIVOT_START_REQUEST = 0.11
DOCK_CRAWL_START_REQUEST = 0.016

# Bound the nominal track request sent to the driver. These correspond to
# approximately 122 PWM per side in autonomy.
AUTONOMOUS_TRACK_LIMIT = 0.038
STRAIGHT_TRACK_LIMIT = 0.052
STRAIGHT_TRAVEL_CONFIRMATION = 0.5
ODOM_FRESHNESS = 0.3
ODOM_TIMEOUT = 0.75


def bounded_request(target, measured, gain, correction, limit, dt):
    if target == 0.0:
        return 0.0, 0.0
    direction = math.copysign(1.0, target)
    error = direction * (target - measured)
    correction = max(-limit, min(limit, correction + gain * error * dt))
    request = gain * (abs(target) + 0.5 * error) + correction
    if direction * measured > 1.5 * abs(target):
        request = 0.0
        correction = min(0.0, correction)
    return direction * max(0.0, min(limit, request)), correction


def limit_track_output(linear, angular, limit, *, prioritize_turn):
    """Keep both track requests inside the motor limit."""
    if prioritize_turn:
        angular_limit = limit / 0.22
        angular = max(-angular_limit, min(angular_limit, angular))
        linear_limit = max(0.0, limit - 0.22 * abs(angular))
        return max(-linear_limit, min(linear_limit, linear)), angular

    scale = max(1.0, (abs(linear) + 0.22 * abs(angular)) / limit)
    return linear / scale, angular / scale


class CommandRouter(Node):
    def __init__(self):
        super().__init__('command_router')
        self.mode = 'ESTOP'
        self.command = Twist()
        self.received = float('-inf')
        self.odom_received = float('-inf')
        self.odom_stamp = None
        self.straight_since = None
        self.reset_feedback()
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status = self.create_publisher(String, '/mission_control', 10)
        self.create_subscription(String, '/mission_control', self.select, 10)
        self.create_subscription(Twist, '/cmd_vel_teleop', lambda m: self.accept(m, 'MANUAL'), 10)
        self.create_subscription(Twist, '/navigation/cmd_vel', lambda m: self.accept(m, 'NAV2'), 10)
        self.create_subscription(Twist, '/docking/cmd_vel', lambda m: self.accept(m, 'DOCK'), 10)
        self.create_subscription(Odometry, '/odom', self.update_odometry, qos_profile_sensor_data)
        self.create_timer(.05, self.tick)

    def reset_feedback(self):
        self.correction = (0.0, 0.0)
        self.directions = (0, 0)
        self.output = Twist()
        self.processed_stamp = None

    def update_odometry(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        twist = msg.twist.twist
        valid = (
            msg.header.frame_id == 'odom'
            and msg.child_frame_id == 'base_link'
            and all(math.isfinite(value) for value in (twist.linear.x, twist.angular.z))
        )
        if not valid:
            self.odom_received = float('-inf')
            return
        if self.odom_stamp is not None and stamp <= self.odom_stamp:
            if time.monotonic() - self.odom_received < ODOM_TIMEOUT:
                return
            if stamp == self.odom_stamp:
                return
            self.reset_feedback()
        self.odom_dt = min(0.15, max(0.0, (stamp - self.odom_stamp) / 1e9)) if self.odom_stamp is not None else 0.0
        self.odom_stamp = stamp
        self.odom_received = time.monotonic()
        self.measured = (twist.linear.x, twist.angular.z)

    def select(self, msg):
        if msg.data in ('MANUAL', 'NAV2', 'DOCK', 'ESTOP'):
            self.mode = msg.data
            self.straight_since = None
            self.command = Twist()
            self.received = float('-inf')
            self.reset_feedback()
            self.pub.publish(Twist())

    def accept(self, msg, mode):
        if self.mode == mode:
            self.command = msg
            self.received = time.monotonic()

    def track_limit(self, now, odom_fresh):
        # Home commands are capped below 0.25 m/s by FollowPathHome.
        straight = (
            odom_fresh and self.mode == 'NAV2'
            and self.command.linear.x >= 0.25
            and abs(self.command.angular.z) <= 0.10
            and self.measured[0] >= 0.12
            and abs(self.measured[1]) <= 0.12
        )
        if not straight:
            self.straight_since = None
            return AUTONOMOUS_TRACK_LIMIT
        if self.straight_since is None:
            self.straight_since = now
        if now - self.straight_since < STRAIGHT_TRAVEL_CONFIRMATION:
            return AUTONOMOUS_TRACK_LIMIT
        return STRAIGHT_TRACK_LIMIT

    def track_velocity(self, odom_fresh, limit):
        velocity, yaw_rate = self.command.linear.x, self.command.angular.z
        if not all(math.isfinite(value) for value in (velocity, yaw_rate)):
            self.reset_feedback()
            return self.output

        reverse = abs(DOCK_REVERSE_SPEED) if self.mode == 'DOCK' else NAV2_MAX_REVERSE
        forward_limit = NAV2_MAX_FORWARD if limit == STRAIGHT_TRACK_LIMIT else 0.32
        linear_limit = forward_limit if velocity >= 0.0 else reverse
        scale = max(1.0, abs(velocity) / linear_limit, abs(yaw_rate) / NAV2_MAX_YAW_RATE)
        velocity /= scale
        yaw_rate /= scale

        directions = tuple((value > 0.0) - (value < 0.0) for value in (velocity, yaw_rate))
        if directions != self.directions:
            self.reset_feedback()
            self.directions = directions
        if not odom_fresh or self.odom_stamp == self.processed_stamp:
            return self.output

        forward, forward_correction = bounded_request(
            velocity, self.measured[0], FORWARD_REQUEST_PER_MPS,
            self.correction[0], limit, self.odom_dt,
        )
        turn, turn_correction = bounded_request(
            yaw_rate, self.measured[1], TURN_REQUEST_PER_RAD_PER_SEC,
            self.correction[1], limit / 0.22, self.odom_dt,
        )
        # Assist a stationary pivot until odometry shows the tracks have started.
        if (self.mode == 'NAV2' and velocity == 0.0 and abs(yaw_rate) >= 0.05
                and abs(self.measured[0]) < 0.02 and abs(self.measured[1]) < 0.02):
            turn = math.copysign(max(abs(turn), NAV2_PIVOT_START_REQUEST), yaw_rate)
        # Help the dock crawl break static friction before resuming velocity feedback.
        if (self.mode == 'DOCK' and 0.0 < velocity <= 0.06 and yaw_rate == 0.0
                and abs(self.measured[0]) < 0.015 and abs(self.measured[1]) < 0.02):
            forward = max(forward, DOCK_CRAWL_START_REQUEST)
        linear, angular = limit_track_output(
            forward, turn, limit, prioritize_turn=self.mode == 'NAV2')
        if abs(linear) < abs(forward):
            forward_correction = min(forward_correction, self.correction[0])
        if abs(angular) < abs(turn):
            turn_correction = min(turn_correction, self.correction[1])
        self.correction = (forward_correction, turn_correction)
        self.output.linear.x = linear
        self.output.angular.z = angular
        self.processed_stamp = self.odom_stamp
        return self.output

    def tick(self):
        now = time.monotonic()
        if self.mode == 'ESTOP' or now - self.received >= 0.3:
            self.straight_since = None
            self.reset_feedback()
            self.pub.publish(Twist())
        elif self.mode == 'MANUAL':
            self.pub.publish(self.command)
        elif now - self.odom_received >= ODOM_TIMEOUT:
            self.straight_since = None
            self.reset_feedback()
            self.pub.publish(Twist())
        else:
            odom_fresh = now - self.odom_received < ODOM_FRESHNESS
            limit = self.track_limit(now, odom_fresh)
            output = self.track_velocity(odom_fresh, limit)
            # A cached command must also obey the lower cap when eligibility ends.
            output.linear.x, output.angular.z = limit_track_output(
                output.linear.x, output.angular.z, limit, prioritize_turn=self.mode == 'NAV2')
            self.pub.publish(output)
        self.status.publish(String(data='STATE:' + self.mode))


def main(args=None):
    rclpy.init(args=args)
    node = CommandRouter()
    try:
        rclpy.spin(node)
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
