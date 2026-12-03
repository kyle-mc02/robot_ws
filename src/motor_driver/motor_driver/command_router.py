"""Select manual or Nav2 velocity commands; start stopped."""
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String

# Estimated from measured timed-course segments. These gains are open loop.
FORWARD_REQUEST_PER_MPS = 0.05 / (3.0 / 6.9)
TURN_REQUEST_PER_RAD_PER_SEC = 0.2 / ((math.pi / 2.0) / 1.92)

# Initial floor-test settings for track breakaway, in Nav2 command units.
NAV2_MIN_FORWARD = 0.08
NAV2_MIN_PIVOT = 0.40
FORWARD_REQUEST_SCALE = 1.05
TURN_REQUEST_SCALE = 1.12
# Match the physical-unit limits in config/nav2.yaml.
NAV2_MAX_FORWARD = 0.23958
NAV2_MAX_REVERSE = 0.10
NAV2_MAX_YAW_RATE = 0.4598


def nav2_driver_command(command):
    velocity = command.linear.x
    yaw_rate = command.angular.z
    output = Twist()
    if not math.isfinite(velocity) or not math.isfinite(yaw_rate):
        return output

    linear_limit = NAV2_MAX_FORWARD if velocity >= 0.0 else NAV2_MAX_REVERSE
    scale = max(1.0, abs(velocity) / linear_limit, abs(yaw_rate) / NAV2_MAX_YAW_RATE)
    velocity /= scale
    yaw_rate /= scale
    if velocity > 0.0:
        velocity = max(velocity, NAV2_MIN_FORWARD)
    elif velocity == 0.0 and yaw_rate != 0.0:
        # Apply the breakaway floor only when spinning in place.
        yaw_rate = math.copysign(max(abs(yaw_rate), NAV2_MIN_PIVOT), yaw_rate)

    forward_scale = FORWARD_REQUEST_SCALE if velocity > 0.0 else 1.0
    output.linear.x = velocity * FORWARD_REQUEST_PER_MPS * forward_scale
    output.angular.z = yaw_rate * TURN_REQUEST_PER_RAD_PER_SEC * TURN_REQUEST_SCALE
    return output


class CommandRouter(Node):
    def __init__(self):
        super().__init__('command_router')
        self.mode = 'ESTOP'
        self.command = Twist()
        self.received = float('-inf')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status = self.create_publisher(String, '/mission_control', 10)
        self.create_subscription(String, '/mission_control', self.select, 10)
        self.create_subscription(Twist, '/cmd_vel_teleop', lambda m: self.accept(m, 'MANUAL'), 10)
        self.create_subscription(Twist, '/navigation/cmd_vel', lambda m: self.accept(m, 'NAV2'), 10)
        self.create_subscription(Twist, '/docking/cmd_vel', lambda m: self.accept(m, 'DOCK'), 10)
        self.create_timer(.05, self.tick)

    def select(self, msg):
        if msg.data in ('MANUAL', 'NAV2', 'DOCK', 'ESTOP'):
            self.mode = msg.data
            self.command = Twist()
            self.received = float('-inf')
            self.pub.publish(Twist())

    def accept(self, msg, mode):
        if self.mode == mode:
            self.command = nav2_driver_command(msg) if mode in ('NAV2', 'DOCK') else msg
            self.received = time.monotonic()

    def tick(self):
        fresh = time.monotonic() - self.received < .3
        self.pub.publish(self.command if fresh and self.mode != 'ESTOP' else Twist())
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
