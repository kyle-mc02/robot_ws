"""Record completed live-map goals and replay them in reverse order."""
from copy import deepcopy
import math
from pathlib import Path

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import Path as PlannedPath
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


class WaypointReturn(Node):
    def __init__(self):
        super().__init__('waypoint_return')
        self.drive_enabled = self.declare_parameter('drive_enabled', False).value
        self.home = None
        self.history = []
        self.completed_plans = []
        self.outbound_goal = None
        self.outbound_plan = None
        self.return_poses = None
        self.return_total = 0
        self.operation = None
        self.stop_requested = False
        self.active_goal = None
        self.mode = 'ESTOP'
        self.message = 'Set Home at the start pose'
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.spin_client = ActionClient(self, Spin, '/spin')
        config = Path(get_package_share_directory('motor_driver')) / 'config'
        self.return_tree = str(config / 'return_intermediate_waypoint.xml')
        self.home_tree = str(config / 'return_through_waypoints.xml')
        self.server = ActionServer(
            self, NavigateToPose, '/live_waypoint', self.execute_outbound,
            goal_callback=self.accept_outbound, cancel_callback=self.cancel_outbound)
        self.status = self.create_publisher(String, '/mission_control', 10)
        self.markers = self.create_publisher(
            MarkerArray, '/mission_waypoints',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/mission_control', self.control, 10)
        self.create_subscription(PlannedPath, '/plan', self.capture_plan, 10)
        self.create_timer(0.5, self.publish_status)
        self.publish_markers()

    def publish_status(self):
        self.status.publish(String(data=f'ROUTE:{len(self.history)} recorded | {self.message}'))

    def publish_markers(self):
        markers = [Marker(action=Marker.DELETEALL)]
        points = ([self.home] if self.home is not None else []) + self.history
        for index, point in enumerate(points):
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.ns = 'mission_waypoints'
            marker.id = index
            marker.type = Marker.TEXT_VIEW_FACING
            marker.action = Marker.ADD
            marker.pose.position = deepcopy(point.pose.position)
            marker.pose.position.z += 0.15
            marker.pose.orientation.w = 1.0
            marker.scale.z = 0.16
            marker.color.r = 1.0
            marker.color.g = 0.9
            marker.color.a = 1.0
            marker.text = 'Home' if index == 0 else str(index)
            markers.append(marker)
        for index, plan in enumerate(self.completed_plans, start=1):
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.ns = 'completed_outbound_plans'
            marker.id = index
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.pose.position.z = 0.03
            marker.scale.x = 0.035
            marker.color.g = 0.65
            marker.color.b = 1.0
            marker.color.a = 0.85
            marker.points = [pose.pose.position for pose in plan.poses]
            markers.append(marker)
        self.markers.publish(MarkerArray(markers=markers))

    def capture_plan(self, plan):
        # The first plan covers the full leg. Later replans start farther along it.
        if self.outbound_goal is None or self.outbound_plan is not None:
            return
        if plan.header.frame_id != 'map' or len(plan.poses) < 2:
            return
        target = self.outbound_goal.pose.position
        end = plan.poses[-1].pose.position
        # Allow the planner's 0.25 m goal tolerance plus one map cell.
        if math.hypot(end.x - target.x, end.y - target.y) <= 0.30:
            self.outbound_plan = plan

    def current_pose(self):
        try:
            transform = self.buffer.lookup_transform('map', 'base_link', Time())
        except TransformException:
            return None
        stamp = Time.from_msg(transform.header.stamp)
        if abs((self.get_clock().now() - stamp).nanoseconds) > Duration(seconds=1).nanoseconds:
            return None
        result = PoseStamped(header=transform.header)
        position = transform.transform.translation
        result.pose.position.x = position.x
        result.pose.position.y = position.y
        result.pose.position.z = position.z
        result.pose.orientation = transform.transform.rotation
        return result

    def control(self, msg):
        command = msg.data
        if command in ('MANUAL', 'ESTOP', 'DOCK', 'STATE:MANUAL', 'STATE:ESTOP', 'STATE:DOCK'):
            mode = command.split(':')[-1]
            # Preview can plan while the router holds ESTOP. Explicit stop commands still cancel it.
            if self.operation and (command == mode or (self.drive_enabled and self.mode == 'NAV2')):
                self.request_stop()
            self.mode = mode
        elif command == 'STATE:NAV2':
            self.mode = 'NAV2'
        elif command == 'SET_HOME' and self.operation is None:
            pose = self.current_pose()
            if pose is None:
                self.message = 'Home needs a fresh live-map pose'
                return
            self.home = pose
            self.history.clear()
            self.completed_plans.clear()
            self.return_poses = None
            self.message = 'Home set. Click one Nav2 Goal at a time'
            self.publish_markers()
        elif command == 'RETURN_HOME':
            if self.operation is not None:
                self.message = f'Return unavailable while {self.operation} is in progress'
                self.get_logger().warning(self.message)
            else:
                self.start_return()
                if self.operation is None:
                    self.get_logger().warning(self.message)

    def accept_outbound(self, goal):
        if self.operation or self.return_poses is not None:
            return GoalResponse.REJECT
        if self.drive_enabled and self.mode != 'NAV2':
            self.message = 'Enable Nav2 Commands first'
            return GoalResponse.REJECT
        if goal.pose.header.frame_id != 'map' or not self.client.server_is_ready():
            self.message = 'Outbound needs a map-frame goal and a ready Nav2 action server'
            return GoalResponse.REJECT
        if self.drive_enabled and self.current_pose() is None:
            self.message = 'Outbound needs a fresh map-to-base_link transform'
            self.get_logger().warning(self.message)
            return GoalResponse.REJECT
        # Reserve the mission before scheduling execution so a second request cannot race it.
        self.operation = 'outbound'
        self.stop_requested = False
        return GoalResponse.ACCEPT

    def request_stop(self):
        if self.stop_requested:
            return
        self.stop_requested = True
        if self.active_goal is not None:
            self.active_goal.cancel_goal_async()

    def cancel_outbound(self, _):
        self.request_stop()
        return CancelResponse.ACCEPT

    async def run_action(self, client, request, feedback=None):
        if self.stop_requested or not client.server_is_ready():
            return GoalStatus.STATUS_ABORTED, None
        self.active_goal = await client.send_goal_async(request, feedback_callback=feedback)
        try:
            if not self.active_goal.accepted:
                return GoalStatus.STATUS_ABORTED, None
            if self.stop_requested:
                self.active_goal.cancel_goal_async()
            response = await self.active_goal.get_result_async()
            return response.status, response.result
        finally:
            self.active_goal = None

    def outbound_heading_error(self, target, current):
        if current is None:
            return 'Goal heading unverified. Live-map pose unavailable'
        delta = pose_yaw(target) - pose_yaw(current)
        error = abs(math.atan2(math.sin(delta), math.cos(delta)))
        if error > math.radians(5):
            return f'Goal heading missed by {math.degrees(error):.1f} degrees'
        return None

    async def execute_outbound(self, goal):
        self.message = 'Driving to outbound goal'
        self.outbound_goal = goal.request.pose
        self.outbound_plan = None
        try:
            status, result = GoalStatus.STATUS_ABORTED, None
            if await self.align_for_departure(goal.request.pose, 'Outbound'):
                self.message = 'Driving to outbound goal'
                status, result = await self.run_action(
                    self.client, goal.request, lambda feedback: goal.publish_feedback(feedback.feedback))
                if status != GoalStatus.STATUS_SUCCEEDED:
                    detail = getattr(result, 'error_msg', '') or f'action status {status}'
                    self.message = f'Outbound goal stopped or failed: {detail}'
                    self.get_logger().warning(self.message)
            if goal.is_cancel_requested:
                goal.canceled()
                self.message = 'Outbound goal canceled'
            elif status == GoalStatus.STATUS_SUCCEEDED and not self.stop_requested:
                reached = self.current_pose()
                heading_error = self.outbound_heading_error(goal.request.pose, reached)
                if heading_error is not None:
                    self.message = heading_error
                    goal.abort()
                    return result if result is not None else NavigateToPose.Result()
                goal.succeed()
                if self.home is not None:
                    self.history.append(reached)
                    if self.outbound_plan is not None:
                        self.completed_plans.append(self.outbound_plan)
                    self.publish_markers()
                    self.message = 'Waypoint recorded'
                else:
                    self.message = 'Goal complete. Set Home to record a route'
            else:
                goal.abort()
            return result if result is not None else NavigateToPose.Result()
        except Exception as error:
            self.get_logger().error(f'Outbound action failed: {error}')
            if goal.is_cancel_requested:
                goal.canceled()
            else:
                goal.abort()
            self.message = 'Outbound action failed'
            return NavigateToPose.Result()
        finally:
            self.outbound_goal = None
            self.outbound_plan = None
            self.operation = None

    def start_return(self):
        if self.drive_enabled and self.mode != 'NAV2':
            self.message = 'Enable Nav2 Commands first'
            return
        if self.home is None or not self.history:
            self.message = 'Set Home and complete an outbound goal first'
            return
        if self.return_poses == []:
            self.message = 'Return complete. Set Home for a new route'
            return
        if not self.client.server_is_ready():
            self.message = 'Return unavailable. Nav2 return action server is unavailable'
            return
        current = self.current_pose()
        if current is None:
            self.message = 'Return needs a fresh map-to-base_link transform'
            return
        if self.return_poses is None:
            self.return_poses = return_route(self.home, self.history, current)
            self.return_total = len(self.return_poses)
        self.operation = 'return'
        self.stop_requested = False
        self.executor.create_task(self.execute_return)

    async def align_for_departure(self, target, label):
        if not self.drive_enabled:
            return True
        current = self.current_pose()
        if current is None:
            self.message = f'{label} stopped. Live-map pose unavailable'
            return False
        turn = turnaround_angle(current, target, minimum_distance=0.20 if label == 'Return' else 0.45)
        if not turn:
            return True
        self.message = f'{label}: turning around'
        self.publish_status()
        spin = Spin.Goal(target_yaw=turn, time_allowance=Duration(seconds=20).to_msg())
        status, _ = await self.run_action(self.spin_client, spin)
        if status != GoalStatus.STATUS_SUCCEEDED or self.stop_requested:
            self.message = f'{label} turnaround stopped or failed. Retry to resume'
            return False
        return True

    async def execute_return(self):
        try:
            while self.return_poses and not self.stop_requested:
                final_leg = len(self.return_poses) == 1
                if not final_leg and not await self.align_for_departure(self.return_poses[0], 'Return'):
                    return
                leg = self.return_total - len(self.return_poses) + 1
                target = deepcopy(self.return_poses[0])
                target.header.stamp = self.get_clock().now().to_msg()
                p = target.pose.position
                self.message = f'Return leg {leg}/{self.return_total} to ({p.x:.2f}, {p.y:.2f})'
                self.publish_status()
                self.get_logger().info(self.message)
                tree = self.home_tree if final_leg else self.return_tree
                request = NavigateToPose.Goal(pose=target, behavior_tree=tree)
                status, result = await self.run_action(self.client, request)
                if status != GoalStatus.STATUS_SUCCEEDED or self.stop_requested:
                    detail = getattr(result, 'error_msg', '') or f'action status {status}'
                    self.message = f'Return leg {leg}/{self.return_total} stopped: {detail}'
                    self.get_logger().warning(self.message)
                    return
                self.return_poses.pop(0)
            if not self.return_poses:
                self.message = 'Home reached'
        except Exception as error:
            self.get_logger().error(f'Return action failed: {error}')
            self.message = 'Return action failed. Retry to resume'
        finally:
            self.operation = None


def pose_yaw(pose):
    q = pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def turnaround_angle(current, target, minimum_distance=0.45):
    """Face distant goals behind the robot before starting path following."""
    dx = target.pose.position.x - current.pose.position.x
    dy = target.pose.position.y - current.pose.position.y
    if math.hypot(dx, dy) <= minimum_distance:
        return 0.0
    yaw = pose_yaw(current)
    heading_error = math.atan2(dy, dx) - yaw
    turn = math.atan2(math.sin(heading_error), math.cos(heading_error))
    if abs(turn) < math.radians(120):
        return 0.0
    return turn % math.tau if abs(turn) >= math.radians(165) else turn


def return_route(home, history, current):
    route = list(reversed(deepcopy(history)))
    destination = route[0].pose.position
    position = current.pose.position
    if math.hypot(destination.x - position.x, destination.y - position.y) <= 0.20:
        route.pop(0)
    route.append(deepcopy(home))
    for pose, following in zip(route, route[1:]):
        dx = following.pose.position.x - pose.pose.position.x
        dy = following.pose.position.y - pose.pose.position.y
        if math.hypot(dx, dy) > 0.001:
            half_yaw = math.atan2(dy, dx) / 2.0
            orientation = pose.pose.orientation
            orientation.x = orientation.y = 0.0
            orientation.z = math.sin(half_yaw)
            orientation.w = math.cos(half_yaw)
    return route


def main(args=None):
    rclpy.init(args=args)
    node = WaypointReturn()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
