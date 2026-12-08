"""Brown cardboard-lid RGB-D detection for docking; independent of motor control.

The lid's broad brown face is a box_dimensions[0] x box_dimensions[1] rectangle
(42 x 24 cm). One detector finds it:

    brown colour mask -> split by depth -> rectangle -> verify against the
    measured depth plane and the known size -> pose

Box axes: x along the 42 cm edge, y along the 24 cm edge, z into the 5.5 cm
thickness (away from the camera). Dark flaps, shadows and black edges are not
part of the face: the colour range excludes them, and the size check rejects any
region that swallowed them.
"""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import json
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point, PointStamped, Pose, PoseStamped, Quaternion, TransformStamped, Vector3
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import ColorRGBA
from tf2_geometry_msgs import do_transform_point, do_transform_pose
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

MIN_DEPTH, MAX_DEPTH = 0.15, 3.0   # usable depth range in meters
WORKING_WIDTH = 320                # colour processing resolution


# ---------------------------------------------------------------- geometry
def quaternion_from_matrix(rotation):
    """Unit quaternion xyzw, including rotations close to 180 degrees."""
    rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.array([0., 0., 0., 1.])
    return np.r_[rvec.ravel() / angle * math.sin(angle / 2), math.cos(angle / 2)]


def depth_in_meters(depth, encoding):
    if encoding == '16UC1':
        return depth.astype(np.float64) * 0.001
    if encoding == '32FC1':
        return depth.astype(np.float64)
    raise ValueError('Depth must be 16UC1 millimeters or 32FC1 meters')


def pixel_rays(pixels, k, distortion):
    """Convert image coordinates to optical-frame rays with z=1."""
    pixels = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(pixels, k, distortion).reshape(-1, 2)
    return np.column_stack([xy, np.ones(len(xy))])


def project_points(points, k, distortion):
    return cv2.projectPoints(np.asarray(points), np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)


def deproject(pixel, z, k, distortion):
    return pixel_rays(pixel, k, distortion)[0] * z


def intersect_plane(pixels, normal, center, k, distortion):
    """Intersect forward camera rays with a measured face plane."""
    rays = pixel_rays(pixels, k, distortion)
    denominator = rays @ normal
    if np.any(denominator <= 1e-6):
        return None
    return rays * ((center @ normal) / denominator)[:, None]


def ordered_corners(corners):
    """Clockwise corners starting at the top-left: TL, TR, BR, BL."""
    corners = np.asarray(corners, np.float64).reshape(4, 2)
    center = corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(corners[:, 1]-center[1], corners[:, 0]-center[0]))]
    return np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)


def fit_surface_plane(samples, tolerance):
    """Bounded deterministic RANSAC, then SVD. The normal points away from the camera."""
    samples = np.asarray(samples, np.float64)
    if len(samples) < 20:
        return None
    rng = np.random.default_rng(5)
    best = np.zeros(len(samples), bool)
    threshold = min(0.015, tolerance / 2)
    for _ in range(32):
        a, b, c = samples[rng.choice(len(samples), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        inliers = np.abs((samples-a) @ normal) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(20, int(np.ceil(0.75 * len(samples)))):
        return None
    clean = samples[best]
    center = clean.mean(axis=0)
    normal = np.linalg.svd(clean-center, full_matrices=False)[2][-1]
    if normal @ center < 0:
        normal = -normal
    return clean, normal, center


def pose_geometry(center, rotation, dimensions, k, distortion, **metadata):
    """One fixed-size model supplies outline, center marker and reported pose."""
    width, height, thickness = dimensions
    face = center - rotation[:, 2] * thickness / 2
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    xyz = face + signs[:, :1]*rotation[:, 0]*width/2 + signs[:, 1:]*rotation[:, 1]*height/2
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= .05):
        return None
    pixels = project_points(np.vstack([xyz, face]), k, distortion)
    return dict(center=center, rotation=rotation, surface=face, corners_camera=xyz,
                corners=pixels[:4], pixel=pixels[4], **metadata)


# --------------------------------------------------------------- detection
def lid_color_mask(bgr, hsv_low, hsv_high):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.asarray(hsv_low, np.uint8), np.asarray(hsv_high, np.uint8))


def depth_layers(mask, depth, count=3, minimum_pixels=30):
    """Depths where brown pixels concentrate, so a brown desk or board behind the
    lid becomes its own candidate instead of merging with the lid."""
    valid = (mask > 0) & np.isfinite(depth) & (depth > MIN_DEPTH) & (depth < MAX_DEPTH)
    if np.count_nonzero(valid) < minimum_pixels:
        return []
    hist, edges = np.histogram(depth[valid], bins=np.arange(MIN_DEPTH, MAX_DEPTH + .05, .05))
    smooth = np.convolve(hist, np.ones(3), mode='same')
    layers = []
    for i in np.argsort(smooth)[::-1]:
        if smooth[i] < minimum_pixels:
            break
        z = (edges[i] + edges[i+1]) / 2
        if all(abs(z - other) > .15 for other in layers):
            layers.append(z)
        if len(layers) == count:
            break
    return layers


def face_samples(depth, corners, k, distortion):
    """3D points from the central part of a candidate face (13 x 13 grid)."""
    homography = cv2.getPerspectiveTransform(
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), corners.astype(np.float32))
    gx, gy = np.meshgrid(np.linspace(.12, .88, 13), np.linspace(.12, .88, 13))
    pixels = cv2.perspectiveTransform(
        np.stack([gx, gy], -1).reshape(1, -1, 2).astype(np.float32), homography)[0]
    u, v = np.rint(pixels[:, 0]).astype(int), np.rint(pixels[:, 1]).astype(int)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    u, v = u[inside], v[inside]
    z = depth[v, u]
    good = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    if np.count_nonzero(good) < 60:
        return np.empty((0, 3))
    return pixel_rays(np.column_stack([u[good], v[good]]), k, distortion) * z[good, None]


def evaluate_region(contour, scale, size, depth, k, distortion, dimensions,
                    min_area, max_error, plane_tolerance, accept, prior):
    """Check one brown region against the depth plane and the known lid size.

    Returns (pose, None) when it is the lid, otherwise (None, reason)."""
    area = cv2.contourArea(contour)
    if area < min_area * scale**2:
        return None, f'brown region too small ({area / scale**2:.0f} px)'
    rect = cv2.minAreaRect(contour)
    rect_area = rect[1][0] * rect[1][1]
    if rect_area <= 0 or area < 0.8 * rect_area:
        return None, 'brown region is not rectangular'
    small_corners = ordered_corners(cv2.boxPoints(rect))
    if (small_corners.min() < 2 or np.any(small_corners[:, 0] > size[0]-3)
            or np.any(small_corners[:, 1] > size[1]-3)):
        return None, 'brown region touches the image border'
    corners = small_corners / scale
    samples = face_samples(depth, corners, k, distortion)
    plane = fit_surface_plane(samples, plane_tolerance) if len(samples) else None
    if plane is None:
        return None, 'depth does not show one flat face inside the brown region'
    inliers, normal, plane_center = plane
    if abs(normal[2]) < 0.8:
        return None, 'face is turned more than about 37 degrees away from the camera'
    xyz = intersect_plane(corners, normal, plane_center, k, distortion)
    if xyz is None:
        return None, 'corner rays miss the depth plane'
    edges = np.roll(xyz, -1, axis=0) - xyz
    lengths = np.linalg.norm(edges, axis=1)
    if not np.isfinite(lengths).all() or lengths.min() <= 0:
        return None, 'degenerate face edges'
    unit = edges / lengths[:, None]
    if np.any(np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1)) > 0.2):
        return None, 'corners are not right angles in 3D'
    width, height, thickness = dimensions
    pair_a, pair_b = lengths[[0, 2]].mean(), lengths[[1, 3]].mean()
    straight = (abs(pair_a/width - 1), abs(pair_b/height - 1))
    turned = (abs(pair_a/height - 1), abs(pair_b/width - 1))
    errors, long_pair = (straight, 0) if sum(straight) <= sum(turned) else (turned, 1)
    if max(errors) > max_error:
        return None, (f'region measures {pair_a*100:.0f} x {pair_b*100:.0f} cm, '
                      f'lid is {width*100:.0f} x {height*100:.0f} cm')
    # x runs along the 42 cm edge, signed to point right (or down if vertical).
    x = (edges[0]-edges[2]) / 2 if long_pair == 0 else (edges[1]-edges[3]) / 2
    x = x - normal * (x @ normal)
    x /= np.linalg.norm(x)
    if (x[0] if abs(x[0]) >= abs(x[1]) else x[1]) < 0:
        x = -x
    rotation = np.column_stack([x, np.cross(normal, x), normal])
    surface = xyz.mean(axis=0)
    if accept is not None and not accept(surface, rotation):
        return None, 'face is at the wrong height or its short edge is not vertical'
    shift = 0. if prior is None else float(np.linalg.norm(surface - prior))
    if shift > 0.15:
        return None, 'face is far from the locked dock position'
    score = sum(errors) + (1 - len(inliers) / len(samples)) + 4 * shift
    pose = pose_geometry(surface + normal * thickness / 2, rotation, dimensions, k, distortion, score=score)
    return (pose, None) if pose is not None else (None, 'pose is behind the camera')


def find_lid(bgr, depth, k, distortion, dimensions, hsv_low, hsv_high, min_area,
             max_error=0.12, plane_tolerance=0.04, accept=None, prior=None):
    """Return (pose or None, rejection reasons)."""
    scale = min(1., WORKING_WIDTH / bgr.shape[1])
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    size = (small.shape[1], small.shape[0])
    brown = lid_color_mask(small, hsv_low, hsv_high)
    small_depth = cv2.resize(depth.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    layers = depth_layers(brown, small_depth)
    if not layers:
        return None, ['no brown pixels with valid depth']
    reasons, best = [], None
    for layer in layers:
        with np.errstate(invalid='ignore'):
            band = (brown > 0) & (np.abs(small_depth - layer) < 0.10 + 0.03 * layer)
        mask = cv2.morphologyEx(band.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))  # fills wood-grain lines
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            pose, reason = evaluate_region(contour, scale, size, depth, k, distortion, dimensions,
                                           min_area, max_error, plane_tolerance, accept, prior)
            if pose is None:
                reasons.append(reason)
            elif best is None or pose['score'] < best['score']:
                best = pose
    if best is None:
        return None, list(dict.fromkeys(reasons))[:4] or ['no brown region large enough']
    return best, []


# -------------------------------------------------------------------- ROS
class FixedDockLock:
    """Confirm and filter a stationary face center in the odometry frame."""

    def __init__(self):
        self.center = None
        self.pending = []
        self.last_seen = float('-inf')

    def prior(self, stamp):
        if stamp - self.last_seen > 6.0:
            self.center = None
        return self.center

    def update(self, point, stamp):
        if self.prior(stamp) is not None:
            if np.linalg.norm(point - self.center) > 0.15:
                return None
            self.center = 0.8 * self.center + 0.2 * point
        else:
            self.pending = [(t, p) for t, p in self.pending
                            if 0.0 < stamp - t <= 0.8 and np.linalg.norm(point - p) <= 0.07]
            self.pending.append((stamp, point))
            if len(self.pending) < 3:
                return None
            self.center = np.mean([p for _, p in self.pending], axis=0)
            self.pending.clear()
        self.last_seen = stamp
        return self.center


def make_marker(header, namespace, identifier, kind, scale, color, *, pose=None, points=(), lifetime=.5):
    """Common RViz defaults; callers specify only the visual's actual contents."""
    marker = Marker(header=header, ns=namespace, id=identifier, type=kind, action=Marker.ADD,
                    pose=pose if pose is not None else Pose(orientation=Quaternion(w=1.)),
                    scale=Vector3(x=float(scale[0]), y=float(scale[1]), z=float(scale[2])),
                    color=ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3]), points=list(points))
    marker.lifetime.sec = int(lifetime)
    marker.lifetime.nanosec = int((lifetime-int(lifetime))*1e9)
    return marker


def transform_xyz(xyz, transform):
    point = PointStamped(point=Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
    moved = do_transform_point(point, transform).point
    return np.array([moved.x, moved.y, moved.z])


def validate_parameters(p):
    dimensions = np.asarray(p['box_dimensions'], np.float64)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError('box_dimensions must be three positive finite meters')
    for name in ('mount_xyz', 'mount_rpy'):
        if len(p[name]) != 3 or not np.isfinite(p[name]).all():
            raise ValueError(f'{name} must contain three finite values')
    if p['base_frame'] == p['mount_frame']:
        raise ValueError('base_frame and mount_frame must differ')
    for name in ('brown_hsv_low', 'brown_hsv_high'):
        if len(p[name]) != 3 or np.any(np.array(p[name]) < 0) or np.any(np.array(p[name]) > [179, 255, 255]):
            raise ValueError(f'Invalid {name}')
    if np.any(np.array(p['brown_hsv_low']) > p['brown_hsv_high']):
        raise ValueError('HSV lower bound must not exceed upper bound')
    for name in ('min_contour_area', 'depth_tolerance', 'max_dimension_error',
                 'dock_face_height', 'dock_face_height_tolerance'):
        if not math.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if not math.isfinite(p['processing_rate_hz']) or not 0 < p['processing_rate_hz'] <= 15:
        raise ValueError('processing_rate_hz must be positive and <= 15')
    return dimensions


class Perception(Node):
    def __init__(self):
        super().__init__('perception')
        defaults = {
            'rgb_topic': '/camera/camera/color/image_raw/compressed',
            'depth_topic': '/camera/camera/aligned_depth_to_color/image_raw',
            'info_topic': '/camera/camera/color/camera_info',
            'base_frame': 'base_link', 'mount_frame': 'camera_link',
            'publish_mount_tf': True, 'mount_xyz': [0.24, -0.01, 0.55],
            'mount_rpy': [0.0, 0.0, 0.0],
            'dock_face_height': 0.55, 'dock_face_height_tolerance': 0.10,
            'box_dimensions': [0.42, 0.24, 0.055],
            # Orange wood-grain face only. The value floor (80) is what keeps the
            # black flaps and shadows out; tune it with capture_next_frame.
            'brown_hsv_low': [5, 90, 80], 'brown_hsv_high': [30, 255, 255],
            'min_contour_area': 1200.0, 'max_dimension_error': 0.12, 'depth_tolerance': 0.04,
            'processing_rate_hz': 6.0,
            'capture_next_frame': False, 'capture_directory': '~/robot_ws/perception_captures'}
        parameters = self.declare_parameters('', list(defaults.items()))
        self.values = {parameter.name: parameter.value for parameter in parameters}
        p = self.values
        self.dimensions = validate_parameters(p)
        cv2.setNumThreads(1)
        self.bridge = CvBridge()
        self.fixed_lock = FixedDockLock()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        if p['publish_mount_tf']:
            self.broadcaster = StaticTransformBroadcaster(self)
            transform = TransformStamped()
            transform.header.stamp = self.get_clock().now().to_msg()
            transform.header.frame_id, transform.child_frame_id = p['base_frame'], p['mount_frame']
            t = transform.transform.translation
            t.x, t.y, t.z = map(float, p['mount_xyz'])
            roll, pitch, yaw = p['mount_rpy']
            cr, sr, cp, sp, cy, sy = (math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2),
                                      math.sin(pitch/2), math.cos(yaw/2), math.sin(yaw/2))
            q = transform.transform.rotation
            q.x, q.y, q.z, q.w = (sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                                  cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy)
            self.broadcaster.sendTransform(transform)
        self.point_camera_pub = self.create_publisher(PointStamped, '/perception/point_camera', qos_profile_sensor_data)
        self.point_base_pub = self.create_publisher(PointStamped, '/perception/point_base', qos_profile_sensor_data)
        self.depth_base_pub = self.create_publisher(PointStamped, '/perception/dock_depth', qos_profile_sensor_data)
        self.pose_pub = self.create_publisher(PoseStamped, '/perception/box_pose', qos_profile_sensor_data)
        self.marker_pub = self.create_publisher(MarkerArray, '/perception/markers', qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(CompressedImage, '/perception/debug/compressed', qos_profile_sensor_data)
        self.dock_depth_anchor = None
        self.latest_rgb = None
        self.latest_depth = None
        self.depth_history = deque(maxlen=8)
        self.rgb_history = deque(maxlen=8)
        self.last_paired_rgb = float('-inf')
        self.last_paired_depth = float('-inf')
        self.camera_info = None
        self.create_subscription(CompressedImage, p['rgb_topic'], self.rgb_callback, qos_profile_sensor_data)
        self.create_subscription(Image, p['depth_topic'], self.depth_callback, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, p['info_topic'], self.info_callback, qos_profile_sensor_data)
        self.create_timer(1.0 / p['processing_rate_hz'], self.process_latest)
        self.last_warning = -float('inf')
        self.get_logger().info(
            f'Perception at up to {p["processing_rate_hz"]:g} Hz; run on the robot so raw RGB/depth stay local.')

    # ---- inputs
    def info_callback(self, info):
        self.camera_info = info

    def rgb_callback(self, rgb):
        self.latest_rgb = rgb
        self.rgb_history.append(rgb)

    def depth_callback(self, depth):
        self.latest_depth = depth
        self.depth_history.append(depth)
        if self.dock_depth_anchor is None or self.camera_info is None:
            return
        try:
            image = depth_in_meters(self.bridge.imgmsg_to_cv2(depth, 'passthrough'), depth.encoding)
            self.publish_dock_depth(image, depth.header, self.camera_info)
        except (ValueError, CvBridgeError, cv2.error) as error:
            self.warn(str(error))

    def publish_dock_depth(self, depth, header, info):
        """Depth-only tracking of the last detected face center for the final approach."""
        if info.header.frame_id != header.frame_id:
            return
        pixel, anchor_z, anchor_stamp = self.dock_depth_anchor
        if not 0.0 < self.stamp_seconds(header) - anchor_stamp < 6.0:
            return
        u, v = np.rint(pixel).astype(int)
        if not (8 <= v < depth.shape[0] - 8 and 8 <= u < depth.shape[1] - 8):
            return
        patch = depth[v-8:v+9, u-8:u+9]
        valid = patch[np.isfinite(patch) & (patch > 0.10)]
        if valid.size < patch.size * 0.6:
            return
        z = float(np.median(valid))
        if not anchor_z - 0.24 <= z <= anchor_z + 0.06 or np.median(np.abs(valid - z)) > 0.025:
            return
        camera = np.asarray(info.k, np.float64).reshape(3, 3)
        if not np.isfinite(camera).all() or min(camera[0, 0], camera[1, 1]) <= 0:
            return
        xyz = deproject(pixel, z, camera, np.asarray(info.d, np.float64))
        try:
            transform = self.buffer.lookup_transform(
                self.values['base_frame'], header.frame_id, Time.from_msg(header.stamp))
        except TransformException:
            return
        point = PointStamped(header=header, point=Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
        base_point = do_transform_point(point, transform)
        # AutoDock checks sensor age. The static camera transform has its own stamp.
        base_point.header.stamp = header.stamp
        self.depth_base_pub.publish(base_point)

    def matching_frames(self):
        """Newest RGB frame with an aligned depth frame within 0.1 s, both fresh."""
        now = self.get_clock().now().nanoseconds / 1e9
        for rgb in reversed(self.rgb_history):
            stamp = self.stamp_seconds(rgb.header)
            if stamp <= self.last_paired_rgb or not 0.0 <= now - stamp <= 0.35:
                continue
            candidates = (
                depth for depth in self.depth_history
                if depth.header.frame_id == rgb.header.frame_id
                and self.stamp_seconds(depth.header) > self.last_paired_depth
                and 0.0 <= now - self.stamp_seconds(depth.header) <= 0.35)
            depth = min(candidates, key=lambda frame: abs(self.stamp_seconds(frame.header) - stamp), default=None)
            if depth is not None and abs(self.stamp_seconds(depth.header) - stamp) <= 0.1:
                self.last_paired_rgb = stamp
                self.last_paired_depth = self.stamp_seconds(depth.header)
                return rgb, depth
        return None

    # ---- processing
    def process_latest(self):
        capture = self.get_parameter('capture_next_frame').value
        pair = self.matching_frames()
        if capture:
            frame = pair if pair is not None else (self.latest_rgb, self.latest_depth)
            if frame[0] is not None:
                self.capture_frame(*frame)
        if pair is not None:
            self.process(*pair)

    @staticmethod
    def stamp_seconds(header):
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def warn(self, message):
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self.last_warning >= 2:
            self.get_logger().warning(message)
            self.last_warning = now

    def process(self, rgb, depth_msg):
        info, p = self.camera_info, self.values
        if info is None:
            self.warn('Waiting for color CameraInfo')
            return
        try:
            bgr = self.bridge.compressed_imgmsg_to_cv2(rgb, 'bgr8')
            frame = rgb.header.frame_id
            if not frame or info.header.frame_id != frame or depth_msg.header.frame_id != frame:
                raise ValueError('RGB, aligned depth and CameraInfo must share the color optical frame')
            if ((bgr.shape[1], bgr.shape[0]) != (depth_msg.width, depth_msg.height)
                    or (info.width, info.height) != (bgr.shape[1], bgr.shape[0])):
                raise ValueError('RGB, aligned depth and CameraInfo dimensions must match')
            if info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                raise ValueError('Unsupported distortion model; use calibrated plumb_bob/rational_polynomial RGB')
            k = np.asarray(info.k, np.float64).reshape(3, 3)
            distortion = np.asarray(info.d, np.float64)
            if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.isfinite(distortion).all():
                raise ValueError('Invalid camera intrinsics')
            depth = depth_in_meters(self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough'), depth_msg.encoding)
            stamp = self.stamp_seconds(rgb.header)
            capture_time = Time.from_msg(rgb.header.stamp)
            try:
                transform = self.buffer.lookup_transform(p['base_frame'], frame, capture_time)
                try:
                    camera_to_odom = self.buffer.lookup_transform('odom', frame, capture_time)
                    odom_to_camera = self.buffer.lookup_transform(frame, 'odom', capture_time)
                except TransformException:
                    camera_to_odom = self.buffer.lookup_transform('odom', frame, Time())
                    latest = Time.from_msg(camera_to_odom.header.stamp)
                    if abs((latest - capture_time).nanoseconds) > 250_000_000:
                        raise
                    odom_to_camera = self.buffer.lookup_transform(frame, 'odom', latest)
            except TransformException as error:
                self.warn(f'Dock lock waiting for camera-to-odom transform: {error}')
                return

            q = transform.transform.rotation   # robot vertical expressed in camera coordinates
            up = np.array([2*(q.x*q.z - q.w*q.y), 2*(q.y*q.z + q.w*q.x), 1 - 2*(q.x*q.x + q.y*q.y)])

            def accept(surface, rotation):
                height_ok = abs(transform_xyz(surface, transform)[2] - p['dock_face_height']) \
                    <= p['dock_face_height_tolerance']
                return height_ok and abs(up @ rotation[:, 1]) >= math.cos(math.radians(30))

            anchor = self.fixed_lock.prior(stamp)
            prior = None if anchor is None else transform_xyz(anchor, odom_to_camera)
            result, reasons = find_lid(
                bgr, depth, k, distortion, self.dimensions,
                list(self.get_parameter('brown_hsv_low').value),
                list(self.get_parameter('brown_hsv_high').value),
                p['min_contour_area'], p['max_dimension_error'], p['depth_tolerance'],
                accept=accept, prior=prior)
            if result is None:
                self.warn('No lid: ' + '; '.join(reasons))
                return
            locked =self.fixed_lock.update(transform_xyz(result['surface'], camera_to_odom), stamp)
            if locked is None:
                return
            rotation = result['rotation']
            surface = transform_xyz(locked, odom_to_camera)
            result = pose_geometry(surface + rotation[:, 2] * self.dimensions[2] / 2,
                                   rotation, self.dimensions, k, distortion)
            if result is None:
                return
            point = PointStamped(header=rgb.header)
            point.point.x, point.point.y, point.point.z = map(float, result['surface'])
            self.point_camera_pub.publish(point)
            base_point = do_transform_point(point, transform)
            base_point.header.stamp = rgb.header.stamp
            self.point_base_pub.publish(base_point)
            if 0.0 < base_point.point.x <= 0.70:
                self.dock_depth_anchor = (result['pixel'], result['surface'][2], stamp)
            camera_pose = Pose()
            camera_pose.position.x, camera_pose.position.y, camera_pose.position.z = map(float, result['center'])
            o = camera_pose.orientation
            o.x, o.y, o.z, o.w = map(float, quaternion_from_matrix(result['rotation']))
            pose = PoseStamped(header=base_point.header)
            pose.pose = do_transform_pose(camera_pose, transform)
            self.pose_pub.publish(pose)
            self.publish_markers(base_point, pose, rgb.header, result['corners_camera'], result['center'])
            if self.debug_pub.get_subscription_count():
                cv2.polylines(bgr, [result['corners'].astype(np.int32)], True, (0, 255, 0), 2)
                u, v = np.rint(result['pixel']).astype(int)
                cv2.circle(bgr, (u, v), 4, (0, 255, 255), -1)
                cv2.putText(bgr, f'center ({u}, {v}) px; depth {result["surface"][2]:.2f}m',
                            (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                debug = self.bridge.cv2_to_compressed_imgmsg(bgr)
                debug.header = rgb.header
                self.debug_pub.publish(debug)
        except (ValueError, CvBridgeError, cv2.error) as error:
            self.warn(str(error))

    def publish_markers(self, point, pose, camera_header, corners_camera, center_camera):
        contour = [Point(x=float(x), y=float(y), z=float(z))
                   for x, y, z in np.vstack([corners_camera, corners_camera[:1]])]
        center = Point(x=float(center_camera[0]), y=float(center_camera[1]), z=float(center_camera[2]))
        self.marker_pub.publish(MarkerArray(markers=[
            make_marker(point.header, 'detected_surface', 0, Marker.SPHERE, (.035, .035, .035), (0., 1., 0., 1.),
                        pose=Pose(position=point.point, orientation=Quaternion(w=1.))),
            make_marker(pose.header, 'box_pose', 1, Marker.CUBE, self.dimensions, (0., 0., 1., .35), pose=pose.pose),
            make_marker(camera_header, 'detected_contour', 2, Marker.LINE_STRIP, (.004, 0., 0.), (0., 1., 0., 1.),
                        points=contour),
            make_marker(camera_header, 'box_center_camera', 3, Marker.SPHERE, (.01, .01, .01), (1., 1., 0., 1.),
                        pose=Pose(position=center, orientation=Quaternion(w=1.)))]))

    def capture_frame(self, rgb, depth_msg):
        """Save one frame, the colour mask and the intrinsics for offline HSV tuning."""
        self.set_parameters([Parameter('capture_next_frame', value=False)])
        folder = Path(self.get_parameter('capture_directory').value).expanduser() / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f') + 'Z')
        try:
            folder.mkdir(parents=True, exist_ok=False)
            bgr = self.bridge.compressed_imgmsg_to_cv2(rgb, 'bgr8')
            low, high = (list(self.get_parameter(n).value) for n in ('brown_hsv_low', 'brown_hsv_high'))
            cv2.imwrite(str(folder / 'rgb.png'), bgr)
            cv2.imwrite(str(folder / 'hsv_mask.png'), lid_color_mask(bgr, low, high))
            data = {'hsv_low': low, 'hsv_high': high, 'rgb_frame': rgb.header.frame_id}
            info = self.camera_info
            if info is not None:
                data.update(K=list(info.k), D=list(info.d), width=info.width, height=info.height)
            if depth_msg is not None:
                np.save(folder / 'depth_m.npy',
                        depth_in_meters(self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough'), depth_msg.encoding))
            (folder / 'camera_info.json').write_text(json.dumps(data, indent=2))
            self.get_logger().info(f'Saved capture: {folder}')
        except (OSError, ValueError, CvBridgeError, cv2.error) as error:
            self.warn(f'Capture failed: {error}')


def main(args=None):
    rclpy.init(args=args)
    node = Perception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()