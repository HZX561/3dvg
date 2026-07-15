import numpy as np


WAYMO_VIEWS = ("F", "FL", "FR", "SL", "SR")

_ROTATION_ANGLES = {
    "F": 0,
    "FL": -45,
    "FR": 45,
    "SL": -90,
    "SR": 90,
}


def front_view_rotation(source_view):
    """Return the raw vehicle/LiDAR -> normalized front-view rotation."""
    if source_view not in _ROTATION_ANGLES:
        raise ValueError(f"Unknown Waymo view: {source_view}")
    angle_rad = np.radians(_ROTATION_ANGLES[source_view])
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    return np.array(
        [[cos_angle, -sin_angle, 0], [sin_angle, cos_angle, 0], [0, 0, 1]],
        dtype=np.float32,
    )


def waymo_raw_to_opencv_extrinsic(camera_to_vehicle):
    """Convert Waymo camera calibration to raw-LiDAR -> OpenCV camera.

    The stored calibration maps the Waymo camera sensor frame to the vehicle
    frame. Waymo camera coordinates use x-forward/y-left/z-up, whereas image
    projection expects OpenCV x-right/y-down/z-forward coordinates.
    """
    camera_to_vehicle = np.asarray(camera_to_vehicle, dtype=np.float64)
    if camera_to_vehicle.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 camera extrinsic, got {camera_to_vehicle.shape}")
    waymo_camera_to_opencv = np.array(
        [[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    return (waymo_camera_to_opencv @ np.linalg.inv(camera_to_vehicle)).astype(np.float32)


def waymo_front_view_to_opencv_extrinsic(camera_to_vehicle, source_view):
    """Return network front-view coordinates -> OpenCV camera transform."""
    raw_to_camera = waymo_raw_to_opencv_extrinsic(camera_to_vehicle)
    # Network points are p_front = R_front @ p_raw, hence
    # p_raw = R_front.T @ p_front.
    front_to_raw = np.eye(4, dtype=np.float32)
    front_to_raw[:3, :3] = front_view_rotation(source_view).T
    return (raw_to_camera @ front_to_raw).astype(np.float32)


def transform_to_front_view(points, boxes, source_view):
    rotation_matrix = front_view_rotation(source_view)
    angle_rad = np.radians(_ROTATION_ANGLES[source_view])

    rotated_points = np.dot(points, rotation_matrix.T)
    rotated_boxes = boxes.copy()
    expand_centroids = rotated_boxes[:, :3]
    centroids = np.dot(expand_centroids, rotation_matrix.T)
    rotated_boxes[:, :3] = centroids
    rotated_boxes[:, 6] += angle_rad

    return rotated_points, rotated_boxes
