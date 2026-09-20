import numpy as np

# World gravity direction for every dataset used here: ScanNet, ScanNet++ and
# ARKitScenes all store z-up world frames.
WORLD_GRAVITY = np.array([0.0, 0.0, 1.0])
# "Up" in the leveled camera frame. y points down, so up is -y.
LEVELED_UP = np.array([0.0, -1.0, 0.0])


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation matrix for `angle` radians about `axis`."""
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def align_vec_a_to_b(a, b, eps: float = 1e-12) -> np.ndarray:
    """Shortest-arc rotation with det = +1 taking `a` onto `b`."""
    a = np.asarray(a, dtype=float)
    a = a / np.linalg.norm(a)
    b = np.asarray(b, dtype=float)
    b = b / np.linalg.norm(b)
    cos = float(np.dot(a, b))

    if cos > 1 - eps:
        return np.eye(3)
    if cos < -1 + eps:
        # Antiparallel: every perpendicular axis is a valid half turn, so pick one
        # deterministically rather than letting the cross product collapse to zero.
        e = np.zeros(3)
        e[int(np.argmin(np.abs(a)))] = 1.0
        return _rot_axis_angle(np.cross(a, e), np.pi)

    axis = np.cross(a, b)
    sin = np.linalg.norm(axis)
    return _rot_axis_angle(axis / sin, np.arctan2(sin, cos))


def gravity_leveling_rotation(pose_cam0: np.ndarray) -> np.ndarray:
    """Rotation that removes roll and pitch from the first camera of a clip.

    Args:
        pose_cam0: the 4x4 camera-to-world pose of the clip's first frame.

    Returns:
        The 3x3 rotation taking points in the camera-0 frame to the leveled frame,
        where y is vertical and (x, z) is the ground plane.
    """
    gravity_in_cam0 = pose_cam0[:3, :3].T @ WORLD_GRAVITY
    return align_vec_a_to_b(gravity_in_cam0, LEVELED_UP)
