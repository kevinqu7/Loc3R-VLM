import math
import os

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from loc3r_vlm.eval.scene_data import scene_dir
from loc3r_vlm.geometry import gravity_leveling_rotation

SITUATION_METRICS = [
    "Acc@0.5m",
    "Acc@1.0m",
    "Acc@2.0m",
    "Acc@15°",
    "Acc@30°",
    "Acc@45°",
    "Pos Error",
    "Rot Error",
]


def solve_world_yaw_from_bev_theta(M_xz, theta):
    """World yaw (about +Z) behind an observed BEV angle. M_xz maps [cos(phi); sin(phi)]
    in world XY to XZ in the leveled frame; this is the stable inverse."""
    a, b = M_xz[0, 0], M_xz[0, 1]
    c, d = M_xz[1, 0], M_xz[1, 1]
    sT, cT = np.sin(theta), np.cos(theta)
    return np.arctan2(a * sT - c * cT, d * cT - b * sT)


def convert_sit_pred(pred_sit_4d_cam0, scene_id, data_root):
    """Lift [x, z, cos, sin] from the leveled cam0 frame into the world frame.

    Returns [x, y, z, qx, qy, qz, qw] pose prediction.
    """
    xz_cam0 = pred_sit_4d_cam0[:2]
    yaw_vector_cam0 = pred_sit_4d_cam0[2:]
    yaw_cam0 = np.arctan2(yaw_vector_cam0[1], yaw_vector_cam0[0])

    # Clips start at the scene's first frame, so cam0 is always ScanNet's pose 0.
    pose_cam0_file = os.path.join(scene_dir(data_root, scene_id), "pose", "0.txt")
    T_world_cam0 = np.loadtxt(pose_cam0_file)
    assert not np.isnan(T_world_cam0).any() and not np.isinf(T_world_cam0).any()

    R_wc0 = T_world_cam0[:3, :3]
    t_wc0 = T_world_cam0[:3, 3]
    R_c0w = R_wc0.T
    t_c0w = -R_c0w @ t_wc0

    # Leveling: align gravity-in-camera to the leveled frame's up direction (-Y)
    R_align = gravity_leveling_rotation(T_world_cam0)

    # BEV -> world, assuming z_world = 0 and a yaw-only world rotation
    z_world = 0.0
    A = R_align @ R_c0w
    b = R_align @ t_c0w

    # rows (x,z) against cols (x,y), with z_world known, solve for (x_w, y_w)
    A02 = A[[0, 2], :2]
    off = b[[0, 2]] + A[[0, 2], 2] * z_world
    xy_w = np.linalg.solve(A02, xz_cam0 - off)

    yaw_world = solve_world_yaw_from_bev_theta(A02, yaw_cam0)
    quat_w = R.from_matrix(
        R.from_euler("z", yaw_world).as_matrix()
    ).as_quat()  # [x,y,z,w]

    pose_world = np.hstack((np.array([xy_w[0], xy_w[1], z_world]), quat_w))

    return pose_world


def _situation_arrow(o3d, pose, color):
    """Create an arrow whose local +X axis represents the situation direction."""
    cone = o3d.geometry.TriangleMesh.create_cone(radius=0.1, height=0.2)
    shaft = o3d.geometry.TriangleMesh.create_cylinder(radius=0.06, height=0.3)
    shaft.translate([0.0, 0.0, -0.15])
    z_to_x = cone.get_rotation_matrix_from_axis_angle([0.0, -np.pi / 2, 0.0])
    cone.rotate(z_to_x, center=(0.0, 0.0, 0.0))
    shaft.rotate(z_to_x, center=(0.0, 0.0, 0.0))
    cone.paint_uniform_color(color)
    shaft.paint_uniform_color(color)

    transform = np.eye(4)
    transform[:3, :3] = R.from_quat(pose[3:]).as_matrix()
    transform[:3, 3] = pose[:3]
    arrow = cone + shaft
    arrow.transform(transform)
    return arrow


def visualize_situation(
    scene_id,
    data_root,
    gt_pose_7d=None,
    pred_poses_7d=None,
    title=None,
):
    """Visualize world-frame poses; ground truth is green and predictions blue."""

    root = scene_dir(data_root, scene_id)
    mesh_path = os.path.join(root, f"{scene_id}_vh_clean.ply")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if not mesh.has_vertices():
        raise ValueError(f"Could not read mesh vertices from {mesh_path}")

    geometries = [mesh]
    if gt_pose_7d is not None:
        geometries.append(
            _situation_arrow(o3d, np.asarray(gt_pose_7d, dtype=float), [0.0, 1.0, 0.0])
        )
    for pose in pred_poses_7d or []:
        geometries.append(
            _situation_arrow(o3d, np.asarray(pose, dtype=float), [0.0, 0.0, 1.0])
        )

    o3d.visualization.draw_geometries(
        geometries,
        window_name=title or f"Situation localization: {scene_id}",
    )


def pos_distance(pos1, pos2):
    """Distance in the ground plane, ignoring z."""
    return math.sqrt(sum((pos1[:2] - pos2[:2]) ** 2))


def rot_distance(rot1, rot2):
    """Yaw difference in degrees, in [0, 180]. Assumes yaw-only rotations."""
    r1 = R.from_quat(rot1).as_rotvec()[-1]
    r2 = R.from_quat(rot2).as_rotvec()[-1]
    return min(abs(r1 - r2), 2 * math.pi - abs(r1 - r2)) / math.pi * 180


def score_situation(gt_pose_7d, scene_id, preds_4d_cam0, data_root):
    """Situation metrics for one question. The smallest error over `preds_4d_cam0` is
    kept, so one prediction and a set of alternative phrasings score the same way."""
    gt_pos, gt_rot = gt_pose_7d[:3], gt_pose_7d[3:]

    pos_errors, rot_errors = [], []
    for pred_4d in preds_4d_cam0:
        world = convert_sit_pred(np.array(pred_4d), scene_id, data_root)
        pos_errors.append(pos_distance(gt_pos, world[:3]))
        rot_errors.append(rot_distance(gt_rot, world[3:]))

    pos_error = min(pos_errors)
    rot_error = min(rot_errors)

    return {
        "Pos Error": pos_error,
        "Rot Error": rot_error,
        "Acc@0.5m": int(pos_error < 0.5),
        "Acc@1.0m": int(pos_error < 1.0),
        "Acc@2.0m": int(pos_error < 2.0),
        "Acc@15°": int(rot_error < 15),
        "Acc@30°": int(rot_error < 30),
        "Acc@45°": int(rot_error < 45),
    }


def aggregate_situation_scores(per_question):
    """Errors stay raw, accuracies become percentages."""
    overall = {}
    for metric in SITUATION_METRICS:
        values = [scores[metric] for scores in per_question]
        if not values:
            overall[metric] = 0.0
        elif "Error" in metric:
            overall[metric] = round(float(np.mean(values)), 2)
        else:
            overall[metric] = round(float(np.mean(values)) * 100, 2)
    return overall
