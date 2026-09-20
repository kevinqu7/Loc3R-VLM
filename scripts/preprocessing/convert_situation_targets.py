#!/usr/bin/env python3
"""Convert SQA3D or MSR3D annotations into Loc3R-VLM situation targets."""

import argparse
import json
import os
from functools import lru_cache

import numpy as np
from tqdm import tqdm

from loc3r_vlm.geometry import gravity_leveling_rotation


def resolve_scene(data_root, scene_id):
    """Find a ScanNet scene in the official or legacy directory layout."""
    candidates = (
        os.path.join(data_root, "scannet", "scans", scene_id),
        os.path.join(data_root, "scannet", scene_id),
        os.path.join(data_root, scene_id),
    )
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f"Could not find {scene_id!r} under {data_root!r}; expected "
        "scannet/scans/<scene>, scannet/<scene>, or <scene>"
    )


@lru_cache(maxsize=None)
def load_alignment(scene_dir):
    scene_id = os.path.basename(scene_dir)
    path = os.path.join(scene_dir, f"{scene_id}.txt")
    with open(path, encoding="utf-8") as metadata:
        for line in metadata:
            if line.startswith("axisAlignment"):
                values = line.split("=", 1)[1].split()
                if len(values) == 16:
                    return np.asarray(values, dtype=float).reshape(4, 4)
    raise ValueError(f"No valid axisAlignment matrix in {path}")


@lru_cache(maxsize=None)
def load_scene_center(scene_dir, mesh_suffix="_vh_clean.ply"):
    """Load the mesh center used by the source situation annotations."""
    import open3d as o3d

    scene_id = os.path.basename(scene_dir)
    mesh_path = os.path.join(scene_dir, f"{scene_id}{mesh_suffix}")
    vertices = np.asarray(o3d.io.read_triangle_mesh(mesh_path).vertices)
    if vertices.size == 0:
        raise ValueError(f"Could not read mesh vertices from {mesh_path}")
    return (vertices.max(axis=0) + vertices.min(axis=0)) / 2


@lru_cache(maxsize=None)
def load_camera_pose(scene_dir):
    pose = np.loadtxt(os.path.join(scene_dir, "pose", "0.txt"))
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"Invalid camera pose for {os.path.basename(scene_dir)}")
    return pose


def world_pose_to_bev(world_pose, camera_pose):
    """Map world ``[x,y,z,qx,qy,qz,qw]`` to ``[x,z,cos(yaw),sin(yaw)]``.

    This is the training target the situation heads regress. The frame it lands in --
    the gravity-leveled first camera of the clip -- is defined in
    ``loc3r_vlm/geometry.py``; ``sqa3d_utils.convert_sit_pred`` is the inverse.
    """
    from scipy.spatial.transform import Rotation

    world_from_agent = np.eye(4)
    world_from_agent[:3, :3] = Rotation.from_quat(world_pose[3:]).as_matrix()
    world_from_agent[:3, 3] = world_pose[:3]
    world_from_agent[2, 3] = 0.0

    camera_from_world = np.eye(4)
    camera_from_world[:3, :3] = camera_pose[:3, :3].T
    camera_from_world[:3, 3] = -camera_from_world[:3, :3] @ camera_pose[:3, 3]

    leveled_from_camera = gravity_leveling_rotation(camera_pose)
    leveled_from_agent = np.eye(4)
    leveled_from_agent[:3, :3] = leveled_from_camera
    leveled_from_agent = leveled_from_agent @ camera_from_world @ world_from_agent

    x, z = leveled_from_agent[[0, 2], 3]
    forward = leveled_from_agent[:3, :3] @ np.array([1.0, 0.0, 0.0])
    yaw = np.arctan2(forward[2], forward[0])
    return np.array([x, z, np.cos(yaw), np.sin(yaw)])


def sqa3d_position(item):
    """Read a pose from merged data or an official SQA3D annotation record."""
    if isinstance(item["position"], list):
        pose = np.asarray(item["position"], dtype=float)
    else:
        position, rotation = item["position"], item["rotation"]
        pose = np.array(
            [
                position["x"],
                position["y"],
                position["z"],
                rotation["_x"],
                rotation["_y"],
                rotation["_z"],
                rotation["_w"],
            ]
        )
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite SQA3D pose with seven values")
    return pose


def sqa3d_world_pose(item, scene_center):
    """Convert the scene-centered official SQA3D pose to world coordinates."""
    position = sqa3d_position(item)
    world_pose = position.copy()
    world_pose[:3] += np.asarray(scene_center, dtype=float)
    return position, world_pose


def convert_sqa3d(item, data_root, index):
    item = item.copy()
    scene_dir = resolve_scene(data_root, item["scene_id"])
    position, world_pose = sqa3d_world_pose(item, load_scene_center(scene_dir))

    item.setdefault("question_id", index)
    item["position"] = position.tolist()
    item["situation_world_7d"] = world_pose.tolist()
    item["situation_bev_4d"] = world_pose_to_bev(
        world_pose, load_camera_pose(scene_dir)
    ).tolist()
    return item


def convert_msr3d(item, data_root, _index):
    from scipy.spatial.transform import Rotation

    item = item.copy()
    scene_dir = resolve_scene(data_root, item["scan_id"])
    inverse = np.linalg.inv(load_alignment(scene_dir))
    world_location = (inverse @ np.append(item["location"], 1.0))[:3]
    forward = inverse[:3, :3] @ np.asarray(item["orientation"], dtype=float)
    forward /= np.linalg.norm(forward)

    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)

    camera_axes = np.column_stack((right, down, forward))
    source_remap = (
        Rotation.from_euler("y", -90, degrees=True).as_matrix()
        @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
    )
    quaternion = Rotation.from_matrix(camera_axes @ source_remap.T).as_quat()
    world_pose = np.concatenate((world_location, quaternion))
    position = world_pose.copy()
    position[:3] -= load_scene_center(scene_dir, "_vh_clean.ply")

    item["position"] = position.tolist()
    item["situation_world_7d"] = world_pose.tolist()
    item["situation_bev_4d"] = world_pose_to_bev(
        world_pose, load_camera_pose(scene_dir)
    ).tolist()
    return item


CONVERTERS = {"sqa3d": convert_sqa3d, "msr3d": convert_msr3d}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CONVERTERS)
    parser.add_argument("--input_json", required=True, help="source annotation JSON")
    parser.add_argument(
        "--output_json", required=True, help="converted annotation JSON"
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="root containing ScanNet scenes (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.input_json, encoding="utf-8") as source:
        raw = json.load(source)
    items = raw["annotations"] if isinstance(raw, dict) else raw
    convert = CONVERTERS[args.dataset]
    converted = [
        convert(item, args.data_root, index)
        for index, item in enumerate(tqdm(items, unit="item"))
    ]

    with open(args.output_json, "w", encoding="utf-8") as destination:
        json.dump(converted, destination, indent=2, ensure_ascii=False)
    print(f"Wrote {len(converted)} {args.dataset} items to {args.output_json}")


if __name__ == "__main__":
    main()
