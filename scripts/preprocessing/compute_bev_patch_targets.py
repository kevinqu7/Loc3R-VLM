#!/usr/bin/env python3
"""Compute 2D (x, z) BEV patch targets for Global Layout Reconstruction.

Writes per-scene target files to:
    <data_root>/bev_patch_targets/<dataset>/<num_frames>/<scene>.pt
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
import warnings
from typing import List, Optional

import cv2
import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None
import torch
from natsort import natsorted
from scipy.spatial import cKDTree
from tqdm import tqdm

from loc3r_vlm.eval.scene_data import (
    arkitscenes_rotation_index,
    bev_patch_targets_path,
    posed_arkitscenes_frames,
    sample_frame_indices,
    scene_dir,
    scene_frame_paths,
)
from loc3r_vlm.geometry import gravity_leveling_rotation

# The token grid, fixed by the vision tower: LLaVA-Video pools SigLIP's 384x384 output
# to 14x14 tokens per frame, so a token is a 27x27 patch and 27 * 14 = 378 of the 384
# pixels are covered. The last 6 rows and columns fall outside the grid, as they do in
# the model.
PATCH_SIZE = 27
N_PATCHES = 14
NUM_TOKENS_PER_FRAME = N_PATCHES * N_PATCHES
TARGET_SIZE = (384, 384)

MIN_VALID_FRACTION = 0.5  # of a patch's pixels that must carry a depth reading
MIN_DEPTH = 0.1  # metres; below this the sensor is reporting noise
DEPTH_VARIANCE_THRESHOLD = 0.5  # m^2, patch must lie on a single surface
DISTANCE_THRESHOLD = 0.5  # metres from the ground-truth mesh

# Native colour resolution per dataset, which the intrinsics are given in.
_COLOR_SIZE = {"scannet": (1296, 968), "scannetpp": (1920, 1440)}

# Undo `scene_data.rotate_upright` on a 3D point: maps the upright camera frame back to
# the sensor frame the trajectory's poses are expressed in.
_SENSOR_FROM_UPRIGHT = {
    0: np.eye(3),
    1: np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    2: np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    3: np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
}
# Must agree with `scene_data._PIL_ROTATION`; see the note there.
_CV2_ROTATION = {
    1: cv2.ROTATE_90_CLOCKWISE,
    2: cv2.ROTATE_180,
    3: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _load_depth(path: str, rotation: int = 0) -> Optional[np.ndarray]:
    """A depth map in metres at `TARGET_SIZE`, or None if the frame has no depth.

    ARKitScenes drops depth for individual frames, which must not take the whole scene
    down -- those frames simply contribute no targets.
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if rotation:
        raw = cv2.rotate(raw, _CV2_ROTATION[rotation])
    resized = cv2.resize(raw, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.float32) / 1000.0


def _scale_intrinsics(K: np.ndarray, source_size) -> np.ndarray:
    """Rescale intrinsics from `source_size` (w, h) to `TARGET_SIZE`."""
    K = np.array(K, dtype=np.float64)[:3, :3].copy()
    K[0] *= TARGET_SIZE[0] / source_size[0]
    K[1] *= TARGET_SIZE[1] / source_size[1]
    return K


def _rotate_intrinsics(
    K: np.ndarray, width: int, height: int, rotation: int
) -> np.ndarray:
    """Intrinsics of the upright image, given those of the `width` x `height` sensor image."""
    if rotation == 0:
        return K
    out = K.copy()
    if rotation == 2:
        out[0, 2] = width - K[0, 2]
        out[1, 2] = height - K[1, 2]
        return out
    # A quarter turn swaps the axes, and with them fx/fy and cx/cy.
    out[0, 0], out[1, 1] = K[1, 1], K[0, 0]
    if rotation == 1:
        out[0, 2], out[1, 2] = height - K[1, 2], K[0, 2]
    else:
        out[0, 2], out[1, 2] = K[1, 2], width - K[0, 2]
    return out


class Scene:
    """One scene's clip, reduced to what the target computation needs.

    `depths` and `poses` are per sampled frame and index-aligned; a None depth means
    that frame contributes nothing. `sensor_from_upright` maps a point in the upright
    camera frame back into the frame `poses` are expressed in.
    """

    def __init__(self, depths, poses, K, mesh_path, sensor_from_upright=np.eye(3)):
        self.depths = depths
        self.poses = poses
        self.K = K
        self.mesh_path = mesh_path
        self.sensor_from_upright = sensor_from_upright


def _read_scannet(data_root: str, scene: str, num_frames: int) -> Scene:
    root = scene_dir(data_root, scene, "scannet")
    stems = [
        os.path.splitext(os.path.basename(p))[0]
        for p in scene_frame_paths(data_root, scene, num_frames, "scannet")
    ]

    return Scene(
        depths=[_load_depth(os.path.join(root, "depth", f"{s}.png")) for s in stems],
        poses=[np.loadtxt(os.path.join(root, "pose", f"{s}.txt")) for s in stems],
        K=_scale_intrinsics(
            np.loadtxt(os.path.join(root, "intrinsic", "intrinsic_color.txt")),
            _COLOR_SIZE["scannet"],
        ),
        mesh_path=os.path.join(root, f"{scene}_vh_clean.ply"),
    )


def _read_scannetpp(data_root: str, scene: str, num_frames: int) -> Scene:
    root = scene_dir(data_root, scene, "scannetpp")
    iphone = os.path.join(root, "iphone")
    stems = [
        os.path.splitext(os.path.basename(p))[0]
        for p in scene_frame_paths(data_root, scene, num_frames, "scannetpp")
    ]

    with open(os.path.join(iphone, "pose_intrinsic_imu.json")) as f:
        metadata = json.load(f)

    return Scene(
        depths=[_load_depth(os.path.join(iphone, "depth", f"{s}.png")) for s in stems],
        poses=[np.array(metadata[s]["aligned_pose"]) for s in stems],
        K=_scale_intrinsics(metadata[stems[0]]["intrinsic"], _COLOR_SIZE["scannetpp"]),
        mesh_path=os.path.join(root, "scans", "mesh_aligned_0.05.ply"),
    )


def _read_arkitscenes(data_root: str, scene: str, num_frames: int) -> Scene:
    root = scene_dir(data_root, scene, "arkitscenes")
    posed = posed_arkitscenes_frames(root)
    sampled = [posed[i] for i in sample_frame_indices(len(posed), num_frames)]
    rotation = arkitscenes_rotation_index(root)

    # `<w> <h> <fx> <fy> <cx> <cy>`, constant across a scene, so the first file serves.
    intrinsics_dir = os.path.join(root, "vga_wide_intrinsics")
    first = natsorted(os.listdir(intrinsics_dir))[0]
    with open(os.path.join(intrinsics_dir, first)) as f:
        width, height, fx, fy, cx, cy = (float(v) for v in f.readline().split())
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    K = _rotate_intrinsics(K, int(width), int(height), rotation)
    upright_size = (height, width) if rotation in (1, 3) else (width, height)

    return Scene(
        depths=[
            _load_depth(os.path.join(root, "lowres_depth", name), rotation)
            for name, _ in sampled
        ],
        poses=[pose for _, pose in sampled],
        K=_scale_intrinsics(K, upright_size),
        mesh_path=os.path.join(root, f"{scene}_3dod_mesh.ply"),
        sensor_from_upright=_SENSOR_FROM_UPRIGHT[rotation],
    )


_READERS = {
    "scannet": _read_scannet,
    "scannetpp": _read_scannetpp,
    "arkitscenes": _read_arkitscenes,
}


def _frame_candidates(depth: np.ndarray, K: np.ndarray):
    """Patch centres of one frame that pass the depth filters, unprojected.

    Returns `(token_offsets, points)` in the camera frame `K` describes.
    """
    span = N_PATCHES * PATCH_SIZE
    # (14, 14, 27*27): every patch's pixels on one axis, so the filters are one pass.
    patches = (
        depth[:span, :span]
        .reshape(N_PATCHES, PATCH_SIZE, N_PATCHES, PATCH_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(N_PATCHES, N_PATCHES, PATCH_SIZE * PATCH_SIZE)
    )

    measured = patches > 0
    patches = np.where(measured, patches, np.nan)
    with warnings.catch_warnings():
        # Patches with no reading at all are dropped by `enough` anyway.
        warnings.simplefilter("ignore", RuntimeWarning)
        variance = np.nanvar(patches, axis=-1)
        median = np.nanmedian(patches, axis=-1)

    enough = measured.sum(-1) >= MIN_VALID_FRACTION * PATCH_SIZE**2
    keep = enough & (variance <= DEPTH_VARIANCE_THRESHOLD) & (median > MIN_DEPTH)

    rows, cols = np.nonzero(keep)
    if rows.size == 0:
        return rows, np.empty((0, 3))

    z = median[rows, cols]
    u = cols * PATCH_SIZE + PATCH_SIZE / 2
    v = rows * PATCH_SIZE + PATCH_SIZE / 2
    points = np.stack(
        [(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1
    )
    return rows * N_PATCHES + cols, points


def compute_targets(scene: Scene):
    """Per-token 3D targets in the leveled first-camera frame."""
    pose0 = scene.poses[0]
    if not np.isfinite(pose0).all():
        raise ValueError("first frame has no valid pose, so the clip has no origin")

    world_from_cam0 = np.linalg.inv(pose0)

    # Level the reference frame: gravity is +Z in every one of these datasets' world
    # frames, and "up" in camera coordinates is -Y. Rotating one onto the other kills
    # cam-0's pitch and roll while leaving its yaw alone, which is the frame the
    # situation heads and the BEV loss both work in.
    R_align = gravity_leveling_rotation(pose0)

    token_offsets, points = [], []
    for i, (depth, pose) in enumerate(zip(scene.depths, scene.poses)):
        if depth is None or not np.isfinite(pose).all():
            continue
        offsets, frame_points = _frame_candidates(depth, scene.K)
        if offsets.size == 0:
            continue

        # Into the sensor frame the pose refers to, then into cam-0.
        frame_points = frame_points @ scene.sensor_from_upright.T
        relative = world_from_cam0 @ pose
        token_offsets.append(offsets + i * NUM_TOKENS_PER_FRAME)
        points.append(frame_points @ relative[:3, :3].T + relative[:3, 3])

    total_tokens = len(scene.depths) * NUM_TOKENS_PER_FRAME
    valid_token_mask = torch.zeros(total_tokens, dtype=torch.bool)
    bev_coords_gt = torch.zeros(total_tokens, 2, dtype=torch.float32)
    if not points:
        return valid_token_mask, bev_coords_gt

    token_offsets = np.concatenate(token_offsets)
    points = np.concatenate(points)

    # Optional GT mesh filtering to reject depth artifacts / flying points.
    if o3d is not None and scene.mesh_path and os.path.isfile(scene.mesh_path):
        try:
            mesh = o3d.io.read_triangle_mesh(scene.mesh_path)
            vertices = np.asarray(mesh.vertices)
            if vertices.size > 0:
                vertices = vertices @ world_from_cam0[:3, :3].T + world_from_cam0[:3, 3]
                distance, _ = cKDTree(vertices).query(points, workers=1)
                on_surface = distance <= DISTANCE_THRESHOLD
                token_offsets = token_offsets[on_surface]
                points = points[on_surface]
        except Exception:
            pass  # Fall back to depth filtering alone if mesh loading fails

    # Level coordinates so gravity points along -Y
    points = points @ R_align.T

    valid_token_mask[token_offsets] = True
    bev_coords_gt[token_offsets] = torch.from_numpy(points[:, [0, 2]]).float()
    return valid_token_mask, bev_coords_gt


def process_scene(scene: str, args: argparse.Namespace):
    output_path = bev_patch_targets_path(
        args.data_root, scene, args.num_frames, args.dataset
    )
    if os.path.exists(output_path):
        return scene, "skipped", ""

    try:
        parsed = _READERS[args.dataset](args.data_root, scene, args.num_frames)
        valid_token_mask, bev_coords_gt = compute_targets(parsed)
    except Exception:
        # One bad scene should not lose the rest of a multi-hour run.
        return scene, "failed", traceback.format_exc()

    num_valid = int(valid_token_mask.sum())
    if num_valid == 0:
        return scene, "failed", "no patch passed the filters"

    torch.save(
        {"valid_token_mask": valid_token_mask, "bev_coords_gt": bev_coords_gt},
        output_path,
    )
    return scene, "written", f"{num_valid} tokens"


def _worker(packed):
    return process_scene(*packed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="root holding the raw dataset trees; targets are written under it",
    )
    parser.add_argument("--dataset", default="scannet", choices=sorted(_READERS))
    parser.add_argument(
        "--scene-list",
        default=None,
        help="file with one scene id per line; defaults to the tracked training-mixture list",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=32,
        help="must match training's --frames_upbound",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="worker processes; 0 means CPU count - 1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.scene_list is None:
        args.scene_list = os.path.join(
            "scripts", "preprocessing", "scene_lists", f"{args.dataset}.txt"
        )
    with open(args.scene_list) as f:
        scenes = natsorted(line.strip() for line in f if line.strip())
    print(f"{len(scenes)} scenes from {args.scene_list}")

    os.makedirs(
        os.path.dirname(
            bev_patch_targets_path(
                args.data_root, scenes[0], args.num_frames, args.dataset
            )
        ),
        exist_ok=True,
    )

    num_workers = args.num_workers or max(1, mp.cpu_count() - 1)
    print(
        f"{num_workers} workers -> "
        f"{os.path.join(args.data_root, 'bev_patch_targets', args.dataset, str(args.num_frames))}"
    )

    counts = {"written": 0, "skipped": 0, "failed": 0}
    failures: List[str] = []
    started = time.time()

    with mp.get_context("spawn").Pool(num_workers) as pool:
        packed = [(scene, args) for scene in scenes]
        with tqdm(total=len(scenes), unit="scene") as progress:
            for scene, status, message in pool.imap_unordered(_worker, packed):
                counts[status] += 1
                if status == "failed":
                    failures.append(f"{scene}: {message}")
                    tqdm.write(f"{scene}: failed")
                progress.set_postfix_str(f"{scene}: {status}")
                progress.update(1)

    elapsed = time.time() - started
    print(
        f"\ndone in {elapsed / 60:.1f} min "
        f"({elapsed / max(len(scenes), 1):.1f}s/scene): "
        f"{counts['written']} written, {counts['skipped']} skipped, {counts['failed']} failed"
    )
    for failure in failures:
        print(f"\n--- {failure}")


if __name__ == "__main__":
    main()
