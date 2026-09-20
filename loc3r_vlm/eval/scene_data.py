import os
from bisect import bisect_left
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import torch
from natsort import natsorted
from PIL import Image
from scipy.spatial.transform import Rotation

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

# ARKitScenes ships more vga_wide frames than lowres_wide.traj has poses. A frame only
# enters the clip if a pose lands within this many seconds of it, so every sampled frame
# has the camera pose its BEV layout target is computed from.
ARKIT_MAX_POSE_DT = 1.0

# ARKitScenes records frames in sensor orientation, so a scene shot in portrait arrives
# rotated. `arkitscenes_rotation_index` votes on the whole trajectory for the scene's
# dominant orientation and `rotate_upright` undoes it, which is the frame the model is
# trained and evaluated on. `scripts/preprocessing/compute_bev_patch_targets.py` rotates
# depth by the same index, so a patch's token position agrees with its target.
#
#   0 upright   1 left (90 CW to fix)   2 upside-down   3 right (90 CCW to fix)
#
# PIL rotates counter-clockwise, hence ROTATE_270 for the clockwise fix.
_ARKIT_UP_VECTORS = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ]
)
_PIL_ROTATION = {
    1: Image.Transpose.ROTATE_270,
    2: Image.Transpose.ROTATE_180,
    3: Image.Transpose.ROTATE_90,
}

# Where each dataset keeps a scene, relative to <data-root>, and where the RGB frames
# sit inside it. ARKitScenes splits scenes across Training/ and Validation/, which the
# training jsons do not record, so that level is resolved by looking.
_SCENE_DIR = {
    "scannet": ("scannet", "scans", "{scene}"),
    "scannetpp": ("scannetpp", "data", "{scene}"),
    "arkitscenes": ("arkitscenes", "raw", "{split}", "{scene}"),
}
_FRAMES_SUBDIR = {
    "scannet": "color",
    "scannetpp": os.path.join("iphone", "rgb"),
    "arkitscenes": "vga_wide",
}
_ARKIT_SPLITS = ("Training", "Validation")


def sample_frame_indices(num_available: int, num_frames: int):
    """`num_frames` positions spread uniformly over `[0, num_available - 1]`.

    Both endpoints are included, so a clip always starts at the scene's first frame --
    which is what makes ScanNet's `pose/0.txt` the situation-localization reference.
    """
    if num_available < num_frames:
        raise ValueError(f"need at least {num_frames} frames, found {num_available}")
    return np.linspace(0, num_available - 1, num_frames).astype(int).tolist()


def load_video_mp4_frames(video_path: str, num_frames: int) -> List[Image.Image]:
    """Uniformly sample `num_frames` from an MP4 video file as PIL images."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError(f"Could not read video frames from {video_path}")
    indices = set(sample_frame_indices(total_frames, num_frames))
    frames = []
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx in indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        idx += 1
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted from {video_path}")
    return frames


def detect_dataset_and_dir(data_root: str, scene_id: str) -> Tuple[str, str, str]:
    """Auto-detect (dataset_type, scene_directory, frames_subdir) for a given scene_id and data_root."""
    # 1. ScanNet
    for cand in (
        os.path.join(data_root, "scannet", "scans", scene_id),
        os.path.join(data_root, "scannet", scene_id),
    ):
        if os.path.isdir(os.path.join(cand, "color")):
            return "scannet", cand, "color"

    # 2. ScanNet++
    for cand in (
        os.path.join(data_root, "scannetpp", "data", scene_id),
        os.path.join(data_root, "scannetpp", scene_id),
    ):
        if os.path.isdir(os.path.join(cand, "iphone", "rgb")):
            return "scannetpp", cand, os.path.join("iphone", "rgb")

    # 3. ARKitScenes
    for split in _ARKIT_SPLITS:
        cand = os.path.join(data_root, "arkitscenes", "raw", split, scene_id)
        if os.path.isdir(os.path.join(cand, "vga_wide")):
            return "arkitscenes", cand, "vga_wide"

    # 4. Videos (.mp4)
    for cand in (
        os.path.join(data_root, scene_id),
        os.path.join(data_root, f"{scene_id}.mp4"),
        os.path.join(data_root, "video", scene_id),
        os.path.join(data_root, "video", f"{scene_id}.mp4"),
    ):
        if os.path.isfile(cand) and cand.lower().endswith(
            (".mp4", ".avi", ".mov", ".mkv")
        ):
            return "video", cand, ""

    # 5. Direct folder under data_root
    direct_cand = os.path.join(data_root, scene_id)
    if os.path.isdir(direct_cand):
        for sub in (
            "color",
            os.path.join("iphone", "rgb"),
            "rgb",
            "images",
            "vga_wide",
        ):
            if os.path.isdir(os.path.join(direct_cand, sub)):
                return "auto", direct_cand, sub
        return "auto", direct_cand, ""

    return "scannet", os.path.join(data_root, "scannet", "scans", scene_id), "color"


_CACHE_DATASETS = ("scannet", "scannetpp", "arkitscenes", "video")


def resolve_dataset(data_root: str, scene_id: str, dataset: str = "auto") -> str:
    """Concrete dataset name for cache paths. Never returns ``auto``.

    Eval and training load ``spatial_features/<dataset>/<frames>/<scene>.pt`` with
    ``dataset`` taken from the annotation (``scannet``, ``scannetpp``, ...). Extract
    with ``--dataset auto`` must write to that same directory, not ``auto/``.
    """
    if dataset == "mp4":
        dataset = "video"
    if dataset != "auto":
        return dataset
    detected, _, _ = detect_dataset_and_dir(data_root, scene_id)
    if detected == "mp4":
        detected = "video"
    if detected not in _CACHE_DATASETS:
        raise ValueError(
            f"Could not detect dataset layout for {scene_id!r} under {data_root}. "
            "Pass --dataset scannet|scannetpp|arkitscenes|video instead of auto."
        )
    return detected


def scene_dir(data_root: str, scene_id: str, dataset: str = "scannet") -> str:
    if dataset == "auto":
        _, s_dir, _ = detect_dataset_and_dir(data_root, scene_id)
        return s_dir

    if dataset in ("video", "mp4"):
        for cand in (
            os.path.join(data_root, scene_id),
            os.path.join(data_root, f"{scene_id}.mp4"),
            os.path.join(data_root, "video", scene_id),
            os.path.join(data_root, "video", f"{scene_id}.mp4"),
        ):
            if os.path.exists(cand):
                return cand
        return os.path.join(data_root, scene_id)

    if dataset not in _SCENE_DIR:
        raise ValueError(
            f"unknown dataset {dataset!r}, expected one of {sorted(_SCENE_DIR)}"
        )

    if dataset == "arkitscenes":
        for split in _ARKIT_SPLITS:
            candidate = os.path.join(data_root, "arkitscenes", "raw", split, scene_id)
            if os.path.isdir(candidate):
                return candidate
        raise FileNotFoundError(
            f"{scene_id} not found under {os.path.join(data_root, 'arkitscenes', 'raw')}/"
            f"{{{','.join(_ARKIT_SPLITS)}}} -- see the data section of the README"
        )

    path = os.path.join(
        data_root, *(p.format(scene=scene_id) for p in _SCENE_DIR[dataset])
    )
    if not os.path.exists(path) and dataset == "scannet":
        alt_path = os.path.join(data_root, "scannet", scene_id)
        if os.path.exists(alt_path):
            return alt_path
    return path


def scene_frames_dir(data_root: str, scene_id: str, dataset: str = "scannet") -> str:
    if dataset == "auto":
        _, s_dir, f_sub = detect_dataset_and_dir(data_root, scene_id)
        return os.path.join(s_dir, f_sub) if f_sub else s_dir

    if dataset in ("video", "mp4"):
        return scene_dir(data_root, scene_id, dataset)
    return os.path.join(
        scene_dir(data_root, scene_id, dataset), _FRAMES_SUBDIR[dataset]
    )


def _nearest(sorted_values, target: float) -> int:
    """Index of the value in `sorted_values` closest to `target`, ties going left."""
    i = bisect_left(sorted_values, target)
    if i == 0:
        return 0
    if i == len(sorted_values):
        return len(sorted_values) - 1
    return (
        i - 1
        if abs(target - sorted_values[i - 1]) <= abs(sorted_values[i] - target)
        else i
    )


@lru_cache(maxsize=32)
def _arkitscenes_trajectory(scene_root: str):
    """Parse `lowres_wide.traj` once into `(timestamps, cam->world poses, rotation)`.

    Every scene load needs all three, and training loads the same scene many times, so
    the parse is cached. The returned arrays are shared -- treat them as read-only.
    """
    traj_path = os.path.join(scene_root, "lowres_wide.traj")
    if not os.path.exists(traj_path):
        raise FileNotFoundError(
            f"{traj_path} not found -- ARKitScenes clips are anchored to the camera "
            f"trajectory, so lowres_wide.traj must be downloaded alongside vga_wide"
        )
    with open(traj_path) as f:
        rows = [line.split() for line in f if line.strip()]

    # float32 -> round -> str -> float. The chain matters: str() of a rounded float32
    # gives numpy's shortest round-trip repr, so 97953.6171875 lands on 97953.62 rather
    # than 97953.617. A few ms is enough to pick a different neighbouring frame, and a
    # frame matched to its neighbour's pose is worse than an ugly cast.
    timestamps = [float(str(round(np.float32(row[0]), 3))) for row in rows]

    # Each line is `ts rx ry rz tx ty tz`, an axis-angle world->cam transform. Poses are
    # used cam->world (the clip's first frame becomes the origin), so invert here.
    values = np.array([row[1:7] for row in rows], dtype=np.float64)
    rot_w2c = Rotation.from_rotvec(values[:, :3]).as_matrix()
    rot_c2w = rot_w2c.transpose(0, 2, 1)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = rot_c2w
    poses[:, :3, 3] = -np.einsum("nij,nj->ni", rot_c2w, values[:, 3:])

    # Majority vote over the trajectory for the sensor orientation: the camera's +Z row
    # of each cam->world rotation, matched against the four cardinal up directions.
    votes = (rot_c2w[:, 2, :] @ _ARKIT_UP_VECTORS.T).argmax(axis=1)
    rotation_index = int(np.bincount(votes, minlength=4).argmax()) if len(votes) else 0

    return timestamps, poses, rotation_index


def arkitscenes_rotation_index(scene_root: str) -> int:
    """Dominant sensor orientation of an ARKitScenes scene; see `_ARKIT_UP_VECTORS`."""
    return _arkitscenes_trajectory(scene_root)[2]


def rotate_upright(image: Image.Image, rotation_index: int) -> Image.Image:
    if rotation_index == 0:
        return image
    return image.transpose(_PIL_ROTATION[rotation_index])


def posed_arkitscenes_frames(scene_root: str):
    """`(vga_wide frame name, cam->world pose)` for every posed frame, in trajectory order.

    Walks `lowres_wide.traj` and takes the nearest RGB frame to each pose, dropping any
    pose further than `ARKIT_MAX_POSE_DT` from every frame. Frames without a pose never
    enter the clip, which lets the same clip serve as the layout-reconstruction
    target: `scripts/preprocessing/compute_bev_patch_targets.py` calls this too, so the
    frame a target is computed for is the frame the model is shown.
    """
    pose_ts, poses, _ = _arkitscenes_trajectory(scene_root)

    frames_dir = os.path.join(scene_root, "vga_wide")
    names = [n for n in os.listdir(frames_dir) if n.lower().endswith(IMAGE_SUFFIXES)]
    frame_ts = [float(os.path.splitext(n)[0].split("_")[-1]) for n in names]
    order = np.argsort(frame_ts)
    frame_ts = [frame_ts[i] for i in order]
    names = [names[i] for i in order]

    posed = []
    for pose_idx, t in enumerate(pose_ts):
        i = _nearest(frame_ts, t)
        if abs(frame_ts[i] - t) <= ARKIT_MAX_POSE_DT:
            posed.append((names[i], poses[pose_idx]))
    return posed


def scene_frame_paths(
    data_root: str, scene_id: str, num_frames: int, dataset: str = "scannet"
):
    """The sampled frame paths for one scene, in temporal order.

    Sorting is natural, not lexicographic: ARKitScenes names frames by float timestamp
    (`<id>_98.764.png`), where a plain sort puts `_100.863` before `_98.764`.
    """
    frames_dir = scene_frames_dir(data_root, scene_id, dataset)
    if not os.path.isdir(frames_dir):
        raise FileNotFoundError(
            f"{frames_dir} not found -- see the data section of the README"
        )

    if dataset == "arkitscenes":
        names = [
            name
            for name, _ in posed_arkitscenes_frames(
                scene_dir(data_root, scene_id, dataset)
            )
        ]
    else:
        names = natsorted(
            n for n in os.listdir(frames_dir) if n.lower().endswith(IMAGE_SUFFIXES)
        )

    return [
        os.path.join(frames_dir, names[i])
        for i in sample_frame_indices(len(names), num_frames)
    ]


def load_frames(
    data_root: str, scene_id: str, num_frames: int, dataset: str = "scannet"
):
    """A scene's clip as PIL images, upright. Supports raw frame folders and MP4 video files."""
    if dataset in ("video", "mp4") or scene_id.lower().endswith(
        (".mp4", ".avi", ".mov", ".mkv")
    ):
        v_path = scene_dir(data_root, scene_id, dataset)
        if os.path.isfile(v_path):
            return load_video_mp4_frames(v_path, num_frames)

    s_dir = scene_dir(data_root, scene_id, dataset)
    if os.path.isfile(s_dir) and s_dir.lower().endswith(
        (".mp4", ".avi", ".mov", ".mkv")
    ):
        return load_video_mp4_frames(s_dir, num_frames)

    # Check if scene directory contains an mp4 file directly instead of image frames
    f_dir = scene_frames_dir(data_root, scene_id, dataset)
    if os.path.isdir(f_dir):
        mp4s = [
            f
            for f in os.listdir(f_dir)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]
        if mp4s:
            return load_video_mp4_frames(
                os.path.join(f_dir, natsorted(mp4s)[0]), num_frames
            )

    images = [
        Image.open(path).convert("RGB")
        for path in scene_frame_paths(data_root, scene_id, num_frames, dataset)
    ]

    if dataset == "arkitscenes":
        rotation = arkitscenes_rotation_index(scene_dir(data_root, scene_id, dataset))
        images = [rotate_upright(image, rotation) for image in images]
    return images


def spatial_features_path(
    data_root: str, scene_id: str, num_frames: int, dataset: str = "scannet"
) -> str:
    """Where `extract_spatial_features.py` writes a scene's CUT3R features.

    The frame count is part of the path: features describe one particular clip, and a
    32-frame file is meaningless to a 16-frame run.
    """
    base_name = (
        os.path.splitext(scene_id)[0]
        if scene_id.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        else scene_id
    )
    return os.path.join(
        data_root, "spatial_features", dataset, str(num_frames), f"{base_name}.pt"
    )


def load_spatial_features(
    data_root: str, scene_id: str, num_frames: int, dataset: str = "scannet"
):
    path = spatial_features_path(data_root, scene_id, num_frames, dataset)
    if not os.path.isfile(path):
        return None
    return [{k: v.to("cuda") for k, v in torch.load(path).items()}]


def bev_patch_targets_path(
    data_root: str, scene_id: str, num_frames: int, dataset: str = "scannet"
) -> str:
    """Where preprocessing writes a scene's BEV layout-reconstruction targets.

    Keyed on the frame count for the same reason as `spatial_features_path`: the targets
    are one entry per visual token, so a 32-frame file says nothing about a 16-frame run.
    """
    return os.path.join(
        data_root, "bev_patch_targets", dataset, str(num_frames), f"{scene_id}.pt"
    )
