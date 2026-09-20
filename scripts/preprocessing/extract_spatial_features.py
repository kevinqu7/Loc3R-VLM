#!/usr/bin/env python3
"""Cache CUT3R camera-pose priors for supported RGB datasets.

Writes per-scene feature files to:
    <data_root>/spatial_features/<dataset>/<num_frames>/<scene>.pt

``--dataset auto`` detects the layout per scene and writes under that name
(``scannet``, ``scannetpp``, ``arkitscenes``, or ``video``), never ``auto/``.
"""

import argparse
import json
import os
import traceback
from typing import List, Tuple

import torch
import torch.multiprocessing as mp
import torch.nn as nn
from natsort import natsorted
from PIL import Image
from tqdm import tqdm

from loc3r_vlm.eval.scene_data import (
    load_frames,
    resolve_dataset,
    spatial_features_path,
)
from loc3r_vlm.model.multimodal_encoder.siglip_encoder import SigLipImageProcessor
from loc3r_vlm.model.multimodal_spatial_encoder.cut3r_spatial_encoder import (
    Cut3rEncoder,
    Cut3rSpatialConfig,
)

# CUT3R consumes 432x432; the SigLIP processor's own size is 384, so frames are
# resized after preprocessing.
CUT3R_INPUT_SIZE = (432, 432)
SCANNET_EVAL_SCENES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "scene_lists", "scannet_eval.txt"
)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def build_processor(config_path: str) -> SigLipImageProcessor:
    with open(config_path) as f:
        cfg = json.load(f)
    size = cfg.get("size", (384, 384))
    return SigLipImageProcessor(
        image_mean=cfg.get("image_mean", (0.5, 0.5, 0.5)),
        image_std=cfg.get("image_std", (0.5, 0.5, 0.5)),
        size=tuple(size.values()) if isinstance(size, dict) else size,
        resample=cfg.get("resample", 3),
        rescale_factor=cfg.get("rescale_factor", 1 / 255.0),
    )


def preprocess_frames(
    images: List[Image.Image],
    processor: SigLipImageProcessor,
    target_size: Tuple[int, int] = CUT3R_INPUT_SIZE,
) -> torch.Tensor:
    """Preprocess one scene's frames into (num_frames, C, H, W)."""
    pixel_values = processor.preprocess(images=images, return_tensors="pt")[
        "pixel_values"
    ]

    if pixel_values.shape[-2:] != target_size:
        pixel_values = nn.functional.interpolate(
            pixel_values, size=target_size, mode="bilinear", align_corners=False
        )

    if torch.isnan(pixel_values).any():
        raise ValueError(
            f"{torch.isnan(pixel_values).sum().item()} NaNs after preprocessing"
        )
    return pixel_values


def extract_scene(
    encoder: Cut3rEncoder,
    processor: SigLipImageProcessor,
    images: List[Image.Image],
    output_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    frames = preprocess_frames(images, processor).to(device=device, dtype=dtype)

    with torch.no_grad():
        camera_tokens, _ = encoder(frames, point_cloud_output_paths=None)

    if not torch.isfinite(camera_tokens).all():
        raise ValueError(
            f"{(~torch.isfinite(camera_tokens)).sum().item()} non-finite values in camera_tokens"
        )

    temporary_path = output_path + ".tmp"
    torch.save(
        {"camera_tokens": camera_tokens.cpu()},
        temporary_path,
    )
    os.replace(temporary_path, output_path)


def gpu_worker(gpu_id: int, scenes: List[str], args: argparse.Namespace) -> None:
    if not scenes:
        return

    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    dtype = DTYPES[args.precision]

    encoder = (
        Cut3rEncoder(Cut3rSpatialConfig(weights_path=args.cut3r_weights_path))
        .to(device=device, dtype=dtype)
        .eval()
    )
    processor = build_processor(args.processor_config_path)

    skipped, failed = 0, 0
    for scene in tqdm(scenes, desc=f"gpu{gpu_id}", unit="scene"):
        dataset = resolve_dataset(args.data_root, scene, args.dataset)
        output_path = spatial_features_path(
            args.data_root, scene, args.num_frames, dataset
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if os.path.isfile(output_path):
            skipped += 1
            continue

        try:
            images = load_frames(args.data_root, scene, args.num_frames, dataset)
            extract_scene(encoder, processor, images, output_path, device, dtype)
        except Exception:
            # One bad scene should not lose the rest of a multi-hour run.
            failed += 1
            tqdm.write(f"[gpu{gpu_id}] {scene}: failed")
            traceback.print_exc()

    print(
        f"[gpu{gpu_id}] done: {len(scenes) - skipped - failed} written, {skipped} skipped, {failed} failed"
    )
    if failed:
        raise RuntimeError(
            f"feature extraction failed for {failed} scene(s) on gpu{gpu_id}"
        )


def discover_scenes(data_root: str, dataset: str) -> List[str]:
    """Auto-discover scene IDs from data_root when no --scene-list is specified."""
    scenes = []
    datasets_to_check = (
        ["scannet", "scannetpp", "arkitscenes", "video"]
        if dataset == "auto"
        else [dataset]
    )

    for ds in datasets_to_check:
        if ds == "scannet":
            scans_dir = os.path.join(data_root, "scannet", "scans")
            if not os.path.isdir(scans_dir):
                scans_dir = os.path.join(data_root, "scannet")
            if os.path.isdir(scans_dir):
                scenes.extend(
                    d
                    for d in os.listdir(scans_dir)
                    if os.path.isdir(os.path.join(scans_dir, d))
                )
        elif ds == "scannetpp":
            scans_dir = os.path.join(data_root, "scannetpp", "data")
            if not os.path.isdir(scans_dir):
                scans_dir = os.path.join(data_root, "scannetpp")
            if os.path.isdir(scans_dir):
                scenes.extend(
                    d
                    for d in os.listdir(scans_dir)
                    if os.path.isdir(os.path.join(scans_dir, d))
                )
        elif ds == "arkitscenes":
            raw_dir = os.path.join(data_root, "arkitscenes", "raw")
            if os.path.isdir(raw_dir):
                for split in ("Training", "Validation"):
                    s_dir = os.path.join(raw_dir, split)
                    if os.path.isdir(s_dir):
                        scenes.extend(
                            d
                            for d in os.listdir(s_dir)
                            if os.path.isdir(os.path.join(s_dir, d))
                        )
        elif ds in ("video", "mp4"):
            v_dir = os.path.join(data_root, "video")
            if not os.path.isdir(v_dir):
                v_dir = data_root
            if os.path.isdir(v_dir):
                for root, _, files in os.walk(v_dir):
                    for f in files:
                        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                            rel = os.path.relpath(os.path.join(root, f), v_dir)
                            scenes.append(rel)

    if not scenes and os.path.isdir(data_root):
        scenes = [
            d
            for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d))
        ]
    return natsorted(list(set(scenes)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="root holding the raw dataset trees; features are written under it",
    )
    parser.add_argument(
        "--dataset",
        default="auto",
        choices=["auto", "scannet", "scannetpp", "arkitscenes", "video", "mp4"],
        help="dataset layout type (auto detects automatically)",
    )
    parser.add_argument(
        "--scene-list",
        default=None,
        help="optional file with one scene id per line; auto-discovered if omitted",
    )
    parser.add_argument(
        "--cut3r-weights-path",
        default="CUT3R/src/cut3r_512_dpt_4_64.pth",
        help="path to CUT3R weights (default: CUT3R/src/cut3r_512_dpt_4_64.pth)",
    )
    parser.add_argument(
        "--processor-config-path",
        default="scripts/preprocessing/preprocessor_config.json",
        help="path to preprocessor config json (default: scripts/preprocessing/preprocessor_config.json)",
    )
    parser.add_argument(
        "--precision",
        choices=sorted(DTYPES),
        default="fp16",
        help="fp16 matches the precision the released feature files were written in",
    )
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument(
        "--gpu-id", type=int, default=0, help="which GPU to use when --num-gpus 1"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=1, help="split the scenes across this many GPUs"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.scene_list and os.path.isfile(args.scene_list):
        with open(args.scene_list) as f:
            scenes = natsorted(line.strip() for line in f if line.strip())
        print(f"{len(scenes)} scenes from {args.scene_list}")
    elif args.dataset == "scannet" and os.path.isfile(SCANNET_EVAL_SCENES):
        # Default for `--dataset scannet`: the 108 ScanNet scenes the benchmarks
        # evaluate on, which is all a caching run for evaluation needs.
        with open(SCANNET_EVAL_SCENES) as f:
            scenes = natsorted(line.strip() for line in f if line.strip())
        print(f"{len(scenes)} scenes from {SCANNET_EVAL_SCENES}")
    else:
        scenes = discover_scenes(args.data_root, args.dataset)
        print(
            f"Auto-discovered {len(scenes)} scenes for dataset '{args.dataset}' under {args.data_root}"
        )

    if not scenes:
        raise RuntimeError(
            f"No scenes found for dataset '{args.dataset}' under {args.data_root}"
        )

    if args.num_gpus == 1:
        gpu_worker(args.gpu_id, scenes, args)
        return

    # Contiguous chunks, with the remainder going to the last worker.
    per_gpu = len(scenes) // args.num_gpus
    processes = []
    for gpu_id in range(args.num_gpus):
        start = gpu_id * per_gpu
        end = len(scenes) if gpu_id == args.num_gpus - 1 else start + per_gpu
        print(f"gpu{gpu_id}: {end - start} scenes")
        process = mp.Process(target=gpu_worker, args=(gpu_id, scenes[start:end], args))
        process.start()
        processes.append(process)

    for process in processes:
        process.join()
    failed_workers = [process.pid for process in processes if process.exitcode != 0]
    if failed_workers:
        raise RuntimeError(f"feature extraction workers failed: {failed_workers}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
