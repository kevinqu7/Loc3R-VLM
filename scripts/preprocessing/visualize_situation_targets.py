#!/usr/bin/env python3
"""Visualize one converted situation target on its ScanNet mesh."""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_situation_targets import load_scene_center, resolve_scene
from loc3r_vlm.eval.sqa3d_utils import visualize_situation


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", help="converted annotation JSON")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--position-field",
        choices=["position", "situation_world_7d"],
        default="situation_world_7d",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.annotations, encoding="utf-8") as source:
        raw = json.load(source)
    items = raw["annotations"] if isinstance(raw, dict) else raw
    item = items[args.index]

    scene_id = item.get("scene_id", item.get("scan_id"))
    scene_dir = resolve_scene(args.data_root, scene_id)
    world_pose = np.asarray(item[args.position_field], dtype=float).copy()
    if args.position_field == "position":
        world_pose[:3] += load_scene_center(scene_dir)

    title = " | ".join(
        text for text in (item.get("situation"), item.get("question")) if text
    )

    print(f"Scene: {scene_id}")
    print(f"World pose: {world_pose.tolist()}")
    visualize_situation(
        scene_id=scene_id,
        data_root=args.data_root,
        gt_pose_7d=world_pose,
        title=title,
    )


if __name__ == "__main__":
    main()
