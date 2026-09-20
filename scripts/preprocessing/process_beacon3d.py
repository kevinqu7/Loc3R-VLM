#!/usr/bin/env python3
"""Validate and stage the official Beacon3D ScanNet evaluation annotations."""

import argparse
import json
import shutil
from pathlib import Path


FILES = {
    "scannet_qa.json": "beacon3d_scannet_qa.json",
    "metadata_scannet_qa.json": "beacon3d_metadata_scannet_qa.json",
}
REQUIRED_QA_FIELDS = {
    "answers",
    "object_ids",
    "object_names",
    "question",
    "question_id",
    "scene_id",
}


def validate_annotations(input_dir):
    qa_path = input_dir / "scannet_qa.json"
    metadata_path = input_dir / "metadata_scannet_qa.json"

    with qa_path.open(encoding="utf-8") as source:
        questions = json.load(source)
    if not isinstance(questions, list):
        raise ValueError(f"Expected a JSON list in {qa_path}")
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Expected an object at {qa_path}[{index}]")
        missing = REQUIRED_QA_FIELDS - item.keys()
        if missing:
            raise ValueError(
                f"Missing fields at {qa_path}[{index}]: {', '.join(sorted(missing))}"
            )

    with metadata_path.open(encoding="utf-8") as source:
        metadata = json.load(source)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in {metadata_path}")

    return len(questions), len(metadata)


def stage_annotations(input_dir, output_dir):
    question_count, scene_count = validate_annotations(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source_name, output_name in FILES.items():
        shutil.copyfile(input_dir / source_name, output_dir / output_name)
    return question_count, scene_count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        required=True,
        help=(
            "directory containing the official scannet_qa.json and "
            "metadata_scannet_qa.json files"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/evaluation/beacon3d",
        help="evaluation output directory (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    question_count, scene_count = stage_annotations(Path(args.input_dir), output_dir)
    print(
        f"Copied {question_count} questions and metadata for {scene_count} scenes "
        f"to {output_dir}"
    )


if __name__ == "__main__":
    main()
