#!/usr/bin/env python3
"""Convert official ScanQA annotations into the released Loc3R-VLM files."""

import argparse
import json
import shutil
from pathlib import Path


TRAIN_FILENAME = "ScanQA_v1.0_train.json"
VAL_FILENAME = "ScanQA_v1.0_val.json"
REQUIRED_FIELDS = {"answers", "question", "question_id", "scene_id"}


def load_annotations(path):
    with path.open(encoding="utf-8") as source:
        annotations = json.load(source)
    if not isinstance(annotations, list):
        raise ValueError(f"Expected a JSON list in {path}")
    for index, item in enumerate(annotations):
        if not isinstance(item, dict):
            raise ValueError(f"Expected an object at {path}[{index}]")
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(
                f"Missing fields at {path}[{index}]: {', '.join(sorted(missing))}"
            )
        if not isinstance(item["answers"], list):
            raise ValueError(f"Expected an answers list at {path}[{index}]")
    return annotations


def convert_training_annotations(annotations):
    converted = []
    for item in annotations:
        for answer in item["answers"]:
            converted.append(
                {
                    "id": "tbd",
                    "question_id": item["question_id"],
                    "benchmark": "scanqa",
                    "video": f"scannet/{item['scene_id']}",
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"<image>\n{item['question']}",
                        },
                        {"from": "gpt", "value": answer},
                    ],
                }
            )
    return converted


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        required=True,
        help=(
            f"directory containing the official {TRAIN_FILENAME} and "
            f"{VAL_FILENAME} files"
        ),
    )
    parser.add_argument(
        "--training-output",
        default="data/training/scanqa_train.json",
        help="training output path (default: %(default)s)",
    )
    parser.add_argument(
        "--evaluation-output",
        default="data/evaluation/scanqa/scanqa_val.json",
        help="validation output path (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    train_input = input_dir / TRAIN_FILENAME
    val_input = input_dir / VAL_FILENAME
    training_output = Path(args.training_output)
    evaluation_output = Path(args.evaluation_output)

    train_annotations = load_annotations(train_input)
    val_annotations = load_annotations(val_input)
    converted = convert_training_annotations(train_annotations)

    training_output.parent.mkdir(parents=True, exist_ok=True)
    with training_output.open("w", encoding="utf-8") as destination:
        json.dump(converted, destination, indent=2)

    evaluation_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(val_input, evaluation_output)

    print(f"Wrote {len(converted)} training items to {training_output}")
    print(f"Copied {len(val_annotations)} validation items to {evaluation_output}")


if __name__ == "__main__":
    main()
