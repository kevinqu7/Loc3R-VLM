#!/usr/bin/env python3
"""Convert official SQA3D annotations into the released Loc3R-VLM files."""

import argparse
import json
from pathlib import Path


SPLITS = {
    "SQA_train.json": ("train", "data/training/sqa3d_train.json"),
    "SQA_test.json": ("test", "data/evaluation/sqa3d/sqa3d_test.json"),
}
TRAIN_QUESTIONS_FILENAME = "v1_balanced_questions_train_scannetv2.json"
REQUIRED_FIELDS = {
    "answers",
    "position",
    "question",
    "question_id",
    "scene_id",
    "situation",
}


def load_records(path):
    with path.open(encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Expected an object at {path}[{index}]")
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(
                f"Missing fields at {path}[{index}]: {', '.join(sorted(missing))}"
            )
    return records


def load_questions(path):
    with path.open(encoding="utf-8") as source:
        document = json.load(source)
    if not isinstance(document, dict) or not isinstance(
        document.get("questions"), list
    ):
        raise ValueError(f"Expected a 'questions' list in {path}")
    return document["questions"]


def add_alternative_situations(records, questions):
    questions_by_id = {item["question_id"]: item for item in questions}
    if len(questions_by_id) != len(questions):
        raise ValueError("SQA3D questions contain duplicate question IDs")
    converted = []
    for source_item in records:
        question_id = source_item["question_id"]
        if question_id not in questions_by_id:
            raise ValueError(f"Missing official SQA3D question {question_id}")
        question = questions_by_id.pop(question_id)
        for field in ("question", "situation", "scene_id"):
            if source_item[field] != question[field]:
                raise ValueError(f"{field} mismatch for SQA3D question {question_id}")
        item = source_item.copy()
        item["alternative_situation"] = question["alternative_situation"]
        converted.append(item)
    if questions_by_id:
        raise ValueError(
            "Official SQA3D questions contain IDs absent from SQA_train.json"
        )
    return converted


def convert_training_records(records, target_converter):
    converted = []
    for index, item in enumerate(records):
        target_item = target_converter(item, index)
        situations = [item["situation"], *item["alternative_situation"]]
        for situation in situations:
            for answer in item["answers"]:
                converted.append(
                    {
                        "id": "tbd",
                        "benchmark": "sqa3d",
                        "question_id": item["question_id"],
                        "video": f"scannet/{item['scene_id']}",
                        "position": target_item["position"],
                        "situation": situation,
                        "situation_bev_4d": target_item["situation_bev_4d"],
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


def convert_evaluation_records(records, target_converter):
    converted = []
    for index, item in enumerate(records):
        target_item = target_converter(item, index)
        converted.append(
            {
                "answers": item["answers"],
                "question": item["question"],
                "situation": item["situation"],
                "question_id": item["question_id"],
                "scene_id": item["scene_id"],
                "position": target_item["position"],
                "situation_bev_4d": target_item["situation_bev_4d"],
                "situation_world_7d": target_item["situation_world_7d"],
            }
        )
    return converted


def detect_split(input_file):
    if input_file.name not in SPLITS:
        expected = " or ".join(SPLITS)
        raise ValueError(
            f"Expected the official filename {expected}, got {input_file.name}"
        )
    return SPLITS[input_file.name][0]


def load_target_converter(data_root):
    if __package__:
        from .convert_situation_targets import convert_sqa3d
    else:
        from convert_situation_targets import convert_sqa3d

    return lambda item, index: convert_sqa3d(item, data_root, index)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        required=True,
        help="path to the official SQA_train.json or SQA_test.json file",
    )
    parser.add_argument(
        "--questions-file",
        help=(f"path to {TRAIN_QUESTIONS_FILENAME}; required for training"),
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="root containing ScanNet scenes (default: %(default)s)",
    )
    parser.add_argument(
        "--output-file",
        help="output path (default: the released path for the detected split)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = Path(args.input_file)
    split = detect_split(input_file)
    records = load_records(input_file)
    if split == "train":
        if not args.questions_file:
            raise ValueError(f"--questions-file is required with {input_file.name}")
        questions_file = Path(args.questions_file)
        if questions_file.name != TRAIN_QUESTIONS_FILENAME:
            raise ValueError(
                f"Expected {TRAIN_QUESTIONS_FILENAME}, got {questions_file.name}"
            )
        records = add_alternative_situations(records, load_questions(questions_file))
    target_converter = load_target_converter(args.data_root)
    if split == "train":
        converted = convert_training_records(records, target_converter)
    else:
        converted = convert_evaluation_records(records, target_converter)

    output_file = Path(args.output_file or SPLITS[input_file.name][1])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as destination:
        json.dump(converted, destination, indent=2)
    print(f"Wrote {len(converted)} {split} items to {output_file}")


if __name__ == "__main__":
    main()
