#!/usr/bin/env python3
"""Convert official MSQA ScanNet annotations into the released Loc3R-VLM files."""

import argparse
import json
import re
from pathlib import Path


TRAIN_FILENAME = "msqa_scannet_train.json"
TEST_FILENAME = "msqa_scannet_test.json"
DEFAULT_OUTPUTS = {
    TRAIN_FILENAME: "data/training/msqa_scannet_train.json",
    TEST_FILENAME: "data/evaluation/msqa/msqa_scannet_test_textonly.json",
}
REQUIRED_FIELDS = {
    "answers",
    "location",
    "orientation",
    "question",
    "question_id",
    "scan_id",
    "situation",
}
OBJECT_TOKEN = re.compile(r"<(.*?)>")


def replace_object_tokens(text):
    """Replace an MSQA image token such as ``<chair-3-IMG>`` with ``chair``."""
    return OBJECT_TOKEN.sub(lambda match: match.group(1).split("-")[0], text)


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


def convert_evaluation_annotations(annotations):
    converted = []
    for source_item in annotations:
        item = source_item.copy()
        item["question"] = replace_object_tokens(item["question"])
        item["situation"] = replace_object_tokens(item["situation"])
        converted.append(item)
    return converted


def convert_training_annotations(annotations, target_converter):
    converted = []
    seen_question_answers = set()

    for index, source_item in enumerate(annotations):
        question = replace_object_tokens(source_item["question"])
        situation = replace_object_tokens(source_item["situation"])

        for answer in source_item["answers"]:
            question_answer = (question.strip(), answer.strip())
            if question_answer in seen_question_answers:
                continue
            seen_question_answers.add(question_answer)

            target_item = target_converter(source_item, index)
            converted.append(
                {
                    "id": "tbd",
                    "benchmark": "msr3d",
                    "video": f"scannet/{source_item['scan_id']}",
                    "question_id": source_item["question_id"],
                    "situation": situation,
                    "situation_bev_4d": target_item["situation_bev_4d"],
                    "conversations": [
                        {"from": "human", "value": f"<image>\n{question}"},
                        {"from": "gpt", "value": answer},
                    ],
                }
            )

    return converted


def load_target_converter(data_root):
    if __package__:
        from .convert_situation_targets import convert_msr3d
    else:
        from convert_situation_targets import convert_msr3d

    return lambda item, index: convert_msr3d(item, data_root, index)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        required=True,
        help=(f"path to the official {TRAIN_FILENAME} or {TEST_FILENAME} file"),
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
    if input_file.name not in DEFAULT_OUTPUTS:
        expected = " or ".join(DEFAULT_OUTPUTS)
        raise ValueError(
            f"Expected the official filename {expected}, got {input_file.name}"
        )

    annotations = load_annotations(input_file)
    if input_file.name == TRAIN_FILENAME:
        converted = convert_training_annotations(
            annotations, load_target_converter(args.data_root)
        )
    else:
        converted = convert_evaluation_annotations(annotations)

    output_file = Path(args.output_file or DEFAULT_OUTPUTS[input_file.name])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as destination:
        json.dump(converted, destination, indent=2)

    print(f"Wrote {len(converted)} items to {output_file}")


if __name__ == "__main__":
    main()
