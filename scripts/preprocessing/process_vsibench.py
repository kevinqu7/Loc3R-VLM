#!/usr/bin/env python3
"""Convert VSI-Train-10k or VLM-3R annotations into Loc3R-VLM files."""

import argparse
import json
from pathlib import Path

from loc3r_vlm.situation_prompting import split_explicit_situation_question


SOURCE_DATASETS = {
    "scannet": "scannet",
    "scannetpp": "scannetpp",
    "scannetpp2": "scannetpp",
    "arkitscenes": "arkitscenes",
}
RELEASE_EXCLUDED_SCENES = {
    "scannet": {"scene0111_02"},
    "scannetpp": {
        "00dd871005",
        "0452249a1e",
        "08bbbdcc3d",
        "2ab7bea148",
        "c768a82cd0",
        "e35232b92f",
        "e3e0617f98",
        "f576071590",
    },
    "arkitscenes": {"42445636", "42897759"},
}
INPUT_FILES = {
    "vsi_train_10k.jsonl": "vsi",
    "merged_qa_scannet_train.json": "scannet_qa",
    "merged_qa_scannetpp_train.json": "scannetpp_qa",
    "merged_qa_route_plan_train.json": "routes",
}


def load_records(path):
    with path.open(encoding="utf-8") as source:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in source if line.strip()]
        records = json.load(source)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return records


def strip_prefix(text, prefix):
    if not text.startswith(prefix):
        raise ValueError(f"Expected question prefix {prefix!r}")
    return text[len(prefix) :].strip()


def extract_conditional_situation(question):
    split = split_explicit_situation_question(question)
    if split is None:
        return None, question
    situation, question = split
    return situation.rstrip(".") + ".", question


def make_item(dataset, scene_id, question, answer, situation=None):
    item = {
        "id": "tbd",
        "benchmark": "vsibench",
        "video": f"{dataset}/{scene_id}",
    }
    if situation is not None:
        item["situation"] = situation
    item["conversations"] = [
        {"from": "human", "value": f"<image>\n{question}"},
        {"from": "gpt", "value": answer},
    ]
    return item


def is_released_scene(dataset, scene_id):
    return scene_id not in RELEASE_EXCLUDED_SCENES[dataset]


def convert_vsi_records(records):
    converted = []
    for item in records:
        dataset = SOURCE_DATASETS[item["source"]]
        suffix = "_compressed.mp4" if dataset == "scannetpp" else "_128f.mp4"
        video_name = item["video"].rsplit("/", 1)[-1]
        if not video_name.endswith(suffix):
            raise ValueError(f"Unexpected VSI-Bench video path: {item['video']}")
        scene_id = video_name.removesuffix(suffix)
        if not is_released_scene(dataset, scene_id):
            continue

        question = strip_prefix(
            item["conversations"][0]["value"],
            "<image>These are frames of a video.",
        )
        situation, question = extract_conditional_situation(question)
        converted.append(
            make_item(
                dataset,
                scene_id,
                question,
                item["conversations"][-1]["value"],
                situation,
            )
        )
    return converted


def convert_vlm3r_qa_records(records, dataset):
    converted = []
    seen = set()
    for item in records:
        source_dataset = SOURCE_DATASETS[item["data_source"]]
        if source_dataset != dataset:
            raise ValueError(f"Expected {dataset} data, got {item['data_source']}")
        scene_id = item["scene_name"]
        if not is_released_scene(dataset, scene_id):
            continue

        question = strip_prefix(
            item["conversations"][0]["value"],
            "These are frames of a video.",
        )
        situation, question = extract_conditional_situation(question)
        answer = item["conversations"][-1]["value"]
        key = (question.strip(), answer.strip(), scene_id.strip(), situation)
        if key in seen:
            continue
        seen.add(key)
        converted.append(make_item(dataset, scene_id, question, answer, situation))
    return converted


def convert_vlm3r_route_records(records):
    converted = {dataset: [] for dataset in RELEASE_EXCLUDED_SCENES}
    for item in records:
        dataset = SOURCE_DATASETS[item["data_source"]]
        scene_id = item["scene_name"]
        if not is_released_scene(dataset, scene_id):
            continue

        prompt = strip_prefix(
            item["conversations"][0]["value"],
            "<image>\nThese are frames of a video.\n",
        )
        split = split_explicit_situation_question(prompt)
        if not prompt.startswith("You are a robot beginning") or split is None:
            raise ValueError(f"Unexpected route-planning prompt: {prompt}")
        situation, question = split
        converted[dataset].append(
            make_item(
                dataset,
                scene_id,
                question.strip(),
                item["conversations"][-1]["value"],
                situation.rstrip(".") + ".",
            )
        )
    return converted


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as destination:
        json.dump(records, destination, indent=2)
    print(f"Wrote {len(records)} items to {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        required=True,
        help="path to an official VSI-Train-10k or VLM-3R annotation file",
    )
    parser.add_argument(
        "--output-dir",
        default="data/training",
        help="output directory (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = Path(args.input_file)
    if input_file.name not in INPUT_FILES:
        expected = ", ".join(INPUT_FILES)
        raise ValueError(f"Expected one of {expected}, got {input_file.name}")

    records = load_records(input_file)
    output_dir = Path(args.output_dir)
    kind = INPUT_FILES[input_file.name]
    if kind == "vsi":
        outputs = {"vsibench10k_train.json": convert_vsi_records(records)}
    elif kind.endswith("_qa"):
        dataset = kind.removesuffix("_qa")
        outputs = {
            f"vlm3r_{dataset}_qa_train.json": convert_vlm3r_qa_records(records, dataset)
        }
    else:
        routes = convert_vlm3r_route_records(records)
        outputs = {
            f"vlm3r_{dataset}_routeplan_train.json": items
            for dataset, items in routes.items()
        }

    for filename, items in outputs.items():
        write_records(output_dir / filename, items)


if __name__ == "__main__":
    main()
