import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import transformers
from tqdm import tqdm

from loc3r_vlm.constants import SITUATION_ORIENTATION_TOKEN, SITUATION_POS_TOKEN
from loc3r_vlm.eval.eval_utils import LlavaNext
from loc3r_vlm.eval.scene_data import load_frames, load_spatial_features

warnings.filterwarnings("ignore")

PROMPT = f"{{situation}}{SITUATION_POS_TOKEN}{SITUATION_ORIENTATION_TOKEN}{{question}}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default="data/evaluation/msqa/msqa_scannet_test_textonly.json",
        help="path to the MSQA/MSR3D dataset",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="path to weights in huggingface format",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=32,
        help="number of frames sampled uniformly from each scene",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="seed for transformers.enable_full_determinism",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="model name (defaults to the model path folder name)",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default="results",
        help="directory the output json is written to",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="output json path (default: <output-directory>/<timestamp>-<model-name>.json)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="root holding scannet/scans/ and spatial_features/",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit number of dataset samples to process",
    )

    args = parser.parse_args()
    transformers.enable_full_determinism(args.seed)

    if args.model_name is None:
        args.model_name = args.model_path.lower().split("/")[-1]
    args.output_directory.mkdir(parents=True, exist_ok=True)

    if args.output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        args.output_path = args.output_directory / f"{timestamp}-{args.model_name}.json"

    return args


def ask_question(
    model, question: str, situation: str, frames, spatial_features=None
) -> str:
    return model(
        input=PROMPT.format(situation=situation, question=question),
        frames=frames,
        max_new_tokens=128,
        spatial_features=spatial_features,
    )


def main(args: argparse.Namespace):
    dataset = json.load(args.dataset.open("r"))
    if args.limit is not None:
        dataset = dataset[: args.limit]
    print("found {:,} questions".format(len(dataset)))

    results = []
    completed = set()
    if args.output_path.exists():
        results = json.load(args.output_path.open())
        completed = {item["question_id"] for item in results}
        print("found {:,} existing results".format(len(completed)))

    if len(dataset) == len(completed):
        print("nothing left to do")
        return

    llava_model = LlavaNext(
        pretrained=args.model_path,
        conv_template="qwen_1_5",
    )

    for item in tqdm(dataset):
        if item["question_id"] in completed:
            continue

        scene_id = item["scan_id"]
        frames = load_frames(args.data_root, scene_id, args.num_frames)

        spatial_features = load_spatial_features(
            args.data_root, scene_id, args.num_frames
        )

        answer = ask_question(
            model=llava_model,
            question=item["question"],
            situation=item["situation"],
            frames=frames,
            spatial_features=spatial_features,
        )

        results.append(
            {
                "situation": item["situation"],
                "question": item["question"],
                "answer": answer,
                "gt": item["answers"][0],
                "question_id": item["question_id"],
                "type": item["type"],
            }
        )
        json.dump(results, args.output_path.open("w"), indent=2)

    json.dump(results, args.output_path.open("w"), indent=2)
    print("saving {:,} answers".format(len(results)))


if __name__ == "__main__":
    main(parse_args())
