import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from loc3r_vlm.constants import SITUATION_ORIENTATION_TOKEN, SITUATION_POS_TOKEN
from loc3r_vlm.eval.eval_utils import LlavaNext
from loc3r_vlm.eval.scene_data import load_frames, load_spatial_features
import transformers

import warnings

warnings.filterwarnings("ignore")

from tqdm import tqdm

PROMPT = (
    "Answer with a single word or phrase. {situation}"
    f"{SITUATION_POS_TOKEN}{SITUATION_ORIENTATION_TOKEN}"
    "{question}"
)
DEFAULT_PROMPT = "Answer with a single word or phrase. {situation}{question}"


def enable_full_determinism(seed: int):
    transformers.enable_full_determinism(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default="data/evaluation/sqa3d/sqa3d_test.json",
        help="path to the SQA3D dataset",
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
        help="num frames",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="gpt seed (default: 1234)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="model name (defaults to model path folder name)",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default="results",
        help="output directory (default: results)",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="output directory (default: results)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only process the first 5 questions",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit number of dataset samples to process",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="whether the model was lora finetuned",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="root directory holding the frame and spatial-feature trees (default: data)",
    )
    args = parser.parse_args()
    enable_full_determinism(args.seed)

    if args.model_name is None:
        args.model_name = args.model_path.lower().split("/")[-1]
    args.output_directory.mkdir(parents=True, exist_ok=True)

    # Get current date in YYYYMMDD format
    current_datetime = datetime.now().strftime("%Y%m%d_%H%M")

    # if no output path is provided, create a new one
    if args.output_path is None:
        # Pre-pend date and time to the output path
        args.output_path = args.output_directory / (
            f"{current_datetime}-{args.model_name}.json"
        )

    return args


def ask_question(
    model,
    question: str,
    situation: str,
    images: List,
    openai_max_tokens: int = 128,
    spatial_features=None,
    situation_modeling=False,
) -> Optional[str]:

    prompt = PROMPT if situation_modeling else DEFAULT_PROMPT
    output = model(
        input=prompt.format(situation=situation, question=question),
        frames=images,
        max_new_tokens=openai_max_tokens,
        spatial_features=spatial_features,
    )
    return output


def predict_situation(
    model,
    question: str,
    situation: str,
    images: List,
    spatial_features=None,
) -> Optional[str]:

    output = model.predict_situation(
        input=PROMPT.format(situation=situation, question=question),
        images=images,
        spatial_features=spatial_features,
    )

    return output


def main(args: argparse.Namespace):

    # load dataset
    dataset = json.load(args.dataset.open("r"))
    if args.dry_run:
        dataset = dataset[:5]
    elif args.limit is not None:
        dataset = dataset[: args.limit]

    print("found {:,} questions".format(len(dataset)))

    # load results
    results = []

    if args.output_path.exists():
        results = json.load(args.output_path.open())
        print("found {:,} existing results".format(len(results)))
        completed = [item["question_id"] for item in results]
    else:
        completed = []

    if len(dataset) == len(completed):
        print("nothing left to do")
        return

    llava_model = LlavaNext(
        pretrained=args.model_path,
        conv_template="qwen_1_5",
    )

    if getattr(llava_model.config, "situation_modeling", False):
        print("Model has situation head and will predict situation!")
        situation_modeling = True
    else:
        print("No situation head!")
        situation_modeling = False

    for item in tqdm(dataset):
        situation = item["situation"]
        question = item["question"]
        gt = item["answers"]

        # skip completed questions
        question_id = item["question_id"]
        if question_id in completed:
            continue  # skip existing

        scene_id = item["scene_id"]
        frames = load_frames(args.data_root, scene_id, args.num_frames)
        spatial_features = load_spatial_features(
            args.data_root, scene_id, args.num_frames
        )

        results_dic = {}

        if situation_modeling:
            output_dic = predict_situation(
                model=llava_model,
                question=question,
                situation=situation,
                images=frames,
                spatial_features=spatial_features,
            )

            situation_4d_pred = output_dic["situation"]

            results_dic.update(
                {
                    "situation_4d_pred": situation_4d_pred,
                    "soft_cs": output_dic.get("soft_cs", None),
                }
            )

        # generate answer
        answer = ask_question(
            model=llava_model,
            question=question,
            situation=situation,
            images=frames,
            openai_max_tokens=128,
            spatial_features=spatial_features,
            situation_modeling=situation_modeling,
        )

        results_dic.update(
            {
                "situation": situation,
                "question": question,
                "answer": answer,
                "gt": gt,
                "question_id": question_id,
            }
        )

        results.append(results_dic)
        json.dump(results, args.output_path.open("w"), indent=2)

    # save at end (redundant)
    json.dump(results, args.output_path.open("w"), indent=2)
    print("saving {:,} answers".format(len(results)))


if __name__ == "__main__":
    main(parse_args())
