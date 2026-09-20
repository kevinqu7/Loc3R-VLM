import argparse
import json
import logging
import os

import numpy as np
from tqdm import tqdm

from loc3r_vlm.eval.beacon3d_utils import (
    answer_match,
    call_openai_api,
    clean_answer,
    extract_number,
    is_binary_question,
)

_HERE = os.path.dirname(os.path.abspath(__file__))

KNOWLEDGE_TYPES = [
    "class",
    "appearance",
    "geometry",
    "spatial",
    "existence",
    "functionality",
]


class LLMEvaluator:
    def __init__(self, model, prompt_path, verbose=False):
        self.model = model
        with open(prompt_path) as f:
            self.messages = json.load(f)
        self.verbose = verbose

    def score(self, question, answer, gt):
        messages = self.messages.copy()
        user_prompt = "\n".join(
            [f"Question: {question}", f"Answer: {answer}", f"Ground Truth: {gt}"]
        )
        messages.append({"role": "user", "content": user_prompt})
        response = call_openai_api(messages=messages, model=self.model)
        score = extract_number(response)
        if self.verbose:
            print(user_prompt, score)
        return score


def extract_pred(data_dict):
    """Our inference scripts always write an `answer` key; adapt if yours differ."""
    return data_dict["answer"]


def build_results_mapping(data, infer_results, evaluator):
    infer_results_mapping = {}
    for item1, item2 in tqdm(list(zip(data, infer_results))):
        scene_id = item1["scene_id"]
        question = item1["question"]
        gt = item1["answers"]
        pred = extract_pred(item2)

        if not isinstance(pred, str):
            pred = pred[0]
        pred = clean_answer(pred)
        gt = [clean_answer(_gt) for _gt in gt]
        em, em_r = answer_match(pred, gt)
        if em:
            score = 5
        elif is_binary_question(gt) and em_r:
            score = 5
        else:
            score = evaluator.score(question, pred, gt)

        if scene_id not in infer_results_mapping:
            infer_results_mapping[scene_id] = {}

        tag, extra = item1["question_id"].split("_")[-2:]
        infer_results_mapping[scene_id][question.lower()] = (
            pred,
            em,
            em_r,
            score,
            tag,
            int(extra),
        )

    return infer_results_mapping


def process_to_metadata(metadata, infer_results_mapping):
    output = []
    for scene_id, v0 in metadata.items():
        for obj_class, v1 in v0.items():
            for obj_id, v2 in v1.items():
                for item in v2["qa"]:
                    q = item["question"].lower()
                    tag = item["tag"]
                    extra = int(item["extra_knowledge"])
                    assert (
                        tag == infer_results_mapping[scene_id][q][4]
                        and extra == infer_results_mapping[scene_id][q][5]
                    )
                    output.append(
                        {
                            "obj_id": f"{scene_id}-{obj_id}",
                            "question": q,
                            "tag": tag,
                            "extra_knowledge": extra,
                            "answer_gt": item["answer"],
                            "answer_pred": infer_results_mapping[scene_id][q][0],
                            "em": infer_results_mapping[scene_id][q][1],
                            "em_r": infer_results_mapping[scene_id][q][2],
                            "score": infer_results_mapping[scene_id][q][3],
                        }
                    )
    return output


def eval_score(processed_qa: list):
    """Case, object and per-tag scores. An object counts only if all three of its
    questions score at least 4."""
    print("Scores:")
    total = len(processed_qa)
    case_scores = [item["score"] for item in processed_qa]
    case_metrics = (np.mean(case_scores) - 1) / 4 * 100
    print(f"case: {case_metrics:.2f}")

    obj_scores = [case_scores[i : i + 3] for i in range(0, total, 3)]
    obj_metrics = (
        np.mean([all(score >= 4 for score in obj_score) for obj_score in obj_scores])
        * 100
    )
    print(f"object: {obj_metrics:.2f}\n")

    tag_metrics = {}
    for item in processed_qa:
        tag_metrics.setdefault(item["tag"].lower(), []).append(item["score"])

    by_tag = {}
    for k in KNOWLEDGE_TYPES:
        if k in tag_metrics:
            tag_score = (np.mean(tag_metrics[k]) - 1) / 4 * 100
            print(f"{k}: {tag_score:.2f}")
            by_tag[k] = round(tag_score, 2)

    return {
        "case": round(case_metrics, 2),
        "object": round(obj_metrics, 2),
        "by_tag": by_tag,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infer", type=str, help="Path of raw inference results (json)"
    )
    parser.add_argument(
        "--domain", type=str, help="scannet | 3rscan | multiscan", default=None
    )
    parser.add_argument(
        "--output", type=str, help="Path of processed scores (json)", default=None
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path of test data (json)",
        default="data/evaluation/beacon3d/beacon3d_scannet_qa.json",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        help="Path of metadata (json)",
        default="data/evaluation/beacon3d/beacon3d_metadata_scannet_qa.json",
    )
    parser.add_argument(
        "--model", type=str, help="OpenAI GPT model", default="gpt-4o-2024-08-06"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Path of system prompt",
        default=os.path.join(_HERE, "gpt_judge_prompt.json"),
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.infer.endswith("_predictions.json"):
        base_name = args.infer[: -len("_predictions.json")]
    elif args.infer.endswith(".json"):
        base_name = args.infer[: -len(".json")]
    else:
        base_name = args.infer
    output_file = args.output or (base_name + "_metrics.json")

    print(f"Start evaluating: {args.infer}")
    if os.path.exists(output_file):
        print(f"{output_file} already exists")
        return

    if args.domain:
        domain = args.domain.lower()
        assert domain in ["scannet", "3rscan", "multiscan"]
        args.data = f"data/evaluation/beacon3d/{domain}_qa.json"
        args.metadata = f"data/evaluation/beacon3d/metadata_{domain}_qa.json"
    with open(args.data) as f:
        data = json.load(f)
    with open(args.metadata) as f:
        metadata = json.load(f)

    infer_scene_key = "scene_name" if "scene_name" in infer_results[0] else "scene_id"
    if data[0]["scene_id"] != infer_results[0][infer_scene_key]:
        print("Sort scene")
        data = sorted(data, key=lambda x: x["scene_id"])

    evaluator = LLMEvaluator(
        model=args.model, prompt_path=args.prompt, verbose=args.verbose
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # map scene and question to prediction, then re-organize according to metadata
    infer_results_mapping = build_results_mapping(data, infer_results, evaluator)
    processed_qa = process_to_metadata(metadata, infer_results_mapping)

    overall_em = np.mean([item["em"] for item in processed_qa]) * 100
    overall_em_r = np.mean([item["em_r"] for item in processed_qa]) * 100
    overall_gpt_score = (
        (np.mean([item["score"] for item in processed_qa]) - 1) / 4 * 100
    )
    print(
        f"Finish processing inference results: EM = {overall_em:.2f} | "
        f"EM-R = {overall_em_r:.2f} | GPT-Score = {overall_gpt_score:.2f}\n"
    )

    scores = eval_score(processed_qa)
    summary = {
        "GPT-Score": round(overall_gpt_score, 2),
        "EM": round(overall_em, 2),
        "EM-R": round(overall_em_r, 2),
        "Case-Score": scores["case"],
        "Object-Score": scores["object"],
        "By-Tag": scores["by_tag"],
    }

    with open(output_file, "w") as f:
        json.dump([summary, *processed_qa], f, indent=2)
    print(f"Scores saved to {output_file}")


if __name__ == "__main__":
    main()
