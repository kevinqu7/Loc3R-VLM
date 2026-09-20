import json
import os
import re
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np

NUM_TO_WORD = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}


def clean_answer(data):
    data = data.lower()
    for num, word in NUM_TO_WORD.items():
        data = re.sub(r"\b" + num + r"\b", word, data)
    return data


def evals_json(gold_data, preds):
    """Only the prediction is normalized; the SQA3D references already are."""
    score_list = ["Top1 (EM)", "Top1 Refined (EM-R)"]
    overall_scores = {s: [] for s in score_list}
    results_list = {}

    for ins in gold_data:
        question_id = ins["question_id"]
        ref_answers = ins["answers"]
        pred = preds[question_id]

        answer = clean_answer(pred["prediction"])

        if answer in ref_answers:
            em1, emr1 = 1, 1
        else:
            em1, emr1 = 0, 0
            for gt in ref_answers:
                if "".join(answer.split()) in "".join(gt.split()) or "".join(
                    gt.split()
                ) in "".join(answer.split()):
                    emr1 = 1
                    break

        overall_scores["Top1 (EM)"].append(em1)
        overall_scores["Top1 Refined (EM-R)"].append(emr1)

        results_list[question_id] = {
            "scene_id": ins["scene_id"],
            "situation": ins["situation"],
            "question": ins["question"],
            "prediction": answer,
            "GT": ref_answers,
            "EM1 score": em1,
            "EM-R1 score": emr1,
        }

    overall = {k: round(np.mean(v) * 100, 1) for k, v in overall_scores.items()}
    return overall, results_list


def main():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--pred_json_path",
        type=str,
        required=True,
        help="Json file containing the predictions",
    )
    parser.add_argument(
        "--gt_json_path",
        type=str,
        default="data/evaluation/sqa3d/sqa3d_test.json",
        help="Json file containing the ground truth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to write the metric json (default: alongside the predictions)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.dirname(
        os.path.abspath(args.pred_json_path)
    )
    pred_json_filename = os.path.basename(args.pred_json_path)

    with open(args.gt_json_path, "r") as f:
        ds_raw = json.load(f)
    with open(args.pred_json_path, "r") as f:
        preds_raw = json.load(f)
    print(f"Prediction Path: {args.pred_json_path}")

    preds = {pred["question_id"]: {"prediction": pred["answer"]} for pred in preds_raw}
    ds = [item for item in ds_raw if item["question_id"] in preds]
    print(f"Loaded {len(ds)} GT")
    print(f"Loaded {len(preds)} predictions")

    overall_score, results_list_json = evals_json(ds, preds)

    final_output = {
        "aggregated_scores": overall_score,
        "per_question_scores": results_list_json,
    }

    if pred_json_filename.endswith("_predictions.json"):
        metric_filename = (
            pred_json_filename[: -len("_predictions.json")] + "_metrics.json"
        )
    elif pred_json_filename.endswith(".json"):
        metric_filename = pred_json_filename[: -len(".json")] + "_metrics.json"
    else:
        metric_filename = pred_json_filename + "_metrics.json"
    metric_path = os.path.join(output_dir, metric_filename)
    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False, sort_keys=True)

    print("\nEvaluation completed. Results saved to:", metric_path)


if __name__ == "__main__":
    main()
