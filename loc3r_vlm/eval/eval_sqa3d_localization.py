import json
import os
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np

from loc3r_vlm.eval.sqa3d_utils import (
    aggregate_situation_scores,
    convert_sit_pred,
    score_situation,
    visualize_situation,
)


def eval_situation(gold_data, preds, data_root):
    per_question = {}
    for ins in gold_data:
        question_id = ins["question_id"]
        per_question[question_id] = score_situation(
            gt_pose_7d=np.array(ins["situation_world_7d"]),  # [x,y,z,qx,qy,qz,qw]
            scene_id=ins["scene_id"],
            preds_4d_cam0=[preds[question_id]],
            data_root=data_root,
        )
    return aggregate_situation_scores(per_question.values()), per_question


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
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="root holding scannet/scans/; pose/0.txt is used only to "
        "lift predictions into world coordinates for scoring",
    )
    parser.add_argument(
        "--visualize-question-id",
        default=None,
        help="optionally show the ground-truth and predicted pose for one question",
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

    preds = {pred["question_id"]: pred["situation_4d_pred"] for pred in preds_raw}
    ds = [item for item in ds_raw if item["question_id"] in preds]
    print(f"Loaded {len(ds)} GT")
    print(f"Loaded {len(preds)} predictions")

    aggregated_scores, per_question_scores = eval_situation(ds, preds, args.data_root)

    final_output = {
        "aggregated_scores": aggregated_scores,
        "per_question_scores": per_question_scores,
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

    if args.visualize_question_id is not None:
        item = next(
            (
                item
                for item in ds
                if str(item["question_id"]) == args.visualize_question_id
            ),
            None,
        )
        if item is None:
            raise ValueError(
                f"Question {args.visualize_question_id!r} is not present in both files"
            )
        question_id = item["question_id"]
        prediction = convert_sit_pred(
            np.array(preds[question_id]), item["scene_id"], args.data_root
        )
        answers = item.get("answers", [])
        if isinstance(answers, str):
            answers = [answers]
        title_parts = [
            "GT (green), prediction (blue)",
            f"Situation: {item['situation']}",
            f"Question: {item['question']}",
        ]
        if answers:
            title_parts.append(f"GT answers: {', '.join(map(str, answers))}")
        visualize_situation(
            scene_id=item["scene_id"],
            data_root=args.data_root,
            gt_pose_7d=item["situation_world_7d"],
            pred_poses_7d=[prediction],
            title=" | ".join(title_parts),
        )


if __name__ == "__main__":
    main()
