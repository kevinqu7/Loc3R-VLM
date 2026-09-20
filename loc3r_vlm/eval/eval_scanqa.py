import json
import os
import re
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

QUESTION_TYPES = ["Place", "Number", "Color", "Object nature", "Object", "Other"]


def clean_answer(data):
    """Normalization from SQA3D."""
    data = data.lower()
    data = re.sub(r"[ ]+$", "", data)
    data = re.sub(r"^[ ]+", "", data)
    data = re.sub(r" {2,}", " ", data)

    data = re.sub(r"\.[ ]{2,}", ". ", data)
    data = re.sub(r"[^a-zA-Z0-9,'\s\-:]+", "", data)
    data = re.sub(r"ç", "c", data)
    data = re.sub(r"’", "'", data)
    data = re.sub(r"\bletf\b", "left", data)
    data = re.sub(r"\blet\b", "left", data)
    data = re.sub(r"\btehre\b", "there", data)
    data = re.sub(r"\brigth\b", "right", data)
    data = re.sub(r"\brght\b", "right", data)
    data = re.sub(r"\bbehine\b", "behind", data)
    data = re.sub(r"\btv\b", "TV", data)
    data = re.sub(r"\bchai\b", "chair", data)
    data = re.sub(r"\bwasing\b", "washing", data)
    data = re.sub(r"\bwaslked\b", "walked", data)
    data = re.sub(r"\boclock\b", "o'clock", data)
    data = re.sub(r"\bo'[ ]+clock\b", "o'clock", data)

    # digit to word, only for answers
    data = re.sub(r"\b0\b", "zero", data)
    data = re.sub(r"\bnone\b", "zero", data)
    for digit, word in [
        ("1", "one"),
        ("2", "two"),
        ("3", "three"),
        ("4", "four"),
        ("5", "five"),
        ("6", "six"),
        ("7", "seven"),
        ("8", "eight"),
        ("9", "nine"),
        ("10", "ten"),
        ("11", "eleven"),
        ("12", "twelve"),
        ("13", "thirteen"),
        ("14", "fourteen"),
        ("15", "fifteen"),
        ("16", "sixteen"),
        ("17", "seventeen"),
        ("18", "eighteen"),
        ("19", "nineteen"),
        ("20", "twenty"),
        ("23", "twenty-three"),
    ]:
        data = re.sub(r"\b" + digit + r"\b", word, data)

    # strip trailing indices (no1, mat2) and leading articles
    data = re.sub(r"\b([a-zA-Z]+)([0-9])\b", r"\g<1>", data)
    data = re.sub(r"\ba\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\ban\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bthe\b ([a-zA-Z]+)", r"\g<1>", data)

    data = re.sub(r"\bbackwards\b", "backward", data)

    return data


def evals_json(gold_data, preds):
    score_list = ["Top1 (EM)", "Top1 Refined (EM-R)"]
    score = {s: [] for s in score_list}
    results_list = {}

    for ins in gold_data:
        question_id = ins["question_id"]
        pred = preds[question_id]

        answer = clean_answer(pred["prediction"])
        ref_answers = [clean_answer(ref_answer) for ref_answer in ins["answers"]]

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

        score["Top1 (EM)"].append(em1)
        score["Top1 Refined (EM-R)"].append(emr1)

        results_list[question_id] = {
            "scene_id": ins["scene_id"],
            "question": ins["question"],
            "prediction": pred["prediction"],
            "answers": ref_answers,
            "EM1 score": em1,
            "EM-R1 score": emr1,
        }

    return {k: np.mean(v) * 100 for k, v in score.items()}, results_list


def eval_pycoco(gold_data, preds):
    scorers = [
        (Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
    ]

    tokenizer = PTBTokenizer()
    gts = {
        ins["question_id"]: [{"caption": clean_answer(ans)} for ans in ins["answers"]]
        for ins in gold_data
    }
    res = {
        qid: [{"caption": clean_answer(value["prediction"])}]
        for qid, value in preds.items()
    }

    gts = tokenizer.tokenize(gts)
    res = tokenizer.tokenize(res)

    per_question_scores = {qid: {} for qid in gts}
    rlt = {}

    for scorer, method in scorers:
        print(f"Computing {scorer.method()} score...")
        score, scores = scorer.compute_score(gts, res)
        if isinstance(method, list):  # BLEU returns one score per n-gram order
            for sc, scs, m in zip(score, scores, method):
                rlt[m] = sc * 100
                for qid, q_score in zip(gts.keys(), scs):
                    per_question_scores[qid][m] = q_score * 100
        else:
            rlt[method] = score * 100
            for qid, q_score in zip(gts.keys(), scores):
                per_question_scores[qid][method] = q_score * 100

    return rlt, per_question_scores


def question_type(question):
    """Buckets follow the ScanQA paper's per-type breakdown."""
    if "Where" in question:
        return "Place"
    if "How many" in question:
        return "Number"
    if "What color" in question or "What is the color" in question:
        return "Color"
    if "What shape" in question or "What type" in question or "What kind" in question:
        return "Object nature"
    if "What is" in question:
        return "Object"
    return "Other"


def eval_by_question_type(ds, preds):
    preds_by_type = {k: {} for k in QUESTION_TYPES}
    golds_by_type = {k: [] for k in QUESTION_TYPES}
    for gold in ds:
        qtype = question_type(gold["question"])
        preds_by_type[qtype][gold["question_id"]] = preds[gold["question_id"]]
        golds_by_type[qtype].append(gold)

    scores = {}
    for qtype in QUESTION_TYPES:
        score, _ = evals_json(golds_by_type[qtype], preds_by_type[qtype])
        pycoco_score, _ = eval_pycoco(golds_by_type[qtype], preds_by_type[qtype])
        score.update(pycoco_score)
        scores[f"val.{qtype}"] = score
    return scores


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
        default="data/evaluation/scanqa/scanqa_val.json",
        help="Json file containing the ground truth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to write the metric json (default: alongside the predictions)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="also write a per-question-type breakdown",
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

    preds = {pred["question_id"]: {"prediction": pred["answer"]} for pred in preds_raw}
    ds = [item for item in ds_raw if item["question_id"] in preds]
    print(f"Loaded {len(ds)} GT")
    print(f"Loaded {len(preds)} predictions")

    if args.detailed:
        scores = eval_by_question_type(ds, preds)
        print(f"Scores per question type: {scores}")
        if pred_json_filename.endswith("_predictions.json"):
            detailed_filename = (
                pred_json_filename[: -len("_predictions.json")]
                + "_metrics_detailed.json"
            )
        elif pred_json_filename.endswith(".json"):
            detailed_filename = (
                pred_json_filename[: -len(".json")] + "_metrics_detailed.json"
            )
        else:
            detailed_filename = pred_json_filename + "_metrics_detailed.json"
        detailed_path = os.path.join(output_dir, detailed_filename)
        with open(detailed_path, "w") as f:
            json.dump(scores, f, indent=4, sort_keys=True)
        print()

    score, results_list_json = evals_json(ds, preds)
    pycoco_score, per_question_scores = eval_pycoco(ds, preds)

    for qid, metrics in per_question_scores.items():
        results_list_json[qid].update(metrics)

    final_output = {
        "aggregated_scores": {**score, **pycoco_score},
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
    with open(metric_path, "w") as f:
        json.dump(final_output, f, indent=4, sort_keys=True)

    print("\nEvaluation completed. Results saved to:", metric_path)


if __name__ == "__main__":
    main()
