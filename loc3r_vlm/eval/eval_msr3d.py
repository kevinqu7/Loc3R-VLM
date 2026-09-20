import argparse
import json
import os

from loc3r_vlm.eval.msr3d_evaluator import MSQAEvaluator

_HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infer", type=str, required=True, help="Path of raw inference results (json)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-2024-08-06",
        help="OpenAI GPT model used as the judge",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print every question, answer and reference as it is scored",
    )
    if args.infer.endswith("_predictions.json"):
        base_name = args.infer[: -len("_predictions.json")]
    elif args.infer.endswith(".json"):
        base_name = args.infer[: -len(".json")]
    else:
        base_name = args.infer
    output_file = base_name + "_metrics.json"

    print(f"Start evaluating: {args.infer}")
    if os.path.exists(output_file):
        print(f"{output_file} already exists")
        return

    evaluator = MSQAEvaluator(
        {
            "result_file": args.infer,
            "gpt_score_flag": True,
            "gpt_model": args.model,
            "gpt_score_prompt_path": os.path.join(_HERE, "gpt_judge_prompt.json"),
            "verbose": args.verbose,
        }
    )
    eval_results = evaluator.eval_metrics()

    with open(output_file, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"Eval results saved to: {output_file}")


if __name__ == "__main__":
    main()
