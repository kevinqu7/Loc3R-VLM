import re
from types import SimpleNamespace

from tqdm import tqdm

from loc3r_vlm.eval.msr3d_utils import (
    EM_Evaluator,
    answer_match,
    clean_answer,
    execute_chat,
    is_binary_question,
    load_json,
)

# a question's `type` is matched against these as a substring, so one sample can
# land in more than one bucket -- as upstream does
QA_TYPES = [
    "counting",
    "existence",
    "attribute",
    "spatial relationship",
    "navigation",
    "refer",
    "affordance",
    "description",
    "room type",
]

# the buckets actually reported, each merging one or more of the types above
MERGED_QA_TYPES = {
    "counting": ["counting"],
    "existence": ["existence"],
    "attribute_description": ["attribute", "description"],
    "spatial_refer": ["spatial relationship", "refer"],
    "navigation": ["navigation"],
    "others": ["affordance", "room type"],
}

METRIC_NAMES = {"em1": "EM-R", "gpt_score": "GPT-Score"}


def extract_number(text):
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else None


class MSQAEvaluator:
    """Scores a prediction json and returns [summary, *per-sample scores]."""

    def __init__(self, config):
        self.cfg = SimpleNamespace(**config)
        self.em_evaluator = EM_Evaluator()

    def _gpt_score(self, question, answer, gt):
        messages = load_json(self.cfg.gpt_score_prompt_path)
        user_prompt = "\n".join(
            [f"Question: {question}", f"Answer: {answer}", f"Ground Truth: {gt}"]
        )
        messages.append({"role": "user", "content": user_prompt})
        response = execute_chat(
            messages, model=getattr(self.cfg, "gpt_model", "gpt-4o-2024-08-06")
        )
        return extract_number(response)

    def _score_sample(self, sample):
        question, answer, gt = sample["question"], sample["answer"], sample["gt"]
        scored = {"question": question, "answer": answer, "gt": gt}

        if self.cfg.gpt_score_flag:
            # exact matches are scored locally and never reach the judge
            answer = clean_answer(answer)
            gt = clean_answer(gt)
            em, em_r = answer_match(answer, gt)
            # note MSR3D has a single reference, so is_binary_question iterates the
            # characters of `gt` and never fires -- kept as upstream has it, since
            # changing it would move the reported scores
            if em or (is_binary_question(gt) and em_r):
                score = 5
            else:
                score = self._gpt_score(question, answer, gt)
            scored["gpt_score"] = (score - 1) * 25

        scored.update(self.em_evaluator.eval_instance(answer, [gt]))
        if "type" in sample:
            scored["type"] = sample["type"]
        if getattr(self.cfg, "verbose", False):
            print(f"Question: {question}\nAnswer: {answer}\nGround Truth: {gt}\n")
        return scored

    def eval_metrics(self):
        samples = load_json(self.cfg.result_file)
        scored_samples = [self._score_sample(s) for s in tqdm(samples)]

        metric_types = ["em1"] + (["gpt_score"] if self.cfg.gpt_score_flag else [])
        summary = {}
        for metric in metric_types:
            merged, counts = self._merge_by_type(scored_samples, metric)
            name = METRIC_NAMES[metric]
            for bucket, value in merged.items():
                summary[f"{name}_{bucket}"] = value
            weighted_total = sum(merged[b] * counts[b] for b in merged)
            summary[f"{name}_overall"] = weighted_total / sum(counts.values())

        return [summary, *scored_samples]

    @staticmethod
    def _merge_by_type(scored_samples, metric):
        """Mean of `metric` per bucket, plus each bucket's sample count."""
        by_type = {qa_type: [] for qa_type in QA_TYPES}
        for sample in scored_samples:
            sample_type = sample["type"].lower()
            for qa_type in QA_TYPES:
                if qa_type in sample_type:
                    by_type[qa_type].append(sample[metric])

        merged, counts = {}, {}
        for bucket, constituents in MERGED_QA_TYPES.items():
            # per-type mean re-weighted by its count, rather than a mean over the
            # pooled scores: same value, but it keeps the float arithmetic upstream's
            weighted, count = [], 0
            for qa_type in constituents:
                scores = by_type[qa_type]
                if scores:
                    weighted.append(sum(scores) / len(scores) * len(scores))
                    count += len(scores)
            if count:
                merged[bucket] = sum(weighted) / count
                counts[bucket] = count
        return merged, counts
