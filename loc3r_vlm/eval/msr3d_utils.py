import json
import os
import re
import traceback

import openai


def is_binary_question(gts):
    for gt in gts:
        if "yes" in gt.lower() or "no" in gt.lower():
            return 1
    return 0


def answer_match(pred, gt):
    if pred == gt:
        return 1, 1
    elif "".join(pred.split()) in "".join(gt.split()):
        return 0, 1
    elif "".join(gt.split()) in "".join(pred.split()):
        return 0, 1
    return 0, 0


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


class EM_Evaluator:
    def answer_match(self, pred, gts):
        for gt in gts:
            if pred == gt:
                return True
            elif "".join(pred.split()) in "".join(gt.split()):
                return True
            elif "".join(gt.split()) in "".join(pred.split()):
                return True
        return False

    def answer_match_strict(self, pred, gts):
        return any(pred == gt for gt in gts)

    def eval_instance(self, answer_pred, answer_gts):
        answer_pred = clean_answer(answer_pred)
        answer_gts = [clean_answer(a) for a in answer_gts]
        em1 = int(self.answer_match(pred=answer_pred, gts=answer_gts))

        # upstream normalizes a second time before the strict check; clean_answer is
        # not idempotent, so this pass is kept rather than folded into the one above
        answer_pred = clean_answer(answer_pred)
        answer_gts = [clean_answer(a) for a in answer_gts]
        em1_strict = int(self.answer_match_strict(pred=answer_pred, gts=answer_gts))

        return {"em1": em1, "em1_strict": em1_strict}


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def execute_chat(
    messages, api_key=None, model="gpt-4o-2024-08-06", temperature=0.11, max_tokens=1024
):
    """Score one QA pair with a GPT judge. Upstream targets Azure; this uses the plain
    OpenAI client, so only OPENAI_API_KEY (or api_key) is needed."""
    if api_key is None:
        if "OPENAI_API_KEY" in os.environ:
            openai.api_key = os.environ["OPENAI_API_KEY"]
        else:
            raise LookupError("No OpenAI API key found; set OPENAI_API_KEY")

    client = openai.OpenAI(api_key=api_key) if api_key else openai.OpenAI()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""
    except Exception:
        # upstream swallows judge failures and scores the sample 0 rather than
        # aborting a long run
        traceback.print_exc()
        return ""
