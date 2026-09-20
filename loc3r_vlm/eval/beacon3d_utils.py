import os
import re
import traceback

import openai


def extract_number(text):
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else None


def is_binary_question(gts):
    for gt in gts:
        if "yes" in gt.lower() or "no" in gt.lower():
            return 1
    return 0


def call_openai_api(
    messages: list,
    api_key: str = None,
    model: str = "gpt-4o-2024-08-06",
):
    if api_key is None:
        if "OPENAI_API_KEY" in os.environ:
            openai.api_key = os.environ["OPENAI_API_KEY"]
        elif "AZURE_OPENAI_API_KEY" in os.environ:
            openai.api_key = os.environ["AZURE_OPENAI_API_KEY"]
        else:
            raise LookupError("No OpenAI API key found")

    try:
        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        return response.choices[0].message.content
    except Exception as e:
        traceback.print_exc()
        raise e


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


def answer_match(pred, gts):
    for gt in gts:
        if pred == gt:
            return 1, 1
        elif "".join(pred.split()) in "".join(gt.split()):
            return 0, 1
        elif "".join(gt.split()) in "".join(pred.split()):
            return 0, 1
    return 0, 0
