import re
from typing import Optional, Tuple

from loc3r_vlm.constants import SITUATION_ORIENTATION_TOKEN, SITUATION_POS_TOKEN


DEFAULT_SITUATION = "I am standing in the room"
SITUATION_TOKENS = f"{SITUATION_POS_TOKEN}{SITUATION_ORIENTATION_TOKEN}"


def _strip_parse_wrappers(context: str) -> str:
    text = context.strip()
    video_prefix = "These are frames of a video."
    if text.startswith(video_prefix):
        text = text[len(video_prefix) :].strip()
    if text.startswith("Question:"):
        text = text[len("Question:") :].strip()
    return text


def _capitalize_question(question: str) -> str:
    question = question.strip()
    if not question:
        return question
    return question[0].upper() + question[1:]


def _format_prompt(situation: str, question: str) -> str:
    return f"{situation.strip().rstrip('.')}.{SITUATION_TOKENS}{question.strip()}"


def split_explicit_situation_question(
    parse_text: str,
) -> Optional[Tuple[str, str]]:
    match = re.match(
        r"^If I am standing (?P<place>(?:by|at) .+? and facing .+?),\s*(?P<question>is\b.*)$",
        parse_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return f"I am standing {match.group('place').strip()}", _capitalize_question(
            match.group("question")
        )

    match = re.match(
        r"^(?P<situation>You are a robot beginning.+?)\.\s*(?P<question>.+)$",
        parse_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group("situation").strip(), match.group("question").strip()

    return None


def _split_situation_question(parse_text: str) -> Optional[Tuple[str, str]]:
    split = split_explicit_situation_question(parse_text)
    if split:
        return split

    viewspatial_patterns = (
        (
            r"^If you stand at (?P<loc>.+?) facing (?P<ori>.+?),\s*where is (?P<target>.+?)\?(?P<tail>.*)$",
            "Where is {target}?{tail}",
        ),
        (
            r"^Imagine standing at (?P<loc>.+?) looking towards (?P<ori>.+?),\s*where is (?P<target>.+?)\?(?P<tail>.*)$",
            "Where is {target}?{tail}",
        ),
        (
            r"^When positioned at (?P<loc>.+?) facing (?P<ori>.+?),\s*where can you find (?P<target>.+?)\?(?P<tail>.*)$",
            "Where can you find {target}?{tail}",
        ),
        (
            r"^Standing at (?P<loc>.+?),\s*gazing at (?P<ori>.+?),\s*where should (?P<target>.+?) be\?(?P<tail>.*)$",
            "Where should {target} be?{tail}",
        ),
    )
    for pattern, question_template in viewspatial_patterns:
        match = re.match(pattern, parse_text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            situation = f"I am standing at {match.group('loc').strip()} and facing {match.group('ori').strip()}"
            question = question_template.format(
                target=match.group("target").strip(), tail=match.group("tail")
            )
            return situation, question

    return None


def inject_situation_tokens(context: str) -> str:
    parse_text = _strip_parse_wrappers(context)
    split = _split_situation_question(parse_text)
    if split:
        situation, question = split
        return _format_prompt(situation, question)
    return _format_prompt(DEFAULT_SITUATION, context)
