from __future__ import annotations

import os
import re


def extract_solution(solution_str: str) -> tuple[str | None, str]:
    """Extract post-think final response if a model uses </think>."""

    if "</think>" not in solution_str:
        if not os.environ.get("FORCE_THINK"):
            return solution_str, solution_str
        print("[Error] No valid answer tags found")
        return None, solution_str
    final_answer = solution_str.split("</think>")[-1].strip()
    return final_answer, solution_str


def extract_the_answer_is(response: str) -> str | None:
    response = response.replace("*", "")
    lowered = response.lower()
    marker = "the answer is"
    if marker not in lowered:
        return None
    start = lowered.rfind(marker) + len(marker)
    answer = response[start:]
    return (
        answer.replace("<｜Assistant｜>", "")
        .replace("<｜end▁of▁sentence｜>", "")
        .strip()
        .strip(".")
        .strip()
    )


def last_boxed_only_string(string: str) -> str | None:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    right_brace_idx = None
    num_left_braces_open = 0
    for i in range(idx, len(string)):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def extract_boxed_answer(string: str) -> str | None:
    boxed = last_boxed_only_string(string)
    if boxed is None:
        return None
    if "\\boxed " in boxed:
        left = "\\boxed "
        return boxed[len(left) :]
    left = "\\boxed{"
    if not boxed.startswith(left) or not boxed.endswith("}"):
        return None
    return boxed[len(left) : -1]


def extract_first_number(text: str) -> str | None:
    match = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)
    return match.group(0) if match else None

