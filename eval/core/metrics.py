from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any


def normalize_answer(value: Any) -> str:
    text = str(value)

    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in s if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def exact_match_score(prediction: Any, ground_truth: Any) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def sub_exact_match_score(prediction: Any, ground_truth: Any) -> bool:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    return normalized_ground_truth in normalized_prediction or normalized_prediction in normalized_ground_truth


def f1_score(prediction: Any, ground_truth: Any) -> tuple[float, float, float]:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    zero_metric = (0.0, 0.0, 0.0)

    if normalized_prediction in {"yes", "no", "noanswer"} and normalized_prediction != normalized_ground_truth:
        return zero_metric
    if normalized_ground_truth in {"yes", "no", "noanswer"} and normalized_prediction != normalized_ground_truth:
        return zero_metric

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero_metric
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall


def score_qa(prediction: Any, ground_truth: Any) -> dict[str, float]:
    f1, precision, recall = f1_score(prediction, ground_truth)
    return {
        "f1": f1,
        "prec": precision,
        "recall": recall,
        "em": float(exact_match_score(prediction, ground_truth)),
        "sub_em": float(sub_exact_match_score(prediction, ground_truth)),
    }


def aggregate_qa(predictions: list[Any], goldens: list[Any]) -> dict[str, float]:
    assert len(predictions) == len(goldens)
    totals = {"f1": 0.0, "prec": 0.0, "recall": 0.0, "em": 0.0, "sub_em": 0.0}
    for prediction, golden in zip(predictions, goldens):
        values = score_qa(prediction, golden)
        for key in totals:
            totals[key] += values[key]
    total_num = len(goldens)
    if total_num == 0:
        return {**totals, "total_num": 0}
    return {key: round(value / total_num, 4) for key, value in totals.items()} | {"total_num": total_num}


def string_match_all(prediction: str, references: list[str]) -> float:
    if not references:
        return 0.0
    return sum(1.0 if str(ref).lower() in prediction.lower() else 0.0 for ref in references) / len(references)


def aggregate_string_match(predictions: list[str], goldens: list[list[str]]) -> dict[str, float]:
    assert len(predictions) == len(goldens)
    total_num = len(goldens)
    if total_num == 0:
        return {"sub_em": 0.0, "total_num": 0}
    score = sum(string_match_all(pred, refs) for pred, refs in zip(predictions, goldens))
    return {"sub_em": round(score / total_num, 4), "total_num": total_num}

