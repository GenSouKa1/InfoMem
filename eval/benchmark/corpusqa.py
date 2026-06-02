from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.core import BaseMemoryAgentBenchmark, DETAIL_RECORD_TYPE, EvalResult, EvalSample, build_judge_fields
from eval.core.extraction import extract_boxed_answer


DEFAULT_DATA_DIR = REPO_ROOT / "eval" / "dataset" / "Tongyi-Zhiwen" / "CorpusQA"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "outputs" / "corpusqa"


def read_jsonl(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if limit is not None and limit <= 0:
        return items
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            items.append(json.loads(line))
            if limit is not None and len(items) >= limit:
                break
    return items


def split_corpusqa_prompt(item: dict[str, Any]) -> tuple[str, str]:
    user_content = ""
    for message in item.get("prompt", []):
        if message.get("role") == "user":
            user_content = str(message.get("content", ""))
            break
    if not user_content:
        raise ValueError(f"sample {item.get('id')} does not contain a user prompt")

    marker = "# Question:"
    pos = user_content.rfind(marker)
    if pos < 0:
        return user_content.strip(), str(item["question"]).strip()
    return user_content[:pos].strip(), user_content[pos + len(marker) :].strip()


def normalize_text(value: Any) -> str:
    text = str(value).strip().strip('"').strip("'").lower()
    text = re.sub(r"[\s\u3000]+", " ", text)
    text = re.sub(r"[^\w.%+-]+", " ", text)
    return " ".join(text.split())


def extract_the_answer_is(text: str) -> str | None:
    match = re.search(r"the\s+answer\s+is\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    answer = match.group(1).strip()
    return answer.strip().rstrip(".").strip()


def extract_prediction_text(result: EvalResult) -> str | None:
    candidates = [result.answer, result.raw_response]
    for text in candidates:
        if not text:
            continue
        boxed = extract_boxed_answer(text)
        if boxed:
            answer = extract_the_answer_is(boxed) or boxed
            return answer.strip()
        answer = extract_the_answer_is(text)
        if answer:
            return answer.strip()
    for text in candidates:
        if text:
            return text.strip()
    return None


def parse_number(value: Any) -> float | None:
    text = str(value).strip().replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def parse_list(value: Any) -> list[str] | None:
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    parsed: Any | None = None
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = None
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = [part.strip().strip('"').strip("'") for part in text.split(",")]
    parts = [part for part in parts if part]
    return parts or None


def answer_type(gold: Any) -> str:
    if isinstance(gold, list):
        return "list"
    if isinstance(gold, int) and not isinstance(gold, bool):
        return "number"
    if isinstance(gold, float):
        return "number"
    if isinstance(gold, str) and gold.strip().endswith("%"):
        return "percentage"
    return "string"


def score_list(prediction: str | None, gold: list[Any]) -> dict[str, Any]:
    pred_list = parse_list(prediction) if prediction is not None else None
    gold_list = [str(item) for item in gold]
    if pred_list is None:
        return {"exact": 0.0, "f1": 0.0, "pred_value": None}

    pred_norm = [normalize_text(item) for item in pred_list]
    gold_norm = [normalize_text(item) for item in gold_list]
    exact = float(pred_norm == gold_norm)
    pred_set = set(pred_norm)
    gold_set = set(gold_norm)
    if not pred_set or not gold_set:
        f1 = exact
    else:
        overlap = len(pred_set & gold_set)
        precision = overlap / len(pred_set)
        recall = overlap / len(gold_set)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"exact": exact, "f1": f1, "pred_value": pred_list}


def score_number(prediction: str | None, gold: int | float, *, tolerance: float = 0.01) -> dict[str, Any]:
    pred_number = parse_number(prediction) if prediction is not None else None
    if pred_number is None:
        return {"exact": 0.0, "f1": 0.0, "pred_value": None}
    exact = float(abs(pred_number - float(gold)) <= tolerance)
    return {"exact": exact, "f1": exact, "pred_value": pred_number}


def score_string(prediction: str | None, gold: str) -> dict[str, Any]:
    if prediction is None:
        return {"exact": 0.0, "f1": 0.0, "pred_value": None}
    if gold.strip().endswith("%"):
        pred_number = parse_number(prediction)
        gold_number = parse_number(gold)
        if pred_number is not None and gold_number is not None:
            exact = float(abs(pred_number - gold_number) <= 0.01)
            return {"exact": exact, "f1": exact, "pred_value": prediction}
    exact = float(normalize_text(prediction) == normalize_text(gold))
    return {"exact": exact, "f1": exact, "pred_value": prediction}


def score_prediction(prediction: str | None, gold: Any) -> dict[str, Any]:
    kind = answer_type(gold)
    if kind == "list":
        values = score_list(prediction, gold)
    elif kind == "number":
        values = score_number(prediction, gold)
    else:
        values = score_string(prediction, str(gold))
    return {"answer_type": kind, **values}


class CorpusQABenchmark(BaseMemoryAgentBenchmark):
    benchmark_name = "corpusqa"
    description = "Evaluate Memory Agent on Tongyi-Zhiwen CorpusQA."
    default_output_dir = DEFAULT_OUTPUT_DIR
    default_temperature = 0.0
    default_concurrency = 16

    def add_dataset_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        parser.add_argument("--set", type=str, default="128k", choices=["128k", "1m"], help="Use {set}_4domains.jsonl.")
        parser.add_argument("--data-file", type=Path, default=None, help="Explicit CorpusQA jsonl path.")

    def resolve_data_file(self, args: argparse.Namespace) -> Path:
        data_file = args.data_file or args.data_dir / f"{args.set}_4domains.jsonl"
        if data_file.suffix != ".jsonl":
            raise ValueError(f"CorpusQA expects a jsonl file: {data_file}")
        if not data_file.exists():
            raise FileNotFoundError(f"data file does not exist: {data_file}")
        return data_file

    def load_samples(self, data_file: Path, args: argparse.Namespace) -> list[EvalSample]:
        raw_items = read_jsonl(data_file, limit=args.limit)
        samples: list[EvalSample] = []
        for _ in range(args.sampling):
            for item in raw_items:
                context, query = split_corpusqa_prompt(item)
                samples.append(
                    EvalSample(
                        id=str(len(samples)),
                        query=query,
                        context=context,
                        answers=[item.get("answer")],
                        metadata={
                            "source_id": item.get("id"),
                            "domain": item.get("domain"),
                            "set": item.get("set"),
                            "type": item.get("type"),
                            "doc_files": item.get("doc_files", []),
                            "data_file": data_file.name,
                            "question": item.get("question"),
                        },
                    )
                )
        return samples

    def build_record(self, sample: EvalSample, result: EvalResult, args: argparse.Namespace) -> dict[str, Any]:
        gold = sample.answers[0] if sample.answers else None
        prediction = extract_prediction_text(result)
        metrics = score_prediction(prediction, gold)
        record = {
            "record_type": DETAIL_RECORD_TYPE,
            "_id": sample.id,
            "source_id": sample.metadata.get("source_id"),
            "domain": sample.metadata.get("domain"),
            "set": sample.metadata.get("set"),
            "type": sample.metadata.get("type"),
            "data_file": sample.metadata.get("data_file"),
            "doc_files": sample.metadata.get("doc_files", []),
            "question": sample.metadata.get("question"),
            "answer": gold,
            "response": result.raw_response,
            "pred": prediction,
            **build_judge_fields(sample.query, sample.answers, prediction),
            "pred_value": metrics["pred_value"],
            "answer_type": metrics["answer_type"],
            "judge_exact": metrics["exact"],
            "judge_f1": metrics["f1"],
            "memory": result.memory,
            "usage": result.usage,
            "error": result.error,
        }
        if args.save_steps:
            record["steps"] = [asdict(step) for step in result.steps]
        return record

    def build_summary_record(
        self,
        records: list[dict[str, Any]],
        *,
        args: argparse.Namespace,
        data_file: Path,
    ) -> dict[str, Any]:
        total = len(records)
        failed = sum(1 for record in records if record.get("error"))
        denom = total or 1
        averages = {
            "exact": sum(float(record.get("judge_exact", 0.0)) for record in records) / denom,
            "f1": sum(float(record.get("judge_f1", 0.0)) for record in records) / denom,
        }
        return {
            "record_type": "summary",
            "benchmark": self.benchmark_name,
            "data_file": data_file.name,
            "model": args.model,
            "tokenizer": args.tokenizer,
            "total": total,
            "failed": failed,
            "completed": total - failed,
            "metrics_avg": averages,
            "metrics_percent": {key: value * 100 for key, value in averages.items()},
            "config": self.common_config(args),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

    def print_summary(self, summary: dict[str, Any], *, data_file: Path, output_file: Path) -> None:
        metrics_percent = summary["metrics_percent"]
        print(f"{self.benchmark_name} [{data_file.name}]")
        print(f"output: {output_file}")
        print(f"total: {summary['total']}, failed: {summary['failed']}")
        print(f"exact: {metrics_percent['exact']:.2f}")
        print(f"f1: {metrics_percent['f1']:.2f}")


def main() -> None:
    CorpusQABenchmark().main()


if __name__ == "__main__":
    main()
