from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.core import BaseMemoryAgentBenchmark, DETAIL_RECORD_TYPE, EvalResult, EvalSample, build_judge_fields
from eval.core.extraction import extract_boxed_answer


DEFAULT_DATA_DIR = REPO_ROOT / "eval" / "dataset" / "openai" / "mrcr" / "8needle"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "outputs" / "mrcr"


def parse_messages(value: Any) -> list[dict[str, str]]:
    messages = json.loads(value) if isinstance(value, str) else value
    if not isinstance(messages, list) or not messages:
        raise ValueError("MRCR prompt must be a non-empty chat message list")

    parsed: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"MRCR prompt message {index} is not a dict")
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if not role or not content:
            raise ValueError(f"MRCR prompt message {index} has empty role or content")
        parsed.append({"role": role, "content": content})
    return parsed


def format_message(message: dict[str, str]) -> str:
    role = message["role"].strip().capitalize()
    content = message["content"].strip()
    return f"{role}: {content}"


def format_context(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(format_message(message) for message in messages).strip()


def extract_prediction_text(result: EvalResult) -> str | None:
    candidates = [result.answer, result.raw_response]
    for text in candidates:
        if not text:
            continue
        boxed = extract_boxed_answer(text)
        if boxed:
            return boxed.strip()
    for text in candidates:
        if text:
            return text.strip()
    return None


def grade_prediction(prediction: str | None, answer: str, random_string_to_prepend: str) -> dict[str, Any]:
    if prediction is None:
        return {
            "sequence_match": 0.0,
            "exact": 0.0,
            "prefix_match": 0.0,
            "pred_without_prefix": None,
        }

    prefix = str(random_string_to_prepend)
    pred = prediction.strip()
    gold = str(answer).strip()
    if not pred.startswith(prefix):
        return {
            "sequence_match": 0.0,
            "exact": 0.0,
            "prefix_match": 0.0,
            "pred_without_prefix": pred,
        }

    pred_without_prefix = pred.removeprefix(prefix).strip()
    gold_without_prefix = gold.removeprefix(prefix).strip()
    sequence_match = float(SequenceMatcher(None, pred_without_prefix, gold_without_prefix).ratio())
    return {
        "sequence_match": sequence_match,
        "exact": float(pred_without_prefix == gold_without_prefix),
        "prefix_match": 1.0,
        "pred_without_prefix": pred_without_prefix,
    }


def parquet_paths(data_file_or_dir: Path) -> list[Path]:
    if data_file_or_dir.is_file():
        if data_file_or_dir.suffix != ".parquet":
            raise ValueError(f"MRCR expects a parquet file: {data_file_or_dir}")
        return [data_file_or_dir]
    paths = sorted(data_file_or_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files found in {data_file_or_dir}")
    return paths


def average_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    denom = len(records) or 1
    return {
        "sequence_match": sum(float(record.get("judge_sequence_match", 0.0)) for record in records) / denom,
        "exact": sum(float(record.get("judge_exact", 0.0)) for record in records) / denom,
        "prefix_match": sum(float(record.get("judge_prefix_match", 0.0)) for record in records) / denom,
    }


def metrics_by_source_file(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        source_file = str(record.get("source_file"))
        grouped.setdefault(source_file, []).append(record)
    return {
        source_file: {
            "total": len(source_records),
            "failed": sum(1 for record in source_records if record.get("error")),
            "metrics_avg": average_metrics(source_records),
            "metrics_percent": {key: value * 100 for key, value in average_metrics(source_records).items()},
        }
        for source_file, source_records in sorted(grouped.items(), key=lambda item: item[0])
    }


def benchmark_name_for_data_file(data_file: Path) -> str:
    if data_file.name == "8needle_downsample" or data_file.parent.name == "8needle_downsample":
        return "mrcr-8needle_downsample"
    return "mrcr-8needle"


class MRCR8NeedleBenchmark(BaseMemoryAgentBenchmark):
    benchmark_name = "mrcr-8needle"
    description = "Evaluate Memory Agent on OpenAI MRCR 8needle parquet files."
    default_output_dir = DEFAULT_OUTPUT_DIR
    default_temperature = 0.0
    default_concurrency = 16

    def add_dataset_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing MRCR parquet files.")
        parser.add_argument("--data-file", type=Path, default=None, help="Explicit MRCR parquet file.")

    def resolve_data_file(self, args: argparse.Namespace) -> Path:
        data_file_or_dir = args.data_file or args.data_dir
        if not data_file_or_dir.exists():
            raise FileNotFoundError(f"data path does not exist: {data_file_or_dir}")
        if data_file_or_dir.is_file() and data_file_or_dir.suffix != ".parquet":
            raise ValueError(f"MRCR expects a parquet file: {data_file_or_dir}")
        return data_file_or_dir

    def load_samples(self, data_file: Path, args: argparse.Namespace) -> list[EvalSample]:
        samples: list[EvalSample] = []
        limit = args.limit
        for path in parquet_paths(data_file):
            df = pd.read_parquet(path)
            required = {
                "prompt",
                "answer",
                "random_string_to_prepend",
                "n_needles",
                "desired_msg_index",
                "total_messages",
                "n_chars",
                "date_added",
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"{path} missing required columns: {sorted(missing)}")

            for row_index, row in df.iterrows():
                if limit is not None and len(samples) >= limit:
                    break
                messages = parse_messages(row["prompt"])
                query = messages[-1]["content"]
                context = format_context(messages[:-1])
                original_row_index = row.get("original_row_index")
                samples.append(
                    EvalSample(
                        id=f"{path.stem}__{int(row_index):06d}",
                        query=query,
                        context=context,
                        answers=[str(row["answer"])],
                        metadata={
                            "source_file": path.name,
                            "row_index": int(row_index),
                            "original_row_index": None if original_row_index is None else int(original_row_index),
                            "random_string_to_prepend": str(row["random_string_to_prepend"]),
                            "n_needles": int(row["n_needles"]),
                            "desired_msg_index": int(row["desired_msg_index"]),
                            "total_messages": int(row["total_messages"]),
                            "prompt_messages": len(messages),
                            "context_messages": len(messages) - 1,
                            "n_chars": int(row["n_chars"]),
                            "date_added": str(row["date_added"]),
                        },
                    )
                )
            if limit is not None and len(samples) >= limit:
                break

        if args.sampling == 1:
            return samples

        repeated: list[EvalSample] = []
        for repeat_id in range(args.sampling):
            for sample in samples:
                repeated.append(
                    EvalSample(
                        id=f"{sample.id}__sample{repeat_id}",
                        query=sample.query,
                        context=sample.context,
                        answers=list(sample.answers),
                        metadata={**sample.metadata, "repeat_id": repeat_id},
                    )
                )
        return repeated

    def build_record(self, sample: EvalSample, result: EvalResult, args: argparse.Namespace) -> dict[str, Any]:
        answer = str(sample.answers[0]) if sample.answers else ""
        random_string = str(sample.metadata.get("random_string_to_prepend"))
        prediction = extract_prediction_text(result)
        metrics = grade_prediction(prediction, answer, random_string)
        record = {
            "record_type": DETAIL_RECORD_TYPE,
            "_id": sample.id,
            "source_file": sample.metadata.get("source_file"),
            "row_index": sample.metadata.get("row_index"),
            "original_row_index": sample.metadata.get("original_row_index"),
            "data_file": sample.metadata.get("source_file"),
            "input": sample.query,
            "answer": answer,
            "random_string_to_prepend": random_string,
            "n_needles": sample.metadata.get("n_needles"),
            "desired_msg_index": sample.metadata.get("desired_msg_index"),
            "total_messages": sample.metadata.get("total_messages"),
            "prompt_messages": sample.metadata.get("prompt_messages"),
            "context_messages": sample.metadata.get("context_messages"),
            "n_chars": sample.metadata.get("n_chars"),
            "date_added": sample.metadata.get("date_added"),
            "response": result.raw_response,
            "pred": prediction,
            **build_judge_fields(sample.query, sample.answers, prediction),
            "pred_without_prefix": metrics["pred_without_prefix"],
            "memory": result.memory,
            "judge_sequence_match": metrics["sequence_match"],
            "judge_exact": metrics["exact"],
            "judge_prefix_match": metrics["prefix_match"],
            "usage": result.usage,
            "error": result.error,
        }
        if args.sampling > 1:
            record["repeat_id"] = sample.metadata.get("repeat_id")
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
        averages = average_metrics(records)
        benchmark = benchmark_name_for_data_file(data_file)
        return {
            "record_type": "summary",
            "benchmark": benchmark,
            "data_file": data_file.name,
            "model": args.model,
            "tokenizer": args.tokenizer,
            "total": total,
            "failed": failed,
            "completed": total - failed,
            "metrics_avg": averages,
            "metrics_percent": {key: value * 100 for key, value in averages.items()},
            "metrics_by_source_file": metrics_by_source_file(records),
            "config": self.common_config(args),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

    def print_summary(self, summary: dict[str, Any], *, data_file: Path, output_file: Path) -> None:
        metrics_percent = summary["metrics_percent"]
        print(f"{summary['benchmark']} [{data_file.name}]")
        print(f"output: {output_file}")
        print(f"total: {summary['total']}, failed: {summary['failed']}")
        print(f"sequence_match: {metrics_percent['sequence_match']:.2f}")
        print(f"exact: {metrics_percent['exact']:.2f}")
        print(f"prefix_match: {metrics_percent['prefix_match']:.2f}")


def main() -> None:
    MRCR8NeedleBenchmark().main()


if __name__ == "__main__":
    main()
