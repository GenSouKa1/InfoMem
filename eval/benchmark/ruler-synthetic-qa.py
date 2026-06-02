from __future__ import annotations

import argparse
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
from eval.core.metrics import score_qa


DEFAULT_DATA_DIR = REPO_ROOT / "eval" / "dataset" / "BytedTsinghua-SIA" / "hotpotqa"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "outputs" / "ruler-synthetic-qa"
EVAL_SYNTHETIC_RE = re.compile(r"^eval_(?P<task>qa_1)_(?P<length>\d+)\.json$")


def score_record(prediction: str | None, answers: list[Any]) -> tuple[Any | None, dict[str, float]]:
    if prediction is None or not answers:
        gold = answers[0] if answers else None
        return gold, {"f1": 0.0, "prec": 0.0, "recall": 0.0, "em": 0.0, "sub_em": 0.0}
    scored = [(gold, score_qa(prediction, gold)) for gold in answers]
    return max(scored, key=lambda item: (item[1]["f1"], item[1]["sub_em"], item[1]["em"]))


class RulerSyntheticQABenchmark(BaseMemoryAgentBenchmark):
    benchmark_name = "ruler-synthetic-qa"
    description = "Evaluate Memory Agent on RULER synthetic eval_qa_1_{length}.json."
    default_output_dir = DEFAULT_OUTPUT_DIR

    def add_dataset_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        parser.add_argument("--task", type=str, default="qa_1", choices=["qa_1"])
        parser.add_argument("--length", type=int, default=8192)
        parser.add_argument("--data-file", type=Path, default=None, help="Explicit eval_qa_1_{length}.json path.")

    def resolve_data_file(self, args: argparse.Namespace) -> Path:
        data_file = args.data_file or args.data_dir / f"eval_{args.task}_{args.length}.json"
        match = EVAL_SYNTHETIC_RE.match(data_file.name)
        if match is None:
            raise ValueError(f"ruler-synthetic-qa currently accepts only eval_qa_1_{{length}}.json files: {data_file}")
        if not data_file.exists():
            raise FileNotFoundError(f"data file does not exist: {data_file}")
        return data_file

    def load_samples(self, data_file: Path, args: argparse.Namespace) -> list[EvalSample]:
        with data_file.open(encoding="utf-8") as f:
            raw_items = json.load(f)
        if not isinstance(raw_items, list):
            raise ValueError(f"expected a JSON list in {data_file}")
        if args.limit is not None:
            raw_items = raw_items[: args.limit]

        samples: list[EvalSample] = []
        for _ in range(args.sampling):
            for item in raw_items:
                outputs = item.get("outputs", [])
                if outputs is None:
                    outputs = []
                elif not isinstance(outputs, list):
                    outputs = [outputs]
                samples.append(
                    EvalSample(
                        id=str(len(samples)),
                        query=str(item["input"]),
                        context=str(item["context"]),
                        answers=outputs,
                        metadata={
                            "index": item.get("index"),
                            "answer_prefix": item.get("answer_prefix"),
                            "length": item.get("length"),
                            "data_file": data_file.name,
                            "task": "qa_1",
                        },
                    )
                )
        return samples

    def build_record(self, sample: EvalSample, result: EvalResult, args: argparse.Namespace) -> dict[str, Any]:
        prediction = extract_boxed_answer(result.answer) or extract_boxed_answer(result.raw_response)
        gold, metrics = score_record(prediction, sample.answers)

        record = {
            "record_type": DETAIL_RECORD_TYPE,
            "_id": sample.id,
            "index": sample.metadata.get("index"),
            "task": sample.metadata.get("task"),
            "length": sample.metadata.get("length"),
            "data_file": sample.metadata.get("data_file"),
            "input": sample.query,
            "outputs": sample.answers,
            "answer": gold,
            "answer_prefix": sample.metadata.get("answer_prefix"),
            "response": result.raw_response,
            "pred": prediction,
            **build_judge_fields(sample.query, sample.answers, prediction),
            "memory": result.memory,
            "judge_f1": metrics["f1"],
            "judge_em": metrics["em"],
            "judge_sub_em": metrics["sub_em"],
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
            "f1": sum(float(record.get("judge_f1", 0.0)) for record in records) / denom,
            "em": sum(float(record.get("judge_em", 0.0)) for record in records) / denom,
            "sub_em": sum(float(record.get("judge_sub_em", 0.0)) for record in records) / denom,
        }
        return {
            "record_type": "summary",
            "benchmark": self.benchmark_name,
            "task": args.task,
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
        print(f"f1: {metrics_percent['f1']:.2f}")
        print(f"em: {metrics_percent['em']:.2f}")
        print(f"sub_em: {metrics_percent['sub_em']:.2f}")


def main() -> None:
    RulerSyntheticQABenchmark().main()


if __name__ == "__main__":
    main()
