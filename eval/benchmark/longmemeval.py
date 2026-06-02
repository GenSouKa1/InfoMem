from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import ijson
from tqdm import tqdm
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.core import BaseMemoryAgentBenchmark, DETAIL_RECORD_TYPE, EvalResult, EvalSample, build_judge_fields
from eval.core.backends import OpenAICompatibleBackend
from eval.core.extraction import extract_boxed_answer, extract_the_answer_is
from eval.core.memagent import MemoryAgentConfig, MemoryAgentRunner
from eval.core.metrics import score_qa


DEFAULT_DATA_FILE = (
    REPO_ROOT / "eval" / "dataset" / "xiaowu0162" / "longmemeval-cleaned" / "longmemeval_m_cleaned.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "outputs" / "longmemeval"


def iter_json_array(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as f:
        for item in ijson.items(f, "item"):
            if not isinstance(item, dict):
                raise ValueError(f"expected JSON object items in {path}")
            yield item


def format_message(message: dict[str, Any]) -> str:
    role = str(message.get("role", "")).strip().capitalize()
    content = str(message.get("content", "")).strip()
    if not role:
        role = "Message"
    return f"{role}: {content}"


def format_session(session: Any, *, index: int, date: Any) -> str:
    lines = [f"[Session {index} | date={date}]"]
    if isinstance(session, list):
        lines.extend(format_message(message) for message in session if isinstance(message, dict))
    else:
        lines.append(str(session))
    return "\n".join(lines).strip()


def format_context(item: dict[str, Any]) -> str:
    dates = item.get("haystack_dates", [])
    sessions = item.get("haystack_sessions", [])
    if not isinstance(sessions, list):
        raise ValueError(f"question_id={item.get('question_id')} has invalid haystack_sessions")

    blocks: list[str] = []
    for index, session in enumerate(sessions):
        date = dates[index] if isinstance(dates, list) and index < len(dates) else ""
        blocks.append(format_session(session, index=index, date=date))
    return "\n\n".join(blocks).strip()


def build_query(item: dict[str, Any]) -> str:
    question = str(item.get("question", "")).strip()
    question_date = str(item.get("question_date", "")).strip()
    if question_date:
        return f"Question date: {question_date}\nQuestion: {question}"
    return question


def extract_prediction_text(result: EvalResult) -> str | None:
    candidates = [result.answer, result.raw_response]
    for text in candidates:
        if not text:
            continue
        boxed = extract_boxed_answer(text)
        if boxed:
            return boxed.strip()
        answer = extract_the_answer_is(text)
        if answer:
            return answer.strip()
    for text in candidates:
        if text:
            return text.strip()
    return None


def average_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    denom = len(records) or 1
    return {
        "f1": sum(float(record.get("judge_f1", 0.0)) for record in records) / denom,
        "em": sum(float(record.get("judge_em", 0.0)) for record in records) / denom,
        "sub_em": sum(float(record.get("judge_sub_em", 0.0)) for record in records) / denom,
    }


def metrics_by_question_type(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        question_type = str(record.get("question_type"))
        grouped.setdefault(question_type, []).append(record)
    return {
        question_type: {
            "total": len(type_records),
            "failed": sum(1 for record in type_records if record.get("error")),
            "metrics_avg": average_metrics(type_records),
            "metrics_percent": {key: value * 100 for key, value in average_metrics(type_records).items()},
        }
        for question_type, type_records in sorted(grouped.items(), key=lambda item: item[0])
    }


class LongMemEvalBenchmark(BaseMemoryAgentBenchmark):
    benchmark_name = "longmemeval"
    description = "Evaluate Memory Agent on LongMemEval cleaned JSON files."
    default_output_dir = DEFAULT_OUTPUT_DIR
    default_temperature = 0.0
    default_concurrency = 4

    def add_dataset_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE, help="LongMemEval cleaned JSON file.")
        parser.add_argument("--question-type", type=str, default=None, help="Optional question_type filter.")
        parser.add_argument(
            "--batch-size",
            type=int,
            default=None,
            help="Number of pending samples to hold in memory and evaluate per batch. Defaults to --concurrency.",
        )

    def resolve_data_file(self, args: argparse.Namespace) -> Path:
        data_file = args.data_file
        if data_file.suffix != ".json":
            raise ValueError(f"LongMemEval expects a JSON file: {data_file}")
        if not data_file.exists():
            raise FileNotFoundError(f"data file does not exist: {data_file}")
        if args.batch_size is not None and args.batch_size < 1:
            raise ValueError("--batch-size must be >= 1.")
        return data_file

    def iter_samples(self, data_file: Path, args: argparse.Namespace) -> Iterator[EvalSample]:
        emitted_base = 0
        for item in iter_json_array(data_file):
            question_type = item.get("question_type")
            if args.question_type is not None and question_type != args.question_type:
                continue
            if args.limit is not None and emitted_base >= args.limit:
                break
            emitted_base += 1

            question_id = str(item.get("question_id"))
            answer = item.get("answer")
            base_metadata = {
                "question_id": question_id,
                "question_type": question_type,
                "question": item.get("question"),
                "question_date": item.get("question_date"),
                "answer_session_ids": item.get("answer_session_ids", []),
                "haystack_session_ids": item.get("haystack_session_ids", []),
                "haystack_dates": item.get("haystack_dates", []),
                "num_haystack_sessions": len(item.get("haystack_sessions", [])),
                "data_file": data_file.name,
            }
            context = format_context(item)
            query = build_query(item)
            for repeat_id in range(args.sampling):
                sample_id = question_id if args.sampling == 1 else f"{question_id}__sample{repeat_id}"
                yield EvalSample(
                    id=sample_id,
                    query=query,
                    context=context,
                    answers=[str(answer)],
                    metadata={**base_metadata, "repeat_id": repeat_id},
                )

    def count_samples(self, data_file: Path, args: argparse.Namespace) -> int:
        emitted_base = 0
        for item in iter_json_array(data_file):
            question_type = item.get("question_type")
            if args.question_type is not None and question_type != args.question_type:
                continue
            if args.limit is not None and emitted_base >= args.limit:
                break
            emitted_base += 1
        return emitted_base * args.sampling

    def load_samples(self, data_file: Path, args: argparse.Namespace) -> list[EvalSample]:
        return list(self.iter_samples(data_file, args))

    def build_record(self, sample: EvalSample, result: EvalResult, args: argparse.Namespace) -> dict[str, Any]:
        answer = str(sample.answers[0]) if sample.answers else ""
        prediction = extract_prediction_text(result)
        metrics = (
            score_qa(prediction, answer)
            if prediction is not None
            else {"f1": 0.0, "prec": 0.0, "recall": 0.0, "em": 0.0, "sub_em": 0.0}
        )
        record = {
            "record_type": DETAIL_RECORD_TYPE,
            "_id": sample.id,
            "question_id": sample.metadata.get("question_id"),
            "question_type": sample.metadata.get("question_type"),
            "question": sample.metadata.get("question"),
            "question_date": sample.metadata.get("question_date"),
            "data_file": sample.metadata.get("data_file"),
            "input": sample.query,
            "answer": answer,
            "answer_session_ids": sample.metadata.get("answer_session_ids", []),
            "haystack_session_ids": sample.metadata.get("haystack_session_ids", []),
            "haystack_dates": sample.metadata.get("haystack_dates", []),
            "num_haystack_sessions": sample.metadata.get("num_haystack_sessions"),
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
            "metrics_by_question_type": metrics_by_question_type(records),
            "config": {
                **self.common_config(args),
                "question_type": args.question_type,
                "batch_size": args.batch_size,
            },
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

    async def run_batch(
        self,
        runner: MemoryAgentRunner,
        args: argparse.Namespace,
        samples: list[EvalSample],
        progress: tqdm,
    ) -> list[EvalResult]:
        semaphore = asyncio.Semaphore(args.concurrency)

        async def run_one(sample: EvalSample) -> EvalResult:
            async with semaphore:
                return await runner.run(sample)

        tasks = [asyncio.create_task(run_one(sample)) for sample in samples]
        results: list[EvalResult] = []
        for task in asyncio.as_completed(tasks):
            result = await task
            results.append(result)
            progress.update(1)
        return results

    async def async_main(self) -> None:
        args = self.parse_args()
        data_file = self.resolve_data_file(args)
        output_file = self.resolve_output_file(args, data_file)
        batch_size = args.batch_size or args.concurrency
        expected_total = self.count_samples(data_file, args)

        existing_records = [] if args.force else self.load_detail_records(output_file)
        record_by_id = self.successful_record_by_id(existing_records)
        completed_ids = set(record_by_id)
        failed_existing = sum(1 for record in existing_records if record.get("error"))
        print(f"data: {data_file}")
        print(
            f"samples: {expected_total}, completed: {len(completed_ids)}, failed_to_retry: {failed_existing}, "
            f"batch_size: {batch_size}"
        )

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
        config = MemoryAgentConfig.boxed(
            chunk_size=args.chunk_size,
            max_context_tokens=args.max_context_tokens,
            update_max_tokens=args.update_max_tokens,
            final_max_tokens=args.final_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            record_steps=args.save_steps,
            record_prompts=args.record_prompts,
        )

        scanned = 0
        skipped_completed = 0
        batch: list[EvalSample] = []
        progress = tqdm(desc=self.benchmark_name, unit="sample", dynamic_ncols=True)
        async with OpenAICompatibleBackend(base_url=args.base_url, api_key=args.api_key) as backend:
            runner = MemoryAgentRunner(backend=backend, tokenizer=tokenizer, model=args.model, config=config)

            async def flush_batch() -> None:
                nonlocal batch
                if not batch:
                    return
                results = await self.run_batch(runner, args, batch, progress)
                result_by_id = {result.sample_id: result for result in results}
                new_records = [self.build_record(sample, result_by_id[sample.id], args) for sample in batch]
                record_by_id.update({str(record["_id"]): record for record in new_records})
                self.write_result_file(
                    output_file,
                    list(record_by_id.values()),
                    args=args,
                    data_file=data_file,
                    expected_total=expected_total,
                )
                batch = []

            for sample in self.iter_samples(data_file, args):
                scanned += 1
                if sample.id in completed_ids:
                    skipped_completed += 1
                    continue
                batch.append(sample)
                if len(batch) >= batch_size:
                    await flush_batch()

            await flush_batch()
        progress.close()

        summary = self.write_result_file(
            output_file,
            list(record_by_id.values()),
            args=args,
            data_file=data_file,
            expected_total=expected_total,
        )
        print(f"scanned: {scanned}, skipped_completed: {skipped_completed}")
        self.print_summary(summary, data_file=data_file, output_file=output_file)


def main() -> None:
    LongMemEvalBenchmark().main()


if __name__ == "__main__":
    main()
