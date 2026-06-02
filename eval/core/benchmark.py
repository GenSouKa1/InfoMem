from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm
from transformers import AutoTokenizer

from .backends import OpenAICompatibleBackend
from .memagent import MemoryAgentConfig, MemoryAgentRunner
from .schema import EvalResult, EvalSample


SUMMARY_RECORD_TYPE = "summary"
DETAIL_RECORD_TYPE = "detail"


def env_int(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def safe_model_name(model: str) -> str:
    basename = Path(model).name
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", basename) or "model"


def format_judge_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def build_judge_fields(query: str, ground_truth_values: list[Any], model_answer: Any) -> dict[str, Any]:
    ground_truth = [text for text in (format_judge_value(value).strip() for value in ground_truth_values) if text]
    return {
        "query": query,
        "ground_truth": ground_truth,
        "model_answer": "" if model_answer is None else str(model_answer).strip(),
    }


class BaseMemoryAgentBenchmark(ABC):
    benchmark_name: str
    description: str
    default_output_dir: Path
    default_temperature: float = 0.7
    default_top_p: float = 0.95
    default_concurrency: int = 64

    def add_dataset_args(self, parser: argparse.ArgumentParser) -> None:
        pass

    def parse_args(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description=self.description)
        self.add_dataset_args(parser)
        parser.add_argument("--model", type=str, default=os.getenv("MODEL"))
        parser.add_argument("--tokenizer", type=str, default=os.getenv("TOKENIZER"))
        parser.add_argument("--base-url", type=str, default=os.getenv("OPENAI_BASE_URL") or os.getenv("URL"))
        parser.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY"))
        parser.add_argument("--output-dir", type=Path, default=self.default_output_dir)
        parser.add_argument("--output-file", type=str, default=None)
        parser.add_argument("--chunk-size", type=int, default=env_int("RECURRENT_CHUNK_SIZE", 5000))
        parser.add_argument("--max-context-tokens", type=int, default=env_int("RECURRENT_MAX_CONTEXT_LEN", None))
        parser.add_argument("--update-max-tokens", type=int, default=env_int("RECURRENT_MAX_NEW", 1024))
        parser.add_argument("--final-max-tokens", type=int, default=env_int("RECURRENT_FINAL_MAX_NEW", None))
        parser.add_argument("--temperature", type=float, default=self.default_temperature)
        parser.add_argument("--top-p", type=float, default=self.default_top_p)
        parser.add_argument("--concurrency", type=int, default=self.default_concurrency)
        parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test sample limit before sampling.")
        parser.add_argument("--sampling", type=int, default=1, help="Repeat each loaded sample this many times.")
        parser.add_argument("--save-steps", action="store_true", help="Write per-chunk memory update records.")
        parser.add_argument("--record-prompts", action="store_true", help="Include prompts in saved steps.")
        parser.add_argument(
            "--checkpoint-every",
            type=int,
            default=env_int("EVAL_CHECKPOINT_EVERY", 20),
            help="Atomically rewrite the output file after this many newly finished samples. Use 0 to disable.",
        )
        parser.add_argument("--force", action="store_true", help="Overwrite output and rerun all samples.")
        args = parser.parse_args()

        if not args.model:
            parser.error("--model is required, or set MODEL.")
        if not args.tokenizer:
            args.tokenizer = args.model
        if args.sampling < 1:
            parser.error("--sampling must be >= 1.")
        if args.concurrency < 1:
            parser.error("--concurrency must be >= 1.")
        if args.checkpoint_every < 0:
            parser.error("--checkpoint-every must be >= 0.")
        if args.final_max_tokens is None:
            args.final_max_tokens = args.update_max_tokens
        return args

    @abstractmethod
    def resolve_data_file(self, args: argparse.Namespace) -> Path:
        raise NotImplementedError

    def resolve_output_file(self, args: argparse.Namespace, data_file: Path) -> Path:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.output_file:
            return args.output_dir / args.output_file
        return args.output_dir / f"{safe_model_name(args.model)}_{data_file.stem}.jsonl"

    @abstractmethod
    def load_samples(self, data_file: Path, args: argparse.Namespace) -> list[EvalSample]:
        raise NotImplementedError

    @abstractmethod
    def build_record(self, sample: EvalSample, result: EvalResult, args: argparse.Namespace) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def build_summary_record(
        self,
        records: list[dict[str, Any]],
        *,
        args: argparse.Namespace,
        data_file: Path,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def print_summary(self, summary: dict[str, Any], *, data_file: Path, output_file: Path) -> None:
        raise NotImplementedError

    def common_config(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "chunk_size": args.chunk_size,
            "max_context_tokens": args.max_context_tokens,
            "update_max_tokens": args.update_max_tokens,
            "final_max_tokens": args.final_max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "concurrency": args.concurrency,
            "sampling": args.sampling,
            "limit": args.limit,
            "checkpoint_every": args.checkpoint_every,
        }

    async def run_pending(
        self,
        args: argparse.Namespace,
        samples: list[EvalSample],
        *,
        on_result: Callable[[EvalResult], None] | None = None,
    ) -> list[EvalResult]:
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
        async with OpenAICompatibleBackend(base_url=args.base_url, api_key=args.api_key) as backend:
            runner = MemoryAgentRunner(backend=backend, tokenizer=tokenizer, model=args.model, config=config)
            semaphore = asyncio.Semaphore(args.concurrency)

            async def run_one(sample: EvalSample) -> EvalResult:
                async with semaphore:
                    return await runner.run(sample)

            tasks = [asyncio.create_task(run_one(sample)) for sample in samples]
            results: list[EvalResult] = []
            for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=self.benchmark_name, dynamic_ncols=True):
                result = await task
                results.append(result)
                if on_result is not None:
                    on_result(result)
            return results

    def is_detail_record(self, record: dict[str, Any]) -> bool:
        if record.get("record_type") == SUMMARY_RECORD_TYPE:
            return False
        return "_id" in record

    def load_detail_records(self, output_file: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not output_file.exists():
            return records
        with output_file.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if self.is_detail_record(record):
                    record.setdefault("record_type", DETAIL_RECORD_TYPE)
                    records.append(record)
        return records

    def successful_record_by_id(self, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        successful: dict[str, dict[str, Any]] = {}
        for record in records:
            if record.get("error"):
                continue
            successful[str(record["_id"])] = record
        return successful

    def merge_records(
        self,
        samples: list[EvalSample],
        existing_records: list[dict[str, Any]],
        new_records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        record_by_id = self.successful_record_by_id(existing_records)
        record_by_id.update({str(record["_id"]): record for record in new_records})
        return [record_by_id[sample.id] for sample in samples if sample.id in record_by_id]

    def write_result_file(
        self,
        output_file: Path,
        records: list[dict[str, Any]],
        *,
        args: argparse.Namespace,
        data_file: Path,
        expected_total: int | None = None,
    ) -> dict[str, Any]:
        summary = self.build_summary_record(records, args=args, data_file=data_file)
        if expected_total is not None:
            summary["expected_total"] = expected_total
            summary["pending"] = max(0, expected_total - len(records))
            summary["partial"] = len(records) < expected_total
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=output_file.parent,
                prefix=f".{output_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                temp_path = f.name
                f.write(json.dumps(summary, ensure_ascii=False) + "\n")
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, output_file)
        except Exception:
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
            raise
        return summary

    async def async_main(self) -> None:
        args = self.parse_args()
        data_file = self.resolve_data_file(args)
        output_file = self.resolve_output_file(args, data_file)
        samples = self.load_samples(data_file, args)

        existing_records = [] if args.force else self.load_detail_records(output_file)
        successful_records = self.successful_record_by_id(existing_records)
        completed_ids = set(successful_records)
        pending = [sample for sample in samples if sample.id not in completed_ids]
        sample_by_id = {sample.id: sample for sample in pending}
        failed_existing = sum(1 for record in existing_records if record.get("error"))
        print(f"data: {data_file}")
        print(
            f"samples: {len(samples)}, completed: {len(completed_ids)}, "
            f"failed_to_retry: {failed_existing}, pending: {len(pending)}"
        )

        new_records: list[dict[str, Any]] = []
        if pending:
            checkpoint_records = dict(successful_records)
            newly_finished = 0

            def write_checkpoint(result: EvalResult) -> None:
                nonlocal newly_finished
                sample = sample_by_id[result.sample_id]
                record = self.build_record(sample, result, args)
                checkpoint_records[str(record["_id"])] = record
                newly_finished += 1
                if args.checkpoint_every and newly_finished % args.checkpoint_every == 0:
                    ordered_records = [checkpoint_records[sample.id] for sample in samples if sample.id in checkpoint_records]
                    self.write_result_file(
                        output_file,
                        ordered_records,
                        args=args,
                        data_file=data_file,
                        expected_total=len(samples),
                    )

            results = await self.run_pending(args, pending, on_result=write_checkpoint if args.checkpoint_every else None)
            result_by_id = {result.sample_id: result for result in results}
            new_records = [self.build_record(sample, result_by_id[sample.id], args) for sample in pending]

        records = self.merge_records(samples, existing_records, new_records)
        summary = self.write_result_file(output_file, records, args=args, data_file=data_file, expected_total=len(samples))
        self.print_summary(summary, data_file=data_file, output_file=output_file)

    def main(self) -> None:
        asyncio.run(self.async_main())
