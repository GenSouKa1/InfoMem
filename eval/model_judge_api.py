from __future__ import annotations

# Example:
#   export API_KEY="..."
#   export BASE_URL="https://your-openai-compatible-endpoint/v1"
#   export JUDGE_MODEL="your-judge-model"
#   python eval/model_judge_api.py --input eval/outputs/corpusqa/result.jsonl

import argparse
import asyncio
import json
import os
import random
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
from tqdm import tqdm


DEFAULT_BASE_URL = ""
DEFAULT_JUDGE_MODEL = ""
SUMMARY_RECORD_TYPE = "summary"
DETAIL_RECORD_TYPE = "detail"
RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
RETRYABLE_CLIENT_EXCEPTIONS = (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientConnectionError,
    aiohttp.ClientOSError,
    aiohttp.ClientPayloadError,
    asyncio.TimeoutError,
)


SYSTEM_PROMPT = """You are a strict answer-equivalence judge.
Return 1 only when the model answer fully contains one ground-truth candidate with exactly the same meaning: nothing meaningful is missing and nothing meaningful is added.
Ignore only semantically empty surface differences, such as articles like "the", punctuation, spaces, line breaks, case, LaTeX, or boxing / markup symbols.
If the answer is missing any part of the ground truth, adds any meaningful content, or you are unsure, return 0.

First write a brief reason. Then write the final binary judgment inside <answer></answer>.
The <answer> tag must contain exactly one character: 0 or 1."""


USER_TEMPLATE = """Query:
{query}

Ground truth candidates:
{ground_truth_candidates}

Model answer:
{answer}

Does the model answer fully contain any ground-truth candidate with exactly the same meaning, allowing only semantically empty surface characters such as "the", punctuation, spaces, case differences, or boxing / markup symbols?

Output format:
Reason: <brief reason>
<answer>0 or 1</answer>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run API-based LLM-as-judge over an eval JSONL result file.")
    parser.add_argument("--input", type=Path, required=True, help="Eval result JSONL file.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default=os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL)
    parser.add_argument("--api-key", type=str, default=os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--judge-model", type=str, default=os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-base-seconds", type=float, default=1.0)
    parser.add_argument("--retry-max-seconds", type=float, default=30.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=20,
        help="Atomically rewrite the judge output after this many newly finished samples. Use 0 to disable.",
    )
    parser.add_argument("--force", action="store_true", help="Ignore existing judge output and rerun all samples.")
    args = parser.parse_args()

    if not args.api_key:
        parser.error("--api-key is required, or export API_KEY.")
    if not args.base_url:
        parser.error("--base-url is required, or export BASE_URL / OPENAI_BASE_URL.")
    if not args.judge_model:
        parser.error("--judge-model is required, or export JUDGE_MODEL.")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1.")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0.")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be >= 0.")
    if args.input.name.endswith("_model_judge.jsonl"):
        parser.error("--input must be an original eval result file, not a *_model_judge.jsonl file.")
    return args


def derive_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_model_judge{input_path.suffix}")


def infer_benchmark(input_path: Path, input_summary: dict[str, Any] | None) -> str:
    if input_summary is not None:
        benchmark = input_summary.get("benchmark")
        if isinstance(benchmark, str) and benchmark.strip():
            return benchmark.strip()

    parts = input_path.parts
    for outputs_dir in ("outputs", "eval_outputs"):
        if outputs_dir in parts:
            index = parts.index(outputs_dir)
            if index + 1 < len(parts):
                return parts[index + 1]

    raise ValueError(
        "cannot infer benchmark from input JSONL. "
        "Expected a summary record with benchmark, or a path like eval/outputs/<benchmark>/result.jsonl. "
        f"Input: {input_path}"
    )


def read_jsonl(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    summary: dict[str, Any] | None = None
    details: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("record_type") == SUMMARY_RECORD_TYPE:
                if summary is None:
                    summary = record
                continue
            if "_id" not in record:
                raise ValueError(f"line {line_no}: detail record missing _id")
            record.setdefault("record_type", DETAIL_RECORD_TYPE)
            details.append(record)
    return summary, details


def format_candidate(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def non_empty_strings(values: list[Any]) -> list[str]:
    return [text for text in (format_candidate(value).strip() for value in values) if text]


def extract_judge_fields(record: dict[str, Any]) -> tuple[str, list[str], str]:
    query = record.get("query")
    answers = record.get("ground_truth")
    model_answer = record.get("model_answer")

    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"record _id={record.get('_id')} has no valid query field")
    if not isinstance(answers, list):
        raise ValueError(f"record _id={record.get('_id')} has no valid ground_truth list")

    ground_truth_candidates = non_empty_strings(answers)
    if not ground_truth_candidates:
        raise ValueError(f"record _id={record.get('_id')} has empty ground_truth")

    return query.strip(), ground_truth_candidates, "" if model_answer is None else str(model_answer).strip()


def build_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    query, ground_truth_candidates, answer = extract_judge_fields(record)
    user_prompt = USER_TEMPLATE.format(
        query=query,
        ground_truth_candidates="\n".join(f"- {item}" for item in ground_truth_candidates),
        answer=answer,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_judge_output(text: str) -> tuple[int | None, str | None]:
    match = re.search(r"<answer>\s*([01])\s*</answer>", text, flags=re.IGNORECASE)
    if match is None:
        return None, None
    reason = text[: match.start()].strip()
    if reason.lower().startswith("reason:"):
        reason = reason[len("reason:") :].strip()
    return int(match.group(1)), reason or None


def can_resume_existing(summary: dict[str, Any] | None, args: argparse.Namespace) -> bool:
    if not isinstance(summary, dict):
        return False
    if summary.get("judge_model") != args.judge_model:
        return False
    config = summary.get("config")
    if not isinstance(config, dict):
        return False
    if config.get("backend") != "openai_compatible_api":
        return False
    if str(config.get("base_url", "")).rstrip("/") != args.base_url.rstrip("/"):
        return False
    return True


def load_existing_valid_judged(output_path: Path, args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if not output_path.exists():
        return {}
    summary, details = read_jsonl(output_path)
    if not can_resume_existing(summary, args):
        return {}
    judged: dict[str, dict[str, Any]] = {}
    for record in details:
        if record.get("model_judge_score") in (0, 1):
            judged[str(record["_id"])] = record
    return judged


def build_summary(
    *,
    args: argparse.Namespace,
    benchmark: str,
    input_summary: dict[str, Any] | None,
    output_path: Path,
    records: list[dict[str, Any]],
    expected_total: int | None = None,
) -> dict[str, Any]:
    total = len(records) if expected_total is None else expected_total
    judged = len(records)
    valid = sum(record.get("model_judge_score") is not None for record in records)
    positive = sum(record.get("model_judge_score") == 1 for record in records)
    negative = sum(record.get("model_judge_score") == 0 for record in records)
    invalid = judged - valid
    pending = max(0, total - judged)
    denom = total or 1
    return {
        "record_type": SUMMARY_RECORD_TYPE,
        "benchmark": benchmark,
        "source_file": str(args.input),
        "output_file": str(output_path),
        "source_summary": input_summary,
        "judge_model": args.judge_model,
        "total": total,
        "judged": judged,
        "pending": pending,
        "model_judge": {
            "positive": positive,
            "negative": negative,
            "judged": judged,
            "valid": valid,
            "invalid": invalid,
            "pending": pending,
            "score_mean": positive / denom,
            "score_percent": positive * 100 / denom,
        },
        "config": {
            "backend": "openai_compatible_api",
            "base_url": args.base_url.rstrip("/"),
            "concurrency": args.concurrency,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
            "retry_base_seconds": args.retry_base_seconds,
            "retry_max_seconds": args.retry_max_seconds,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "checkpoint_every": args.checkpoint_every,
            "limit": args.limit,
        },
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp_path = f.name
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    except Exception:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
        raise


class OpenAICompatibleJudgeClient:
    def __init__(self, args: argparse.Namespace) -> None:
        self.base_url = args.base_url.rstrip("/")
        self.api_key = args.api_key
        self.model = args.judge_model
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_tokens = args.max_tokens
        self.timeout = args.timeout
        self.max_retries = args.max_retries
        self.retry_base_seconds = max(0.0, args.retry_base_seconds)
        self.retry_max_seconds = max(self.retry_base_seconds, args.retry_max_seconds)
        self.session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "OpenAICompatibleJudgeClient":
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        self.session = aiohttp.ClientSession(timeout=timeout)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.session is not None:
            await self.session.close()

    async def complete(self, messages: list[dict[str, str]]) -> str:
        if self.session is None:
            raise RuntimeError("client session is not initialized")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"

        for attempt in range(self.max_retries + 1):
            try:
                async with self.session.post(url, headers=headers, json=payload) as resp:
                    text = await resp.text()
                    if resp.status in RETRYABLE_HTTP_STATUSES and attempt < self.max_retries:
                        await self.sleep_before_retry(attempt)
                        continue
                    if resp.status != 200:
                        raise RuntimeError(f"status={resp.status}, body={text[:1000]}")
                    data = json.loads(text)
                    return extract_message_content(data)
            except RETRYABLE_CLIENT_EXCEPTIONS:
                if attempt >= self.max_retries:
                    raise
                await self.sleep_before_retry(attempt)

        raise RuntimeError("chat completion failed after retry loop")

    async def sleep_before_retry(self, attempt: int) -> None:
        delay = min(self.retry_max_seconds, self.retry_base_seconds * (2**attempt))
        if delay > 0:
            delay *= 0.8 + random.random() * 0.4
            await asyncio.sleep(delay)


def extract_message_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"response missing choices: {str(data)[:1000]}")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise RuntimeError(f"response missing message: {str(data)[:1000]}")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    raise RuntimeError(f"response message content is not text: {str(data)[:1000]}")


def build_error_record(record: dict[str, Any], error: Exception) -> dict[str, Any]:
    try:
        query, ground_truth_candidates, answer = extract_judge_fields(record)
    except Exception:
        query, ground_truth_candidates, answer = "", [], ""
    return {
        **record,
        "model_judge_score": None,
        "model_judge_reason": None,
        "model_judge_parse_error": True,
        "model_judge_raw_output": "",
        "model_judge_error": f"{type(error).__name__}: {error}",
        "model_judge_query": query,
        "model_judge_ground_truth_candidates": ground_truth_candidates,
        "model_judge_answer": answer,
    }


async def judge_one(client: OpenAICompatibleJudgeClient, record: dict[str, Any]) -> dict[str, Any]:
    try:
        messages = build_messages(record)
        raw_judge_output = (await client.complete(messages)).strip()
        judge_score, judge_reason = parse_judge_output(raw_judge_output)
        query, ground_truth_candidates, answer = extract_judge_fields(record)
        return {
            **record,
            "model_judge_score": judge_score,
            "model_judge_reason": judge_reason,
            "model_judge_parse_error": judge_score is None,
            "model_judge_raw_output": raw_judge_output,
            "model_judge_error": None,
            "model_judge_query": query,
            "model_judge_ground_truth_candidates": ground_truth_candidates,
            "model_judge_answer": answer,
        }
    except Exception as exc:
        return build_error_record(record, exc)


async def run_model_judge(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    *,
    on_record: Any | None = None,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(args.concurrency)
    results: list[dict[str, Any] | None] = [None] * len(records)
    progress = tqdm(total=len(records), desc="api model judge", dynamic_ncols=True)

    async with OpenAICompatibleJudgeClient(args) as client:
        async def run_one(index: int, record: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            async with semaphore:
                return index, await judge_one(client, record)

        try:
            tasks = [asyncio.create_task(run_one(index, record)) for index, record in enumerate(records)]
            for task in asyncio.as_completed(tasks):
                index, record = await task
                results[index] = record
                progress.update(1)
                if on_record is not None:
                    on_record(record)
        finally:
            progress.close()

    return [record for record in results if record is not None]


def ordered_judged_records(
    input_details: list[dict[str, Any]],
    judged_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [judged_by_id[str(record["_id"])] for record in input_details if str(record["_id"]) in judged_by_id]


def write_judge_output(
    *,
    args: argparse.Namespace,
    benchmark: str,
    input_summary: dict[str, Any] | None,
    input_details: list[dict[str, Any]],
    output_path: Path,
    judged_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    judged_records = ordered_judged_records(input_details, judged_by_id)
    summary = build_summary(
        args=args,
        benchmark=benchmark,
        input_summary=input_summary,
        output_path=output_path,
        records=judged_records,
        expected_total=len(input_details),
    )
    write_jsonl_atomic(output_path, [summary, *judged_records])
    return summary


async def async_run(args: argparse.Namespace) -> None:
    output_path = args.output or derive_output_path(args.input)
    input_summary, input_details = read_jsonl(args.input)
    benchmark = infer_benchmark(args.input, input_summary)

    if args.limit is not None:
        input_details = input_details[: args.limit]

    existing_judged = {} if args.force else load_existing_valid_judged(output_path, args)
    pending_records = [record for record in input_details if str(record["_id"]) not in existing_judged]
    print(
        f"resume: existing_valid={len(existing_judged)}, "
        f"pending={len(pending_records)}, total={len(input_details)}"
    )

    judged_by_id = dict(existing_judged)
    newly_finished = 0

    def write_checkpoint(record: dict[str, Any]) -> None:
        nonlocal newly_finished
        judged_by_id[str(record["_id"])] = record
        newly_finished += 1
        if args.checkpoint_every and newly_finished % args.checkpoint_every == 0:
            write_judge_output(
                args=args,
                benchmark=benchmark,
                input_summary=input_summary,
                input_details=input_details,
                output_path=output_path,
                judged_by_id=judged_by_id,
            )

    if pending_records:
        new_records = await run_model_judge(
            args,
            pending_records,
            on_record=write_checkpoint if args.checkpoint_every else None,
        )
        judged_by_id.update({str(record["_id"]): record for record in new_records})

    summary = write_judge_output(
        args=args,
        benchmark=benchmark,
        input_summary=input_summary,
        input_details=input_details,
        output_path=output_path,
        judged_by_id=judged_by_id,
    )

    judge_stats = summary["model_judge"]
    print(f"input: {args.input}")
    print(f"benchmark: {benchmark}")
    print(f"output: {output_path}")
    print(f"total: {summary['total']}")
    print(f"judged: {summary['judged']}")
    print(f"pending: {summary['pending']}")
    print(f"model_judge_score=1: {judge_stats['positive']}")
    print(f"model_judge_score=0: {judge_stats['negative']}")
    print(f"valid judge outputs: {judge_stats['valid']}")
    print(f"invalid judge outputs: {judge_stats['invalid']}")
    print(f"model_judge score percent: {judge_stats['score_percent']:.2f}")


def main() -> None:
    asyncio.run(async_run(parse_args()))


if __name__ == "__main__":
    main()
