from __future__ import annotations

# Example:
#   python model_judge.py --input outputs/longmemeval/result.jsonl

import argparse
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


DEFAULT_JUDGE_MODEL = ()
SUMMARY_RECORD_TYPE = "summary"
DETAIL_RECORD_TYPE = "detail"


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
    parser = argparse.ArgumentParser(description="Run an LLM-as-judge pass over an eval JSONL result file.")
    parser.add_argument("--input", type=Path, required=True, help="Eval result JSONL file.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing judge output file.")
    return parser.parse_args()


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


def build_prompt(tokenizer: Any, record: dict[str, Any]) -> str:
    query, ground_truth_candidates, answer = extract_judge_fields(record)
    user_prompt = USER_TEMPLATE.format(
        query=query,
        ground_truth_candidates="\n".join(f"- {item}" for item in ground_truth_candidates),
        answer=answer,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_judge_output(text: str) -> tuple[int | None, str | None]:
    match = re.search(r"<answer>\s*([01])\s*</answer>", text, flags=re.IGNORECASE)
    if match is None:
        return None, None
    reason = text[: match.start()].strip()
    if reason.lower().startswith("reason:"):
        reason = reason[len("reason:") :].strip()
    return int(match.group(1)), reason or None


def parse_binary_score(text: str) -> int | None:
    score, _ = parse_judge_output(text)
    return score


def parse_judge_reason(text: str) -> str | None:
    _, reason = parse_judge_output(text)
    return reason


def has_judge_parse_error(text: str) -> bool:
    score, _ = parse_judge_output(text)
    return score is None


def can_resume_existing(summary: dict[str, Any] | None, args: argparse.Namespace) -> bool:
    if not isinstance(summary, dict):
        return False
    if summary.get("judge_model") != args.judge_model:
        return False
    config = summary.get("config")
    if not isinstance(config, dict):
        return False
    if config.get("backend") == "openai_compatible_api":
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
) -> dict[str, Any]:
    total = len(records)
    judged = len(records)
    valid = sum(record.get("model_judge_score") is not None for record in records)
    positive = sum(record.get("model_judge_score") == 1 for record in records)
    negative = sum(record.get("model_judge_score") == 0 for record in records)
    invalid = judged - valid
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
        "pending": 0,
        "model_judge": {
            "positive": positive,
            "negative": negative,
            "judged": judged,
            "valid": valid,
            "invalid": invalid,
            "pending": 0,
            "score_mean": positive / denom,
            "score_percent": positive * 100 / denom,
        },
        "config": {
            "backend": "local_vllm",
            "tensor_parallel_size": args.tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_tokens": args.max_tokens,
            "dtype": args.dtype,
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


def run_model_judge(args: argparse.Namespace, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from tqdm import tqdm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.judge_model, trust_remote_code=True)
    prompts = [build_prompt(tokenizer, record) for record in records]

    llm = LLM(
        model=args.judge_model,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
    )

    judged: list[dict[str, Any]] = []
    
    # vLLM natively supports continuous batching and displays its own progress bar.
    # Passing all prompts at once maximizes GPU throughput and eliminates scheduling bubbles.
    outputs = llm.generate(prompts, sampling_params)

    for record, output in zip(records, outputs, strict=True):
        raw_judge_output = output.outputs[0].text.strip()
        judge_score, judge_reason = parse_judge_output(raw_judge_output)
        query, ground_truth_candidates, answer = extract_judge_fields(record)
        judged.append(
            {
                **record,
                "model_judge_score": judge_score,
                "model_judge_reason": judge_reason,
                "model_judge_parse_error": judge_score is None,
                "model_judge_raw_output": raw_judge_output,
                "model_judge_query": query,
                "model_judge_ground_truth_candidates": ground_truth_candidates,
                "model_judge_answer": answer,
            }
        )
    return judged


def run(args: argparse.Namespace) -> None:
    output_path = args.output or derive_output_path(args.input)
    input_summary, input_details = read_jsonl(args.input)
    benchmark = infer_benchmark(args.input, input_summary)
    if output_path.exists() and args.force:
        existing_judged = {}
    else:
        existing_judged = load_existing_valid_judged(output_path, args)

    if args.limit is not None:
        input_details = input_details[: args.limit]

    judged_records: list[dict[str, Any]] = []
    pending_records: list[dict[str, Any]] = []
    for record in input_details:
        existing = existing_judged.get(str(record["_id"]))
        if existing is not None:
            judged_records.append(existing)
        else:
            pending_records.append(record)
    print(
        f"resume: existing_valid={len(existing_judged)}, "
        f"pending={len(pending_records)}, total={len(input_details)}"
    )

    if pending_records:
        judged_records.extend(run_model_judge(args, pending_records))

    summary = build_summary(
        args=args,
        benchmark=benchmark,
        input_summary=input_summary,
        output_path=output_path,
        records=judged_records,
    )
    write_jsonl_atomic(output_path, [summary, *judged_records])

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


if __name__ == "__main__":
    run(parse_args())
