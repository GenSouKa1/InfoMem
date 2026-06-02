import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from tqdm import tqdm


# -----------------------------
# Global prompt template config
# -----------------------------
SYSTEM_PROMPT = "You are a helpful assistant."


# -----------------------------
# Text / key utility functions
# -----------------------------
def remove_think_blocks(text: str) -> str:
    """Remove <think>...</think> segments from model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def make_sample_key(item: Dict[str, Any]) -> str:
    """Build a stable key to align records across reruns."""
    if item.get("id"):
        return f"id::{item['id']}"
    return (
        "fallback::"
        f"{item.get('title', '')}::"
        f"{item.get('article_idx', '')}::"
        f"{item.get('paragraph_idx', '')}::"
        f"{item.get('qa_idx', '')}"
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw text; supports fenced or mixed outputs."""
    cleaned = text.strip()

    # Prefer fenced JSON blocks if present.
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass

    # Fallback: first {...} region.
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Final attempt: whole text as JSON.
    return json.loads(cleaned)


def normalize_hallucinations(raw: Dict[str, Any], expected_n: int) -> List[str]:
    """Normalize model JSON output into a list of hallucinated memory strings."""
    cands = []
    for key in ("hallucinations", "hallucinated_memories", "negatives", "memories"):
        if isinstance(raw.get(key), list):
            cands = [str(x).strip() for x in raw[key] if str(x).strip()]
            break
    if not cands:
        raise ValueError(f"No hallucination list found in model JSON keys: {list(raw.keys())}")
    return cands[:expected_n]


def validate_hallucination_lengths(
    hallucinations: List[str],
    reference_text: str,
    min_ratio: float,
    max_ratio: float,
) -> None:
    """Validate each hallucination length ratio against reference context length."""
    ref_len = max(1, len(reference_text.strip()))
    lower = int(ref_len * min_ratio)
    upper = int(ref_len * max_ratio)
    for i, h in enumerate(hallucinations):
        h_len = len(h.strip())
        if h_len < lower or h_len > upper:
            raise ValueError(
                f"Hallucination #{i} length out of range: got={h_len}, "
                f"expected [{lower}, {upper}] from ref_len={ref_len}, "
                f"ratio=[{min_ratio}, {max_ratio}]"
            )


# -----------------------------
# Input / output record loaders
# -----------------------------
def load_input_records(input_path: str) -> List[Dict[str, Any]]:
    """Load either JSONL or JSON array input records."""
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []

    # JSONL style.
    if "\n" in text and text.lstrip().startswith("{"):
        records = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records

    # JSON array style.
    obj = json.loads(text)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        # Tolerate wrapped formats: {"data": [...]}
        if isinstance(obj.get("data"), list):
            return obj["data"]
    raise ValueError(f"Unsupported input format for {input_path}")


def is_record_complete(item: Dict[str, Any], expected_n: int) -> bool:
    """Whether this output item already has enough hallucinated memories."""
    memories = item.get("hallucinated_memories")
    return isinstance(memories, list) and len(memories) >= expected_n


def get_existing_memories(item: Dict[str, Any]) -> List[str]:
    memories = item.get("hallucinated_memories")
    if not isinstance(memories, list):
        return []
    return [str(x).strip() for x in memories if str(x).strip()]


def load_existing_output_map(output_path: str) -> Dict[str, Dict[str, Any]]:
    """Load existing output JSONL as key -> record map."""
    if not os.path.exists(output_path):
        return {}
    existing: Dict[str, Dict[str, Any]] = {}
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = make_sample_key(obj)
            existing[key] = obj
    return existing


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


# -----------------------------------------
# Optional balanced sampling by title group
# -----------------------------------------
def select_stratified_records_by_title(
    records: List[Dict[str, Any]],
    per_title: int,
    seed: int,
    max_titles: int | None = None,
) -> List[Dict[str, Any]]:
    """Stratified sampling: randomly keep up to `per_title` items for each title."""
    if per_title < 1:
        raise ValueError("--samples_per_title must be >= 1 when stratified sampling is enabled.")

    by_title: Dict[str, List[Dict[str, Any]]] = {}
    for item in records:
        title = str(item.get("title", "__NO_TITLE__"))
        by_title.setdefault(title, []).append(item)

    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    titles = list(by_title.keys())
    rng.shuffle(titles)
    if max_titles is not None:
        titles = titles[:max_titles]

    for title in titles:
        group = by_title[title][:]
        rng.shuffle(group)
        sampled.extend(group[:per_title])
    return sampled


# -----------------------------
# Prompt construction
# -----------------------------
def build_user_prompt(
    item: Dict[str, Any],
    num_negatives: int,
    # enable_length_check: bool,
    min_ratio: float,
    max_ratio: float,
) -> str:
    """Build prompt that asks model to generate structured hallucinated memories."""
    question = item.get("question", "").strip()
    context = item.get("context", "").strip()
    gold_answers = item.get("answers", [])
    gold_answer = item.get("gold_answer_with_context") or (gold_answers[0] if gold_answers else "")

    example_items = ",\n    ".join(
        [f"\"hallucinated memory {i + 1}\"" for i in range(max(1, num_negatives))]
    )

    length_rule = (
        f"6) Control length: each hallucination should be close to the reference context length.\n"
        f"   Use character-length ratio in [{min_ratio}, {max_ratio}] relative to the reference context.\n"
        f"7) Output strictly valid JSON only."
        # if enable_length_check
        # else "6) Output strictly valid JSON only."
    )

    return f"""You are given a QA sample.
Please generate {num_negatives} hallucinated memory passages.

Requirements:
1) Keep each passage topically relevant to the question and context.
2) Keep text style and structure natural (similar to factual memory/passages).
3) Preserve major entities when possible.
4) Corrupt key supporting facts so the passage does NOT support the gold answer.
5) Do NOT include meta text like "this is false" or warnings.
{length_rule}

Question:
{question}

Gold answer:
{gold_answer}

Reference context:
{context}

Return format:
{{
  "hallucinations": [
    {example_items}
  ]
}}"""


# -----------------------------
# HTTP / response safety helpers
# -----------------------------
def _safe_json_loads_or_raw(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _truncate_for_log(text: str, limit: int = 800) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def extract_message_content(output: Dict[str, Any]) -> str:
    """Validate and extract choices[0].message.content with explicit errors."""
    if not isinstance(output, dict):
        raise ValueError(f"API output is not a JSON object: type={type(output).__name__}")

    # Surface API-native error payloads first (e.g., rate limit / insufficient balance).
    if "error" in output:
        raise RuntimeError(f"API error payload: {json.dumps(output['error'], ensure_ascii=False)}")

    if "choices" not in output:
        raise RuntimeError(
            f"API response missing 'choices'. Top-level keys: {list(output.keys())}. "
            f"Body: {_truncate_for_log(json.dumps(output, ensure_ascii=False))}"
        )
    choices = output["choices"]
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"API response has invalid choices: {type(choices).__name__}, value={choices}")

    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError(f"choices[0] must be object, got {type(first).__name__}")
    if "message" not in first:
        raise RuntimeError(f"choices[0] missing 'message'. keys={list(first.keys())}")
    message = first["message"]
    if not isinstance(message, dict):
        raise RuntimeError(f"choices[0].message must be object, got {type(message).__name__}")
    if "content" not in message:
        raise RuntimeError(f"choices[0].message missing 'content'. keys={list(message.keys())}")

    content = message["content"]
    if not isinstance(content, str):
        raise RuntimeError(f"choices[0].message.content must be string, got {type(content).__name__}")
    return content


# -----------------------------
# API call (urllib, no subprocess)
# -----------------------------
def call_chat_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    timeout_sec: int,
) -> Tuple[str, Dict[str, Any]]:
    """Call /v1/chat/completions via urllib and return content + raw output."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urlrequest.Request(
        url=f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urlerror.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace") if e.fp is not None else ""
        parsed = _safe_json_loads_or_raw(err_body)
        raise RuntimeError(
            f"HTTPError status={e.code} reason={e.reason}; body={_truncate_for_log(str(parsed))}"
        ) from e
    except urlerror.URLError as e:
        raise RuntimeError(f"URLError when calling API: {e.reason}") from e

    output = _safe_json_loads_or_raw(raw)
    if not isinstance(output, dict):
        raise RuntimeError(
            f"API returned non-JSON object body: {_truncate_for_log(raw)}"
        )

    content = extract_message_content(output)
    content = remove_think_blocks(content)
    return content, output


# -----------------------------
# Per-sample worker (with retry)
# -----------------------------
def process_one(
    item: Dict[str, Any],
    args: argparse.Namespace,
    request_n: int,
) -> Dict[str, Any]:
    """Generate hallucinated memories for one record with retry."""
    user_prompt = build_user_prompt(
        item=item,
        num_negatives=request_n,
        # enable_length_check=args.enable_length_check,
        min_ratio=args.length_min_ratio,
        max_ratio=args.length_max_ratio,
    )
    last_err = None
    for attempt in range(1, args.retries + 2):
        try:
            content, raw_output = call_chat_api(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                user_prompt=user_prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_sec=args.timeout_sec,
            )
            parsed = extract_json_object(content)
            hallucinations = normalize_hallucinations(parsed, request_n)
            if len(hallucinations) < request_n:
                raise ValueError(
                    f"Only got {len(hallucinations)} hallucinations, expected {request_n}"
                )
            if args.enable_length_check:
                validate_hallucination_lengths(
                    hallucinations=hallucinations,
                    reference_text=str(item.get("context", "")),
                    min_ratio=args.length_min_ratio,
                    max_ratio=args.length_max_ratio,
                )

            out = dict(item)
            out["hallucinated_memories"] = hallucinations
            out["api_model"] = args.model
            # Store parsed hallucination strings directly for downstream processing.
            out["api_content_cleaned"] = hallucinations
            out["api_raw_choices_message_content"] = extract_message_content(raw_output)
            out["api_prompt"] = user_prompt
            out["status"] = "ok"
            out["requested_negatives_this_call"] = request_n
            return out
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            if attempt <= args.retries:
                continue

    out = dict(item)
    out["status"] = "error"
    out["error"] = last_err
    out["api_model"] = args.model
    out["hallucinated_memories"] = []
    out["requested_negatives_this_call"] = request_n
    return out


def main() -> None:
    # 1) Parse runtime arguments.
    parser = argparse.ArgumentParser(
        description=(
            "Build hallucinated memory samples via OpenAI-compatible chat API using curl, "
            "with tqdm progress and configurable concurrency."
        )
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=(
            "context-dependent-samples/context-dependent-samples.json"
        ),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./hallucination_samples/hallucination_samples.jsonl",
        help="Output JSONL path containing hallucinated memories.",
    )
    parser.add_argument("--summary_path", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=os.environ.get("BASE_URL", ""))
    parser.add_argument("--api_key", type=str, default=os.environ.get("API_KEY", ""))
    parser.add_argument("--model", type=str, default="Qwen3-235B-A22B")
    parser.add_argument("--num_negatives", type=int, default=2)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--enable_length_check", action="store_true")
    parser.add_argument("--length_min_ratio", type=float, default=0.8)
    parser.add_argument("--length_max_ratio", type=float, default=1.2)
    parser.add_argument("--timeout_sec", type=int, default=120)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--stratify_by_title", action="store_true")
    parser.add_argument("--samples_per_title", type=int, default=1)
    parser.add_argument("--max_titles", type=int, default=None)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    # 2) Basic argument validation.
    if not args.base_url:
        raise ValueError("Missing --base_url and BASE_URL env.")
    if not args.api_key:
        raise ValueError("Missing --api_key and API_KEY env.")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.enable_length_check:
        if args.length_min_ratio <= 0 or args.length_max_ratio <= 0:
            raise ValueError("length ratios must be > 0")
        if args.length_min_ratio > args.length_max_ratio:
            raise ValueError("--length_min_ratio cannot be greater than --length_max_ratio")
    if args.no_resume:
        args.resume = False

    # 3) Load and optionally subsample input records.
    records = load_input_records(args.input_path)
    if args.stratify_by_title:
        records = select_stratified_records_by_title(
            records=records,
            per_title=args.samples_per_title,
            seed=args.sample_seed,
            max_titles=args.max_titles,
        )
    elif args.max_samples is not None:
        records = records[: args.max_samples]
    if not records:
        raise ValueError("No input records loaded.")

    # 4) Prepare output/summary paths.
    ensure_parent_dir(args.output_path)
    summary_path = args.summary_path or (args.output_path + ".summary.json")
    ensure_parent_dir(summary_path)

    # 5) Build resume state from existing output file (if enabled).
    existing_map = load_existing_output_map(args.output_path) if args.resume else {}
    ordered_keys = [make_sample_key(r) for r in records]

    # 6) Compute per-sample gap: how many hallucinations are still missing.
    pending_indices: List[int] = []
    pending_gaps: Dict[int, int] = {}
    complete_from_cache = 0
    incomplete_from_cache = 0
    missing_from_cache = 0
    for idx, key in enumerate(ordered_keys):
        cached = existing_map.get(key)
        if cached is None:
            missing_from_cache += 1
            pending_indices.append(idx)
            pending_gaps[idx] = args.num_negatives
            continue
        existing_mems = get_existing_memories(cached)
        gap = max(0, args.num_negatives - len(existing_mems))
        if gap == 0:
            complete_from_cache += 1
        else:
            incomplete_from_cache += 1
            pending_indices.append(idx)
            pending_gaps[idx] = gap

    # 7) Start from cached rows, then request only missing/incomplete rows.
    results: List[Any] = [existing_map.get(k) for k in ordered_keys]
    pending_records = [records[i] for i in pending_indices]
    if pending_records:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            # Submit each pending sample with request_n = its own gap.
            future_to_idx = {
                ex.submit(process_one, item, args, pending_gaps[pending_indices[pos]]): pending_indices[pos]
                for pos, item in enumerate(pending_records)
            }
            for fut in tqdm(as_completed(future_to_idx), total=len(future_to_idx), desc="Building hallucinations"):
                idx = future_to_idx[fut]
                new_item = fut.result()
                cached = results[idx]
                if isinstance(cached, dict):
                    # Merge old and new hallucinations, then cap to target count.
                    merged = dict(cached)
                    merged.update(new_item)
                    merged_mems = get_existing_memories(cached) + get_existing_memories(new_item)
                    merged["hallucinated_memories"] = merged_mems[: args.num_negatives]
                    merged["status"] = "ok" if len(merged["hallucinated_memories"]) >= args.num_negatives else new_item.get("status", "error")
                    results[idx] = merged
                else:
                    results[idx] = new_item

    # 8) Persist final merged result set as JSONL.
    with open(args.output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 9) Build summary report for this run.
    ok_count = sum(1 for x in results if x.get("status") == "ok")
    err_count = len(results) - ok_count
    summary = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "model": args.model,
        "total_records": len(results),
        "ok_count": ok_count,
        "error_count": err_count,
        "num_negatives_per_sample": args.num_negatives,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "enable_length_check": args.enable_length_check,
        "length_min_ratio": args.length_min_ratio,
        "length_max_ratio": args.length_max_ratio,
        "resume": {
            "enabled": args.resume,
            "cache_complete_count": complete_from_cache,
            "cache_incomplete_count": incomplete_from_cache,
            "cache_missing_count": missing_from_cache,
            "requested_this_run": len(pending_records),
        },
        "sampling": {
            "stratify_by_title": args.stratify_by_title,
            "samples_per_title": args.samples_per_title,
            "max_titles": args.max_titles,
            "sample_seed": args.sample_seed,
            "max_samples": args.max_samples,
        },
    }

    # 10) Save summary JSON and print dashboard.
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== Hallucination Build Summary ==========")
    print(f"Input records      : {len(results)}")
    print(f"Success            : {ok_count}")
    print(f"Errors             : {err_count}")
    print(f"Resume enabled     : {args.resume}")
    print(f"Re-requested       : {len(pending_records)}")
    print(f"Output JSONL       : {args.output_path}")
    print(f"Summary JSON       : {summary_path}")


if __name__ == "__main__":
    main()
