from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "eval" / "dataset" / "openai" / "mrcr" / "8needle"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "dataset" / "openai" / "mrcr" / "8needle_downsample"
DEFAULT_FRACTION = 1 / 8
DEFAULT_SEED = 42
REQUIRED_COLUMNS = {
    "prompt",
    "answer",
    "random_string_to_prepend",
    "n_needles",
    "desired_msg_index",
    "total_messages",
    "n_chars",
    "date_added",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Downsample MRCR 8needle parquet shards.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fraction", type=float, default=DEFAULT_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true", help="Overwrite existing downsampled parquet files.")
    return parser.parse_args()


def parquet_paths(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"input dir does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"input path is not a directory: {input_dir}")
    paths = sorted(input_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files found in {input_dir}")
    return paths


def sample_count(total: int, fraction: float) -> int:
    if not 0 < fraction <= 1:
        raise ValueError("--fraction must be in (0, 1].")
    return max(1, min(total, round(total * fraction)))


def validate_mrcr_frame(df: pd.DataFrame, path: Path) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    bad_n_needles = sorted(set(int(value) for value in df["n_needles"].dropna().unique() if int(value) != 8))
    if bad_n_needles:
        raise ValueError(f"{path} contains non-8needle rows: {bad_n_needles}")

    for row_index, prompt in df["prompt"].head(5).items():
        messages = json.loads(prompt) if isinstance(prompt, str) else prompt
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{path} row {row_index} has invalid prompt messages")
        last_message = messages[-1]
        if not isinstance(last_message, dict) or not str(last_message.get("content", "")).strip():
            raise ValueError(f"{path} row {row_index} has invalid query message")


def atomic_write_parquet(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".parquet",
            prefix=f".{output_path.name}.",
            dir=output_path.parent,
            delete=False,
        ) as f:
            temp_path = f.name
        df.to_parquet(temp_path, index=False)
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
        raise


def atomic_write_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            suffix=".json.tmp",
            prefix=f".{output_path.name}.",
            dir=output_path.parent,
            delete=False,
        ) as f:
            temp_path = f.name
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
        raise


def main() -> None:
    args = parse_args()
    paths = parquet_paths(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    existing_outputs = sorted(args.output_dir.glob("*.parquet"))
    if existing_outputs and not args.force:
        raise FileExistsError(
            f"{args.output_dir} already contains parquet files; rerun with --force to overwrite generated shards."
        )

    summary: dict[str, Any] = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "fraction": args.fraction,
        "seed": args.seed,
        "total_input_samples": 0,
        "total_output_samples": 0,
        "total_input_n_chars": 0,
        "total_output_n_chars": 0,
        "shards": [],
    }

    for shard_id, input_path in enumerate(paths):
        df = pd.read_parquet(input_path)
        validate_mrcr_frame(df, input_path)
        n = sample_count(len(df), args.fraction)
        sampled = df.sample(n=n, random_state=args.seed + shard_id).sort_index()
        selected_indices = [int(index) for index in sampled.index]
        sampled = sampled.assign(original_row_index=selected_indices)
        sampled = sampled.reset_index(drop=True)

        output_path = args.output_dir / f"{input_path.stem}_downsample.parquet"
        atomic_write_parquet(sampled, output_path)

        input_n_chars = int(df["n_chars"].sum()) if "n_chars" in df.columns else None
        output_n_chars = int(sampled["n_chars"].sum()) if "n_chars" in sampled.columns else None
        summary["total_input_samples"] += int(len(df))
        summary["total_output_samples"] += int(len(sampled))
        if input_n_chars is not None:
            summary["total_input_n_chars"] += input_n_chars
        if output_n_chars is not None:
            summary["total_output_n_chars"] += output_n_chars
        summary["shards"].append(
            {
                "input_file": input_path.name,
                "output_file": output_path.name,
                "input_samples": int(len(df)),
                "output_samples": int(len(sampled)),
                "input_n_chars": input_n_chars,
                "output_n_chars": output_n_chars,
                "selected_original_row_indices": selected_indices,
            }
        )

    atomic_write_json(summary, args.output_dir / "downsample_summary.json")

    print(f"input_dir: {args.input_dir}")
    print(f"output_dir: {args.output_dir}")
    print(f"fraction: {args.fraction}")
    print(f"samples: {summary['total_input_samples']} -> {summary['total_output_samples']}")
    print(f"n_chars: {summary['total_input_n_chars']} -> {summary['total_output_n_chars']}")


if __name__ == "__main__":
    main()
