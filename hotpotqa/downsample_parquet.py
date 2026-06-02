#!/usr/bin/env python3
"""Downsample a parquet dataset by taking the i-th sample from every n samples.

Rule:
    Rows are counted starting from 0.
    Keep a row if (row_index - 1) % n == (i - 1).

Dependencies:
    pip install pyarrow tqdm

Usage:
    python hotpotqa/downsample_parquet.py \
        --path hotpotqa/hotpotqa_train_32k.parquet \
        --n 4 \
        --i 1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def default_output_path(input_path: Path, n: int, i: int) -> Path:
    return input_path.with_name(f"{input_path.stem}_downSampled_n{n}_i{i}{input_path.suffix}")


def downsample_parquet(path: Path, n: int, i: int, output_path: Path, batch_size: int) -> None:
    parquet_file = pq.ParquetFile(path)
    total_rows = parquet_file.metadata.num_rows
    total_batches = math.ceil(total_rows / batch_size)
    selected_rows = 0
    row_idx = 0
    target_mod = i - 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pq.ParquetWriter(output_path, parquet_file.schema_arrow) as writer:
        for batch in tqdm(
            parquet_file.iter_batches(batch_size=batch_size),
            total=total_batches,
            desc=f"Downsampling n={n}, i={i}",
            unit="batch",
        ):
            local_indices: list[int] = []
            for local_idx in range(batch.num_rows):
                if row_idx % n == target_mod:
                    local_indices.append(local_idx)
                row_idx += 1

            if not local_indices:
                continue

            filtered_batch = batch.take(pa.array(local_indices, type=pa.int64()))
            writer.write_batch(filtered_batch)
            selected_rows += filtered_batch.num_rows

    print(f"Input file: {path}")
    print(f"Output file: {output_path}")
    print(f"Downsample rule: keep the {i}-th sample from every {n} samples")
    print(f"Input rows: {total_rows:,}")
    print(f"Output rows: {selected_rows:,}")
    if total_rows > 0:
        print(f"Kept ratio: {selected_rows / total_rows:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Downsample a parquet dataset deterministically.")
    parser.add_argument("--path", type=Path, required=True, help="Path to the input parquet file.")
    parser.add_argument("--n", type=int, required=True, help="Compression ratio. Keep 1 row from every n rows.")
    parser.add_argument("--i", type=int, required=True, help="1-based position to keep within each group of n rows.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Path to the output parquet file. Default: auto-generated in the same directory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Number of rows per batch while streaming the parquet file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.path.exists():
        raise FileNotFoundError(f"Parquet file not found: {args.path}")
    if args.n <= 0:
        raise ValueError("--n must be a positive integer.")
    if args.i <= 0:
        raise ValueError("--i must be a positive integer.")
    if args.i > args.n:
        raise ValueError("--i must be less than or equal to --n.")

    output_path = args.output_path or default_output_path(args.path, args.n, args.i)
    downsample_parquet(
        path=args.path,
        n=args.n,
        i=args.i,
        output_path=output_path,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
