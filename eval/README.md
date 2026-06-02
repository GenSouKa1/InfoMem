# Evaluation Guide

This document describes how to prepare datasets, run evaluations, and read the
result files under `eval/`. It intentionally focuses on usage and file
interfaces. For implementation details, read the code in `eval/core/` and
`eval/benchmark/`.

## Directory Layout

```text
eval/
  core/
    benchmark.py        # common benchmark runner and JSONL writer
    memagent.py         # shared chunk-wise agent inference wrapper
    backends.py         # OpenAI-compatible client
    schema.py           # EvalSample, EvalResult, MemoryStep
    metrics.py          # shared scoring helpers
    extraction.py       # answer extraction helpers

  benchmark/
    corpusqa.py
    longmemeval.py
    mrcr.py
    ruler-synthetic-qa.py

  dataset/
    BytedTsinghua-SIA/hotpotqa/
    Tongyi-Zhiwen/CorpusQA/
    openai/mrcr/
    xiaowu0162/longmemeval-cleaned/

  outputs/              # generated JSONL result files
  run_eval.sh           # unified evaluation entry
  model_judge.py        # optional local vLLM judge
  model_judge_api.py    # optional API-based judge for semantic scoring
  run_missing_model_judge.sh
  downsample_mrcr_8needle.py
```

The benchmark is inferred from `DATA_FILE` in `run_eval.sh`, so the dataset
path and filename should follow the layout above.

## Dataset Preparation

Place datasets under `eval/dataset/`. The commands below use
`huggingface-cli`; `hfd` or another Hugging Face downloader is also fine as
long as the local directory structure is the same.

```bash
cd /path/to/InfoBotMem

huggingface-cli download Tongyi-Zhiwen/CorpusQA \
  --repo-type dataset \
  --local-dir eval/dataset/Tongyi-Zhiwen/CorpusQA

huggingface-cli download xiaowu0162/longmemeval-cleaned \
  --repo-type dataset \
  --local-dir eval/dataset/xiaowu0162/longmemeval-cleaned

huggingface-cli download openai/mrcr \
  --repo-type dataset \
  --local-dir eval/dataset/openai/mrcr

huggingface-cli download BytedTsinghua-SIA/hotpotqa \
  --repo-type dataset \
  --local-dir eval/dataset/BytedTsinghua-SIA/hotpotqa
```

The optional MRCR downsampled subset is not part of the downloaded dataset. It
is generated locally from `openai/mrcr/8needle/`:

```bash
python eval/downsample_mrcr_8needle.py
```

By default this writes:

```text
eval/dataset/openai/mrcr/8needle_downsample/
```

Expected files:

| Benchmark | Expected data files |
|---|---|
| CorpusQA | `eval/dataset/Tongyi-Zhiwen/CorpusQA/128k_4domains.jsonl`, `1m_4domains.jsonl` |
| LongMemEval | `eval/dataset/xiaowu0162/longmemeval-cleaned/longmemeval_s_cleaned.json`, `longmemeval_m_cleaned.json` |
| MRCR | `eval/dataset/openai/mrcr/8needle/*.parquet`; optional downsampled files generated under `8needle_downsample/` |
| RULER synthetic QA | `eval/dataset/BytedTsinghua-SIA/hotpotqa/eval_qa_1_{LENGTH}.json` |

Notes:

- CorpusQA `128k_4domains.jsonl` and `1m_4domains.jsonl` contain the same
  number of samples in the local release; the longer subset changes the sample
  length.
- LongMemEval `s` and `m` also contain the same number of samples in the local
  release; the `m` subset is much longer. The benchmark script reads the JSON
  file in streaming mode.

## Running Evaluation

The unified entry point is:

```bash
bash eval/run_eval.sh
```

Edit the configuration block at the top of `eval/run_eval.sh`:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

DATA_FILES=(
  "/path/to/InfoBotMem/eval/dataset/Tongyi-Zhiwen/CorpusQA/1m_4domains.jsonl"
  "/path/to/InfoBotMem/eval/dataset/xiaowu0162/longmemeval-cleaned/longmemeval_m_cleaned.json"
)

DEFAULT_MODELS=(
  "/path/to/model_or_checkpoint"
)
```

Common environment variables:

| Variable | Meaning |
|---|---|
| `START_VLLM` | `auto`, `0`, or `1`; reuse or start a local vLLM server |
| `SERVE_PORT` | local vLLM port, default `8000` |
| `VLLM_TP` | tensor parallel size for vLLM |
| `VLLM_MAX_MODEL_LEN` | optional vLLM maximum model length |
| `CHUNK_SIZE` | MemoryAgent context chunk size, default `5000` |
| `CONCURRENCY` | number of concurrent evaluation samples |
| `LIMIT` | run only the first N samples for a smoke test |
| `FORCE=1` | ignore existing output and rerun all samples |
| `SAVE_STEPS=1` | save per-chunk intermediate records |
| `RECORD_PROMPTS=1` | save full prompts inside saved steps |

Single data-file configuration example:

```bash
DATA_FILE=/path/to/InfoBotMem/eval/dataset/Tongyi-Zhiwen/CorpusQA/1m_4domains.jsonl \
MODEL=/path/to/model_or_checkpoint \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_TP=4 \
bash eval/run_eval.sh
```

This only overrides the script configuration for the current run. It does not
overwrite existing result files. Add `FORCE=1` only when you want to ignore
existing results and rerun all samples.

The script infers the benchmark from `DATA_FILE`:

| Path pattern | Benchmark |
|---|---|
| `Tongyi-Zhiwen/CorpusQA/*.jsonl` | `corpusqa` |
| `longmemeval-cleaned/longmemeval_*_cleaned.json` | `longmemeval` |
| `openai/mrcr/8needle_downsample` | `mrcr-8needle_downsample` |
| `hotpotqa/eval_qa_1_{LENGTH}.json` | `ruler-synthetic-qa` |

Default outputs are written to:

```text
eval/outputs/{benchmark}/{model_name}_{data_file_stem}.jsonl
```

When running multiple terminals at the same time, use different ports:

```bash
SERVE_PORT=8001 bash eval/run_eval.sh
```

For long subsets, run a small smoke test first:

```bash
LIMIT=2 bash eval/run_eval.sh
```

## Running LLM-as-Judge

Some datasets, such as CorpusQA, may require semantic answer equivalence rather
than exact string matching. The judge scripts read an evaluation JSONL file and
write a sibling file with the `_model_judge.jsonl` suffix.

API judge example:

```bash
export API_KEY="your_api_key"

python eval/model_judge_api.py \
  --input eval/outputs/corpusqa/model_1m_4domains.jsonl \
  --base-url https://your-openai-compatible-endpoint/v1 \
  --judge-model your-judge-model
```

Local vLLM judge example:

```bash
python eval/model_judge.py \
  --input eval/outputs/corpusqa/model_1m_4domains.jsonl \
  --judge-model /path/to/local/judge/model
```

To process every missing judge file under an output directory, edit the
configuration block in `eval/run_missing_model_judge.sh` and run:

```bash
bash eval/run_missing_model_judge.sh
```

Useful options in that shell script:

| Variable | Meaning |
|---|---|
| `OUTPUTS_DIR` | directory containing original evaluation JSONL files |
| `JUDGE_BACKEND` | `api` for `model_judge_api.py`, or `local` for `model_judge.py` |
| `API_BASE_URL` | OpenAI-compatible API endpoint |
| `API_JUDGE_MODEL` | judge model name |
| `JUDGE_MODEL` | local judge model path when `JUDGE_BACKEND=local` |
| `FILENAME_CONTAINS` | optional filename substring filter, for example `_1m_4domains` |

## Output Format

Each evaluation writes one JSONL file.

```text
line 1      summary record
line 2..N   detail records, one per evaluated sample
```

A summary record contains fields such as:

```json
{
  "record_type": "summary",
  "benchmark": "corpusqa",
  "data_file": "1m_4domains.jsonl",
  "model": "/path/to/model",
  "tokenizer": "/path/to/tokenizer",
  "total": 329,
  "failed": 0,
  "completed": 329,
  "expected_total": 329,
  "pending": 0,
  "partial": false,
  "metrics_avg": {},
  "metrics_percent": {},
  "config": {}
}
```

A detail record usually contains:

```json
{
  "record_type": "detail",
  "_id": "0",
  "query": "...",
  "ground_truth": ["..."],
  "model_answer": "...",
  "response": "...",
  "pred": "...",
  "memory": "...",
  "usage": {
    "original_context_tokens": 0,
    "used_context_tokens": 0,
    "chunk_size": 5000,
    "num_chunks": 0
  },
  "error": null
}
```

If `SAVE_STEPS=1`, detail records also include `steps`, which can be large.
For normal full evaluations, keep `SAVE_STEPS=0` and `RECORD_PROMPTS=0`.

The writer uses atomic file replacement and supports resume:

- existing successful detail records are reused;
- records with a non-empty `error` field are retried;
- checkpoint writes include `expected_total`, `pending`, and `partial` in the
  summary record.
