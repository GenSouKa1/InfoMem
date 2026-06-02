# InfoMem

InfoMem is a training and evaluation repository for long-context chunk-wise memory agents. The codebase supports recurrent rollout, verl-style GRPO training, final-memory reward shaping and long-context evaluation utilities.

Chunk-wise memory agents process long documents by reading chunks sequentially, updating a compact memory, and answering from the accumulated memory. This repository provides the training code, evaluation scripts, and analysis utilities used for InfoMem experiments.

## Features

- Recurrent memory-agent rollout for long-context tasks.
- GRPO-style reinforcement learning training pipeline.
- InfoMem final-memory reward shaping for answer-relevant memory quality.


## Environment

Recommended environment: Python >= 3.10, CUDA 12.8-compatible NVIDIA driver.

Install dependencies:

```bash
pip install -r requirements.txt
```

vLLM is pinned to `0.8.2` in this repository. For Qwen2.5-family models, vLLM 0.8.2 can raise a `token out of vocabulary` error because the model `config.json` may reserve extra vocabulary ids beyond the tokenizer's maximum token id. Since the vLLM version is fixed for this codebase, patch the installed vLLM source after dependency installation:

```python
# site-packages/vllm/engine/llm_engine.py
# Replace:
if max_input_id > tokenizer.max_token_id:
    ...

# With:
if max_input_id > max(tokenizer.max_token_id, self.model_config.get_vocab_size() - 1):
    ...
```

The exact `site-packages` path depends on your Python environment. The affected file is the v0 engine implementation, `vllm/engine/llm_engine.py`.

## Models and Data

Large model weights, datasets, and checkpoints are not included in this repository. Prepare them separately and point the launch scripts to local paths.

Common environment variables:

```bash
export PROJ_ROOT=/path/to/output/root
export DATASET_ROOT=/path/to/datasets
export MODELROOT=/path/to/models
```

To prepare the default HotpotQA files used by the training examples, download the dataset to the repository-level `hotpotqa/` directory:

```bash
cd /path/to/InfoBotMem
huggingface-cli download BytedTsinghua-SIA/hotpotqa \
  --repo-type dataset \
  --local-dir hotpotqa

export DATASET_ROOT=$(pwd)
```

After downloading the training data, create the downsampled training split used by the example training script. The paper setting uses `n=64, i=1`:

```bash
python hotpotqa/downsample_parquet.py \
  --path hotpotqa/hotpotqa_train_32k.parquet \
  --n 64 \
  --i 1
```

The example InfoMem/memory-agent scripts expect HotpotQA-style parquet files such as:

```text
${DATASET_ROOT}/hotpotqa/hotpotqa_train_32k_downSampled_n64_i1.parquet
${DATASET_ROOT}/hotpotqa/hotpotqa_dev.parquet
```

Offline evaluation datasets are organized under `eval/dataset/`. You can also pass external dataset paths to the evaluation scripts.

## Training

Training is launched through shell scripts that override Hydra configuration values for `verl.trainer.main_ppo`.

Example:

```bash
bash run_memory_7B.sh
```

Before running, edit the launch script or export the required paths:

```bash
PROJ_ROOT=/path/to/output/root
DATASET_ROOT=/path/to/datasets
MODEL_PATH=/path/to/model-or-hf-id
```

Core configuration is defined in:

```text
verl/trainer/config/ppo_trainer.yaml
```

Important configuration groups include:

- `data`: train/validation files, batch size, truncation, context fields.
- `recurrent`: memory-agent mode and recurrent rollout settings.
- `actor_rollout_ref`: actor, rollout backend, FSDP, vLLM, and reference log-prob settings.
- `algorithm`: advantage estimator, KL control, and InfoMem/reward-related options.
- `trainer`: logging, validation frequency, checkpoints, and distributed resources.

For multi-node training, start or attach to a Ray cluster before launching the trainer, and set `trainer.nnodes` and `trainer.n_gpus_per_node` consistently with the allocated resources.

## Evaluation

Offline evaluation is implemented under:

```text
eval/
```

Please see the documentation in `eval/` for dataset layout, supported benchmarks, running commands, output format, and optional LLM-as-judge scoring.

## Synthetic Context Discrimination with Hallucinated Evidence

Additional Hallucinated Evidence experiments in paper sec 5.1 are provided under `Minimum_InfoBot_Exp/Memory_rerank/`. Please see the documentation in that directory for details.

## Trajectory Logs

When recurrent training is enabled, trajectory records can be dumped as JSONL files:

```text
<experiment_dir>/train_sequence/<step>.jsonl
<experiment_dir>/validate_sequence/<step>.jsonl
```

Each line is one saved trajectory, including the original query, ground truth, final response, per-turn prompts/responses, and optional reward details.

Useful log inspection script:

```bash
python scripts/trajectory_logs/count_query_in_memory.py
```

Edit `SEQUENCE_DIRS` inside the script to compare one or more saved trajectory directories.


## License

This project is released under the Apache License 2.0. See [LICENSE](LICENSE) for details. Attribution notices are provided in [Notice.txt](Notice.txt).

## Acknowledgements

This repository builds on the verl training stack and integrates common open-source components such as Ray, PyTorch, Transformers, vLLM, and related distributed training/runtime libraries. The chunk-wise inference and training logic was developed based on [MemAgent](https://github.com/BytedTsinghua-SIA/MemAgent).
