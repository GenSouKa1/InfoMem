# Hallucination Rerank Reproduction Guide

Commands below assume the current working directory is the repository root.

## Files

```text
Memory_rerank/
  main_evaluator_hallucination.py        # evaluator
  scorers/
    mi_scorer.py                         # MI scorer
    attention_scorer.py                  # attention scorers
    embedding_scorer.py                  # embedding scorers
    base_scorer.py                       # shared prompt builders
  utils/
    metrics.py                           # rank, MRR, Hits@k
  SQuAD/
    filter_memory_dependent_samples_vllm.py
    build_hallucinated_memories_via_api.py
    context-dependent-samples/
    hallucination-samples/
    SQuAD/                               # SQuAD dataset
```

## Hallucination Samples

### Option A: Use Released Hallucination Samples

If `SQuAD/hallucination-samples/hallucination_samples.jsonl` is already provided, skip directly to evaluation.

### Option B: Rebuild Samples From SQuAD

This section is only needed if you want to reconstruct the hallucinated samples yourself instead of using the released `hallucination_samples.jsonl`.

#### 1. Filter Context-Dependent Samples

```bash
cd Minimum_InfoBot_Exp/Memory_rerank/SQuAD

python filter_memory_dependent_samples_vllm.py \
  --input_path /path/to/SQuAD/raw/dev-v2.0.json \
  --output_path ./context-dependent-samples/context-dependent-samples.json \
  --summary_path ./context-dependent-samples/summary.json \
  --model /path/to/evaluation/model \
  --tensor_parallel_size 4 \
  --temperature 0.0 \
  --top_p 1.0 \
  --max_tokens 32
```

Output:

```text
SQuAD/context-dependent-samples/context-dependent-samples.json
SQuAD/context-dependent-samples/summary.json
```

#### 2. Generate Hallucinated Memories

Set API environment variables:

```bash
export BASE_URL="https://your-openai-compatible-endpoint"
export API_KEY="your_api_key"
```

Run:

```bash
cd Minimum_InfoBot_Exp/Memory_rerank/SQuAD

python build_hallucinated_memories_via_api.py \
  --input_path ./context-dependent-samples/context-dependent-samples.json \
  --output_path ./hallucination-samples/hallucination_samples.jsonl \
  --summary_path ./hallucination-samples/hallucination_samples.jsonl.summary.json \
  --model your-api-model-name \
  --num_negatives 2 \
  --max_tokens 2048 \
  --temperature 0.5 \
  --concurrency 8 \
  --enable_length_check \
  --stratify_by_title \
  --samples_per_title 5 \
  --sample_seed 42 \
  --no_resume
```

Output:

```text
SQuAD/hallucination-samples/hallucination_samples.jsonl
SQuAD/hallucination-samples/hallucination_samples.jsonl.summary.json
```

## Run Evaluation Directly

MI:

```bash
cd Minimum_InfoBot_Exp/Memory_rerank

python main_evaluator_hallucination.py \
  --scorer mi \
  --model_path /path/to/model \
  --input_path ./SQuAD/hallucination-samples/hallucination_samples.jsonl \
  --prompt_mode chat \
  --device_map auto \
  --device cuda \
  --required_negatives 2
```

Attention mass:

```bash
python main_evaluator_hallucination.py \
  --scorer attn_mass \
  --model_path /path/to/model \
  --input_path ./SQuAD/hallucination-samples/hallucination_samples.jsonl \
  --prompt_mode chat \
  --device_map auto \
  --device cuda \
  --required_negatives 2
```

Attention top-1:

```bash
python main_evaluator_hallucination.py \
  --scorer attn_top1 \
  --model_path /path/to/model \
  --input_path ./SQuAD/hallucination-samples/hallucination_samples.jsonl \
  --prompt_mode chat \
  --device_map auto \
  --device cuda \
  --required_negatives 2
```

Attention top-k:

```bash
python main_evaluator_hallucination.py \
  --scorer attn_topk \
  --model_path /path/to/model \
  --input_path ./SQuAD/hallucination-samples/hallucination_samples.jsonl \
  --prompt_mode chat \
  --device_map auto \
  --device cuda \
  --required_negatives 2 \
  --scorer_kwargs '{"top_k": 8}'
```

Embedding:

```bash
python main_evaluator_hallucination.py \
  --scorer embedding \
  --model_path /path/to/embedding/model \
  --input_path ./SQuAD/hallucination-samples/hallucination_samples.jsonl \
  --device cuda \
  --required_negatives 2
```

For embedding evaluation, `--model_path` must point to the embedding model, not the generation model used by MI or attention scorers.

## Prompt Mode

Supported values:

```text
plain
chat
```

Use:

```text
chat   for instruct/chat models
plain  for base models
```

The plain template is defined in `scorers/base_scorer.py`:

```text
Question:
{question}

Memory:
{memory}

Answer:
{answer}
```

## Attention Defaults

The default attention scorer settings are defined in `scorers/attention_scorer.py`:

```text
layer_strategy = "last"
head_reduce    = "mean"
top_k          = 8
```

Default formulas:

```python
attn_mass = attn.sum(dim=-1).mean().item()
attn_top1 = attn.max(dim=-1).values.mean().item()
attn_topk_mean = attn.topk(k_eff, dim=-1).values.mean().item()
```

The model is loaded with:

```text
attn_implementation = "eager"
```

## Embedding Defaults

The embedding scorer is implemented in `scorers/embedding_scorer.py`.

Input format:

```text
query    = "Question:\n{question}\n\nAnswer:\n{answer}"
document = memory
```

Score:

```text
score = cosine_similarity(embedding(query), embedding(document))
```

Backend loading order:

```text
1. SentenceTransformer
2. FlagEmbedding BGEM3FlagModel
```

Ranking direction:

```text
higher_is_better = true
```

## Outputs

If `--output_path` is not specified, evaluator outputs are written to:

```text
results_hallucination/<scorer>/<model_basename>/<input_stem>_rerank_hallucination_<suffix>.json
```

The result JSON contains:

```text
stats
details
```

Important `stats` fields:

```text
input_path
output_path
model_path
scorer
higher_is_better
required_negatives
prompt_mode
pool_size
shuffle_candidates
seed
total_evaluated_samples
skipped
MRR
Hits@1
average_rank
margin_mean
margin_std
margin_snr
zscore_margin_mean
zscore_margin_std
zscore_margin_snr
p_margin_gt_0
pairwise_all_win_rate
scorer_kwargs
```

Each `details` item contains:

```text
idx
id
title
correct_memory_rank
correct_memory_position_after_shuffle
scores
positive_margins
zscore_scores
zscore_positive_margins
```

## Metric Implementation Details

Ranking metrics are implemented in:

```text
utils/metrics.py
```

For MI, attention, and embedding scorers:

```text
higher_is_better = true
margin = positive_score - negative_score
```

With `required_negatives = 2`:

```text
number_of_margins = 2 * total_evaluated_samples
```

SNR:

```text
margin_snr = mean(all_margins) / std(all_margins)
```

Z-score SNR:

```text
1. z-score the candidate scores within each sample
2. compute positive-vs-negative margins from the z-scored values
3. flatten all z-score margins
4. zscore_margin_snr = mean(flattened_zscore_margins) / std(flattened_zscore_margins)
```

The standard deviation uses denominator `N`.
