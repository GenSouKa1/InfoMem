import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from scorers import SCORERS, get_scorer
from utils.metrics import compute_hits_at_k, compute_mrr, get_rank


# -----------------------------
# Small numeric helpers
# -----------------------------
def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: List[float], mean_val: float) -> float:
    if not vals:
        return 0.0
    var = sum((x - mean_val) ** 2 for x in vals) / len(vals)
    return var**0.5


def zscore_scores(scores: List[float]) -> List[float]:
    """Z-score normalize scores within one sample; return zeros when std is zero."""
    mean_val = _mean(scores)
    std_val = _std(scores, mean_val)
    if std_val == 0.0:
        return [0.0 for _ in scores]
    return [(score - mean_val) / std_val for score in scores]


# -----------------------------
# Data loading / filtering
# -----------------------------
def load_hallucination_samples(
    input_path: str,
    positive_memory_field: str,
    negative_memories_field: str,
    answer_field: str,
    required_negatives: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load JSONL/JSON and keep only rows valid for hallucination rerank."""
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        return [], {"empty_input": 1}

    if text.lstrip().startswith("{") and "\n" in text:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        obj = json.loads(text)
        if isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
            rows = obj["data"]
        else:
            raise ValueError("Unsupported input format. Use JSONL or JSON array.")

    skipped = {
        "status_not_ok": 0,
        "has_error_field": 0,
        "missing_question": 0,
        "missing_positive_memory": 0,
        "missing_answer": 0,
        "missing_negatives": 0,
        "not_enough_negatives": 0,
    }
    data: List[Dict[str, Any]] = []

    for idx, item in enumerate(rows):
        # Keep only clean successful generation records.
        if str(item.get("status", "")).strip().lower() != "ok":
            skipped["status_not_ok"] += 1
            continue
        if "error" in item:
            skipped["has_error_field"] += 1
            continue

        question = str(item.get("question", "")).strip()
        if not question:
            skipped["missing_question"] += 1
            continue

        pos_mem = str(item.get(positive_memory_field, "")).strip()
        if not pos_mem:
            skipped["missing_positive_memory"] += 1
            continue

        answer = str(item.get(answer_field, "")).strip()
        if not answer and isinstance(item.get("answers"), list) and item["answers"]:
            answer = str(item["answers"][0]).strip()
        if not answer:
            skipped["missing_answer"] += 1
            continue

        negs = item.get(negative_memories_field)
        if not isinstance(negs, list):
            skipped["missing_negatives"] += 1
            continue
        negs = [str(x).strip() for x in negs if str(x).strip()]
        if len(negs) < required_negatives:
            skipped["not_enough_negatives"] += 1
            continue

        data.append(
            {
                "idx": idx,
                "id": item.get("id", ""),
                "title": item.get("title", ""),
                "question": question,
                "answer": answer,
                "positive_memory": pos_mem,
                "negative_memories": negs[:required_negatives],
            }
        )

    return data, skipped


# -----------------------------
# Margin helper
# -----------------------------
def compute_positive_margins(
    positive_score: float,
    negative_scores: List[float],
    higher_is_better: bool,
) -> List[float]:
    """
    Margin > 0 means positive memory beats negative memory.
    """
    if higher_is_better:
        return [positive_score - s for s in negative_scores]
    return [s - positive_score for s in negative_scores]


def main() -> None:
    # 1) Parse CLI arguments.
    parser = argparse.ArgumentParser(
        description="Hallucination-based evaluator: 1 positive memory (context) vs K hallucinated negatives."
    )
    parser.add_argument("--scorer", type=str, required=True, choices=list(SCORERS.keys()))
    parser.add_argument(
        "--input_path",
        type=str,
        default=(
            "SQuAD/hallucination-samples/hallucination_samples.jsonl"
        ),
    )
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--positive_memory_field", type=str, default="context")
    parser.add_argument("--negative_memories_field", type=str, default="hallucinated_memories")
    parser.add_argument("--answer_field", type=str, default="gold_answer_with_context")
    parser.add_argument("--required_negatives", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="plain",
        choices=("plain", "chat"),
        help="Prompt construction protocol passed to scorers.",
    )

    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--scorer_kwargs", type=str, default=None)
    args = parser.parse_args()

    # 2) Validate key arguments.
    if args.required_negatives < 1:
        raise ValueError("--required_negatives must be >= 1")

    # 3) Load and clean input samples.
    data, skipped = load_hallucination_samples(
        input_path=args.input_path,
        positive_memory_field=args.positive_memory_field,
        negative_memories_field=args.negative_memories_field,
        answer_field=args.answer_field,
        required_negatives=args.required_negatives,
    )
    print(f"Loaded valid samples: {len(data)}")
    print(f"Skipped details: {skipped}")
    if not data:
        raise ValueError("No valid samples for evaluation.")

    # 4) Build scorer init kwargs and instantiate scorer.
    scorer_kwargs: Dict[str, Any] = {}
    if args.scorer_kwargs:
        parsed = json.loads(args.scorer_kwargs)
        if not isinstance(parsed, dict):
            raise ValueError("--scorer_kwargs must be a JSON object string.")
        scorer_kwargs.update(parsed)
    scorer_kwargs["prompt_mode"] = args.prompt_mode
    scorer_kwargs["device_map"] = args.device_map
    scorer_kwargs["device"] = args.device
    if args.model_path:
        scorer_kwargs["model_path"] = args.model_path

    scorer = get_scorer(args.scorer, **scorer_kwargs)
    higher_is_better = scorer.higher_is_better
    model_basename = os.path.basename(scorer.model_path.rstrip("/"))

    # Read effective scorer config from instantiated scorer (especially attention).
    top_k_value = getattr(scorer, "top_k", None)
    layer_strategy_value = getattr(scorer, "layer_strategy", None)
    head_reduce_value = getattr(scorer, "head_reduce", None)
    last_k_raw = getattr(scorer, "last_k", None)
    last_k_value = last_k_raw if layer_strategy_value == "last_k" else None

    # 5) Resolve output path (auto-generate when not provided).
    if args.output_path is None:
        input_stem = os.path.basename(args.input_path).rsplit(".", 1)[0]
        suffix_parts = [args.scorer, f"k{args.required_negatives}", f"prompt_{args.prompt_mode}"]
        # top_k is only semantically relevant for attn_topk mode.
        if args.scorer == "attn_topk" and top_k_value is not None:
            suffix_parts.append(f"topk{top_k_value}")
        if layer_strategy_value is not None:
            suffix_parts.append(f"layer{layer_strategy_value}")
        if head_reduce_value is not None:
            suffix_parts.append(f"head{head_reduce_value}")
        if last_k_value is not None:
            suffix_parts.append(f"lastk{last_k_value}")
        scorer_suffix = "_".join(str(x) for x in suffix_parts)
        args.output_path = os.path.join(
            "results_hallucination",
            args.scorer,
            model_basename,
            f"{input_stem}_rerank_hallucination_{scorer_suffix}.json",
        )
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    # 6) Evaluate each sample (ranking + margin stats per sample).
    ranks: List[int] = []
    all_margins: List[float] = []
    all_zscore_margins: List[float] = []
    all_win_count = 0
    details: List[Dict[str, Any]] = []

    for sample in tqdm(data, desc=f"Evaluating {args.scorer.upper()}"):
        q = sample["question"]
        a = sample["answer"]
        pos = sample["positive_memory"]
        negs = sample["negative_memories"]

        candidates = [pos] + negs
        # Shuffle candidate order to avoid fixed-position bias.
        if not args.no_shuffle:
            rng = random.Random(args.seed + sample["idx"])
            rng.shuffle(candidates)
        correct_idx = candidates.index(pos)

        # Score every candidate memory.
        scores: List[float] = []
        for mem in candidates:
            try:
                scores.append(float(scorer.score(q, a, mem)))
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] scoring error idx={sample['idx']}: {e}")
                scores.append(float("-inf") if higher_is_better else float("inf"))

        rank = get_rank(scores, correct_idx=correct_idx, higher_is_better=higher_is_better)
        ranks.append(rank)

        # Compute per-negative positive-vs-negative margins
        pos_score = scores[correct_idx]
        neg_scores = [s for i, s in enumerate(scores) if i != correct_idx]
        score_margin = compute_positive_margins(pos_score, neg_scores, higher_is_better)
        z_scores = zscore_scores(scores)
        z_pos_score = z_scores[correct_idx]
        z_neg_scores = [s for i, s in enumerate(z_scores) if i != correct_idx]
        z_score_margin = compute_positive_margins(z_pos_score, z_neg_scores, higher_is_better)
        all_margins.extend(score_margin)
        all_zscore_margins.extend(z_score_margin)
        if score_margin and all(x > 0 for x in score_margin):
            all_win_count += 1

        # Save per-sample details for later error analysis.
        details.append(
            {
                "idx": sample["idx"],
                "id": sample["id"],
                "title": sample["title"],
                "correct_memory_rank": rank,
                "correct_memory_position_after_shuffle": correct_idx,
                "scores": scores,
                "positive_margins": score_margin,
                # Standardize the 3 scores within each sample before computing margins.
                # This removes per-sample score scale and makes SNR closer to "signal stability".
                "zscore_scores": z_scores,
                "zscore_positive_margins": z_score_margin,
            }
        )

    # 7) Aggregate ranking and margin-level metrics.
    mrr = compute_mrr(ranks)
    hits1 = compute_hits_at_k(ranks, 1)
    avg_rank = _mean([float(r) for r in ranks])

    margin_mean = _mean(all_margins)
    margin_std = _std(all_margins, margin_mean)
    margin_snr = (margin_mean / margin_std) if margin_std > 0 else (float("inf") if margin_mean > 0 else 0.0)
    zscore_margin_mean = _mean(all_zscore_margins)
    zscore_margin_std = _std(all_zscore_margins, zscore_margin_mean)
    zscore_margin_snr = (
        zscore_margin_mean / zscore_margin_std
        if zscore_margin_std > 0
        else (float("inf") if zscore_margin_mean > 0 else 0.0)
    )
    p_margin_gt_0 = _mean([1.0 if d > 0 else 0.0 for d in all_margins])
    pairwise_all_win_rate = all_win_count / len(data) if data else 0.0

    # 8) Build stats object and save JSON result.
    stats = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "model_path": scorer.model_path,
        "scorer": args.scorer,
        "higher_is_better": higher_is_better,
        "top_k": top_k_value,
        "layer_strategy": layer_strategy_value,
        "head_reduce": head_reduce_value,
        "last_k": last_k_value,
        "positive_memory_field": args.positive_memory_field,
        "negative_memories_field": args.negative_memories_field,
        "answer_field": args.answer_field,
        "required_negatives": args.required_negatives,
        "prompt_mode": args.prompt_mode,
        "pool_size": 1 + args.required_negatives,
        "shuffle_candidates": not args.no_shuffle,
        "seed": args.seed,
        "total_evaluated_samples": len(data),
        "skipped": skipped,
        "MRR": mrr,
        "Hits@1": hits1,
        "average_rank": avg_rank,
        "margin_mean": margin_mean,
        "margin_std": margin_std,
        "margin_snr": margin_snr,
        "zscore_margin_mean": zscore_margin_mean,
        "zscore_margin_std": zscore_margin_std,
        "zscore_margin_snr": zscore_margin_snr,
        "p_margin_gt_0": p_margin_gt_0,
        "pairwise_all_win_rate": pairwise_all_win_rate,
        "scorer_kwargs": scorer_kwargs,
    }

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "details": details}, f, indent=2, ensure_ascii=False)

    # 9) Print concise dashboard summary.
    print("\n" + "=" * 62)
    print(f"HALLUCINATION EVAL - {args.scorer.upper()}")
    print("=" * 62)
    print(f"Total evaluated       : {len(data)}")
    print(f"Pool size             : {1 + args.required_negatives} (1 pos + {args.required_negatives} neg)")
    print(f"Scoring direction     : {'Higher Better' if higher_is_better else 'Lower Better'}")
    print(f"Prompt mode           : {args.prompt_mode}")
    print("-" * 62)
    print(f"MRR                   : {mrr:.4f}")
    print(f"Hits@1                : {hits1:.2%}")
    print(f"Average Rank          : {avg_rank:.4f}")
    print("-" * 62)
    print(f"Margin Mean           : {margin_mean:.6f}")
    print(f"Margin Std            : {margin_std:.6f}")
    print(f"Margin SNR            : {margin_snr:.6f}")
    print(f"Z-score Margin Mean   : {zscore_margin_mean:.6f}")
    print(f"Z-score Margin Std    : {zscore_margin_std:.6f}")
    print(f"Z-score Margin SNR    : {zscore_margin_snr:.6f}")
    print(f"P(Margin > 0)          : {p_margin_gt_0:.2%}")
    print(f"Pairwise All-Win Rate : {pairwise_all_win_rate:.2%}")
    print("=" * 62)
    print(f"Saved to: {args.output_path}\n")


if __name__ == "__main__":
    main()
