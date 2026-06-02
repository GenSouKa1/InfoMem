import argparse
import json
import os
import re
import string
from collections import Counter
from typing import Dict, List, Tuple

from tqdm import tqdm
from vllm import LLM, SamplingParams

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


# Normalize strings with SQuAD's official-style text cleanup.
def normalize_answer(text: str) -> str:
    """SQuAD-style normalization."""

    def lower(t: str) -> str:
        return t.lower()

    def remove_punc(t: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in t if ch not in exclude)

    def remove_articles(t: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def white_space_fix(t: str) -> str:
        return " ".join(t.split())

    return white_space_fix(remove_articles(remove_punc(lower(text))))


# Compute exact-match after normalization.
def compute_exact(gold: str, pred: str) -> float:
    return float(normalize_answer(gold) == normalize_answer(pred))


# Compute token-level F1 after normalization.
def compute_f1(gold: str, pred: str) -> float:
    gold_toks = normalize_answer(gold).split()
    pred_toks = normalize_answer(pred).split()
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


# Aggregate metrics against multiple gold answers by taking the best score.
def max_metrics_over_golds(pred: str, gold_answers: List[str]) -> Tuple[float, float]:
    em = max((compute_exact(g, pred) for g in gold_answers), default=0.0)
    f1 = max((compute_f1(g, pred) for g in gold_answers), default=0.0)
    return em, f1


def best_gold_for_prediction(pred: str, gold_answers: List[str]) -> str:
    """Return the gold answer with highest (EM, F1) against prediction."""
    best_gold = ""
    best_key = (-1.0, -1.0)
    for g in gold_answers:
        em = compute_exact(g, pred)
        f1 = compute_f1(g, pred)
        key = (em, f1)
        if key > best_key:
            best_key = key
            best_gold = g
    return best_gold


# Clean typical LLM answer wrappers so matching is less brittle.
def clean_prediction(text: str) -> str:
    """Heuristic cleanup for common 'Answer: ...' formats."""
    pred = text.strip()
    pred = pred.splitlines()[0].strip() if pred else pred
    pred = re.sub(r"^\s*(answer|the answer is|final answer)\s*[:：-]?\s*", "", pred, flags=re.I)
    pred = pred.strip().strip("\"' ").strip()
    pred = pred.rstrip(" .,:;!?")
    return pred


# Flatten SQuAD v2 dev JSON into per-question records.
def load_squad_dev(input_path: str, keep_impossible: bool = False) -> List[Dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    samples: List[Dict] = []
    for article_idx, article in enumerate(obj["data"]):
        title = article.get("title", "")
        for para_idx, para in enumerate(article.get("paragraphs", [])):
            context = para.get("context", "")
            for qa_idx, qa in enumerate(para.get("qas", [])):
                is_impossible = qa.get("is_impossible", False)
                if is_impossible and not keep_impossible:
                    continue
                answers = [a.get("text", "") for a in qa.get("answers", []) if a.get("text", "")]
                if not answers:
                    continue
                samples.append(
                    {
                        "title": title,
                        "article_idx": article_idx,
                        "paragraph_idx": para_idx,
                        "qa_idx": qa_idx,
                        "id": qa.get("id", ""),
                        "question": qa.get("question", ""),
                        "context": context,
                        "answers": answers,
                        "is_impossible": is_impossible,
                    }
                )
    return samples


# Build user content for the question-only condition (no context).
def build_question_only_user_content(question: str) -> str:
    return (
        "You are a question answering system.\n"
        "Answer the question in a short span.\n"
        "Return only the answer text.\n\n"
        f"Question:\n{question}\n\n"
        "Answer:"
    )


# Build user content for the with-context condition.
def build_with_context_user_content(question: str, context: str) -> str:
    return (
        "You are a question answering system.\n"
        "Answer the question using the provided context.\n"
        "Return only the answer text.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )


# Build the final prompt using the model's chat template (default behavior).
def build_chat_prompt(tokenizer, user_content: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# Run vLLM generation in a single call over the full prompt list.
def generate_all(
    llm: LLM,
    prompts: List[str],
    sampling_params: SamplingParams,
    desc: str,
) -> List[str]:
    if not prompts:
        return []
    req_outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    outputs: List[str] = []
    for out in tqdm(req_outputs, desc=f"{desc} postprocess"):
        text = out.outputs[0].text if out.outputs else ""
        outputs.append(clean_prediction(text))
    return outputs


def main() -> None:
    # Parse runtime configuration for model, generation, and filtering thresholds.
    parser = argparse.ArgumentParser(
        description=(
            "Filter SQuAD samples that are NOT answered correctly with question only, "
            "but ARE answered correctly when context is provided, using vLLM inference."
        )
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=("./SQuAD/SQuAD/raw/dev-v2.0.json"),
    )
    parser.add_argument("--output_path", type=str, 
                        default='./context-dependent-samples/context-dependent-samples.json', 
                        help="Output JSONL path."
                        )
    parser.add_argument("--summary_path", type=str, 
                        default='./context-dependent-samples/summary.json', 
                        help="Optional summary JSON path.")
    parser.add_argument("--model", type=str, help="Model path/name for vLLM.")
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=32)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap for quick debug runs.",
    )
    args = parser.parse_args()

    # Load and optionally truncate candidate samples from SQuAD dev.
    samples = load_squad_dev(args.input_path, keep_impossible=False)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    print(f"Loaded candidate samples: {len(samples)}")
    if not samples:
        raise ValueError("No valid samples loaded from input_path.")

    # Initialize vLLM engine and deterministic sampling parameters.
    llm_kwargs = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    # Stage 1: run with-context inference on all samples, then keep only context-correct items.
    tokenizer = llm.get_tokenizer()
    with_ctx_prompts = [
        build_chat_prompt(
            tokenizer,
            build_with_context_user_content(s["question"], s["context"]),
        )
        for s in samples
    ]
    preds_ctx = generate_all(
        llm=llm,
        prompts=with_ctx_prompts,
        sampling_params=sampling_params,
        desc="vLLM with-context",
    )
    if len(preds_ctx) != len(samples):
        raise RuntimeError("With-context prediction length mismatch with input samples.")

    ctx_correct_samples: List[Dict] = []
    for sample, c_pred in zip(samples, preds_ctx):
        c_em, c_f1 = max_metrics_over_golds(c_pred, sample["answers"])
        if c_em == 1.0 and c_f1 == 1.0:
            item = dict(sample)
            item["pred_with_context"] = c_pred
            item["response_with_context"] = c_pred
            item["gold_answer_with_context"] = best_gold_for_prediction(c_pred, sample["answers"])
            item["metrics_with_context"] = {"em": c_em, "f1": c_f1}
            ctx_correct_samples.append(item)

    # Stage 2: run question-only inference only on context-correct subset.
    q_only_prompts = [
        build_chat_prompt(
            tokenizer,
            build_question_only_user_content(s["question"]),
        )
        for s in ctx_correct_samples
    ]
    preds_qonly = generate_all(
        llm=llm,
        prompts=q_only_prompts,
        sampling_params=sampling_params,
        desc="vLLM question-only",
    )
    if len(preds_qonly) != len(ctx_correct_samples):
        raise RuntimeError("Question-only prediction length mismatch with stage-2 samples.")

    # Final selection: context-correct AND question-only wrong.
    # Score each sample and keep those that satisfy the memory-dependence rule.
    selected: List[Dict] = []
    total_qonly_wrong = 0
    for sample, q_pred in zip(ctx_correct_samples, preds_qonly):
        q_em, q_f1 = max_metrics_over_golds(q_pred, sample["answers"])
        qonly_wrong = (q_em == 0.0 and q_f1 == 0.0)

        if qonly_wrong:
            total_qonly_wrong += 1

        if qonly_wrong:
            out_item = dict(sample)
            out_item.update(
                {
                    "pred_question_only": q_pred,
                    "response_question_only": q_pred,
                    "metrics_question_only": {"em": q_em, "f1": q_f1},
                }
            )
            selected.append(out_item)

    # Write filtered samples as JSONL for downstream reranking experiments.
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Build and save run summary for quick sanity checking.
    summary = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "model": args.model,
        "total_samples_evaluated": len(samples),
        "stage1_with_context_correct_count": len(ctx_correct_samples),
        "question_only_wrong_count": total_qonly_wrong,
        "selected_count": len(selected),
        "selection_rule": {
            "with_context": {"em": 1.0, "f1": 1.0},
            "question_only": {"em": 0.0, "f1": 0.0},
            "is_impossible_included": False,
        },
        "gen_config": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "inference_mode": "single_full_batch_per_stage",
        },
    }

    summary_path = args.summary_path or (args.output_path + ".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Print a concise dashboard of filtering outcomes.
    print("\n========== Filter Summary ==========")
    print(f"Model                        : {args.model}")
    print(f"Total evaluated              : {len(samples)}")
    print(f"With-context correct (stage1): {len(ctx_correct_samples)}")
    print(f"Question-only wrong (stage2) : {total_qonly_wrong}")
    print(f"Selected (q-only wrong && context correct): {len(selected)}")
    print(f"Output JSONL                 : {args.output_path}")
    print(f"Summary JSON                 : {summary_path}")


if __name__ == "__main__":
    main()
