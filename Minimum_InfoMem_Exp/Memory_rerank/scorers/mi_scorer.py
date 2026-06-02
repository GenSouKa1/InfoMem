import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .base_scorer import BaseScorer

'''
MI Scorer (Mutual Information Proxy via CE Reduction)

Core idea:
    score(memory) = CE_baseline - CE_with_memory
                  = CE(answer | question)  -  CE(answer | question, memory)

Intuition:
    - CE_baseline: how hard is it to predict the answer given ONLY the question (no memory).
    - CE_with_memory: how hard is it to predict the answer given the question AND this memory.
    - If memory is truly relevant, it should REDUCE the prediction difficulty → MI > 0.
    - If memory is irrelevant/noisy,  CE_with_memory ≈ CE_baseline            → MI ≈ 0.

This is a per-token normalized CE difference (not total NLL), so it is length-invariant.

Higher is Better: a larger MI means the memory is more causally/informationally linked to the answer.

Reference: compute_memory_ppl.py (Scenario 1 vs Scenario 2)
'''


class MIScorer(BaseScorer):
    """
    Scores memory by  MI ≈ CE(answer|question) - CE(answer|question, memory).
    Higher is Better.
    """
    def __init__(self,
                 model_path: str,
                 device_map: str = "auto",
                 dtype: str = "bfloat16",
                 **kwargs):
        self._higher_is_better = True   # ← opposite of CE/NLL: larger MI is better
        self.model_path = model_path

        self.device_map = device_map
        self.dtype = getattr(torch, dtype) if dtype != "float32" else torch.float32
        self.prompt_mode = self._normalize_prompt_mode(kwargs.pop("prompt_mode", "plain"))

        print(f"Loading Model for MI Scorer: {model_path} | prompt_mode={self.prompt_mode}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def higher_is_better(self) -> bool:
        return self._higher_is_better

    def _compute_ce(self, question: str, answer: str, memory: str) -> float:
        """
        Returns mean per-token CE loss for `answer` conditioned on question/memory.
        Returns float('inf') on failure or degenerate tokenization.
        """
        if self.prompt_mode == "plain":
            prefix_text = self._build_prefix_to_answer(question, memory)
            full_text = prefix_text + answer
        else:
            prefix_text = self.tokenizer.apply_chat_template(
                self._build_chat_messages(question, memory, answer=None),
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = self.tokenizer.apply_chat_template(
                self._build_chat_messages(question, memory, answer=answer),
                tokenize=False,
                add_generation_prompt=False,
            )

        enc_full = self.tokenizer(full_text, add_special_tokens=False, return_tensors="pt")
        enc_ctx  = self.tokenizer(prefix_text, add_special_tokens=False)

        # Safely resolve device when device_map="auto" may spread layers across GPUs
        device = next(self.model.parameters()).device
        input_ids = enc_full["input_ids"].to(device)

        ctx_len = len(enc_ctx["input_ids"])
        seq_len = input_ids.shape[1]

        if ctx_len >= seq_len:
            return float("inf")

        labels = input_ids.clone()
        labels[:, :ctx_len] = -100  # mask context tokens from loss

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, labels=labels)
            loss_per_token = outputs.loss  # HF returns mean CE over non-masked tokens

        if loss_per_token is None or torch.isnan(loss_per_token):
            return float("inf")

        return loss_per_token.item()

    def score(self, question: str, answer_candidate: str, memory: str) -> float:
        """
        MI ≈ CE(answer | question, ∅) - CE(answer | question, memory)

        - Positive value: memory reduces prediction difficulty → memory is informative.
        - Near zero:      memory has no effect               → memory is irrelevant.
        - Negative value: memory actually confuses the model  → memory is misleading.
        """
        # Baseline context: question only (empty memory)
        ce_baseline = self._compute_ce(question, answer_candidate, "")

        if ce_baseline == float("inf"):
            # Can't compute baseline; return -inf so this sample is ranked last
            return float("-inf")

        # Memory context: question + candidate memory
        ce_with_memory = self._compute_ce(question, answer_candidate, memory)

        if ce_with_memory == float("inf"):
            return float("-inf")

        mi = ce_baseline - ce_with_memory
        return mi
