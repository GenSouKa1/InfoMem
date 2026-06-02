import torch
from typing import Dict, List, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from .base_scorer import BaseScorer


class AttentionScorer(BaseScorer):
    """
    Scores memory-answer relevance using self-attention from answer tokens to memory tokens.

    ─────────────────────────────────────────────────────────────────────────────
    Three score types (all Higher-is-Better):

      attn_mass      (primary / recommended)
          For each answer token, sum its attention over all memory tokens.
          Average over: selected layers, heads, answer tokens.
          Intuition: "how much total attention does the answer put on the memory?"

      attn_top1
          For each answer token, take the MAX attention it places on any single
          memory token. Average over: layers, heads, answer tokens.
          Intuition: "does each answer token strongly attend to at least one
          memory token?"

      attn_topk_mean
          For each answer token, average the top-k attention values it places on
          memory tokens. Average over: layers, heads, answer tokens.
          Intuition: softer version of top1; configurable via `top_k`.

    ─────────────────────────────────────────────────────────────────────────────
    Layer selection (layer_strategy):

      "last"    → only the final transformer layer
      "last_k"  → last `last_k` layers   (default: last_k=4)
      "all"     → every layer

    Head aggregation (head_reduce):

      "mean"    → average over all attention heads
      "max"     → take element-wise max over attention heads

    ─────────────────────────────────────────────────────────────────────────────
    Span localization (critical design):

    We locate memory / answer token spans via the tokenizer's `offset_mapping`
    (character-level positions). This avoids the BPE non-additivity bug where
    `len(tokenize(A+B)) ≠ len(tokenize(A)) + len(tokenize(B))` at boundaries.

    The full_text template is:
        "Question:\\n{question}\\n\\nMemory:\\n{memory}\\n\\nAnswer:\\n{answer}"

    We derive character offsets deterministically from this template and then
    map them to token indices using offset_mapping, so tricky boundary

    Assumption: the tokenizer returns a fast tokenizer that supports
    `return_offsets_mapping=True` (true for all Qwen2.5 models).
    ─────────────────────────────────────────────────────────────────────────────
    Memory note:
    `output_attentions=True` stores all attention matrices during the forward
    pass. For a 7B model with ~2000 token sequences, this can require ~6–10 GB
    of additional VRAM. Use shorter sequences or last_k layers to reduce cost.
    """

    SCORE_TYPES = ("attn_mass", "attn_top1", "attn_topk_mean")

    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        # ── Score type ──────────────────────────────────────────────────────────
        primary_score: str = "attn_mass",   # which score score() returns
        # ── Layer selection ──────────────────────────────────────────────────────
        layer_strategy: str = "last",     # "last" | "last_k" | "all"
        last_k: int = 4,
        # ── Head aggregation ─────────────────────────────────────────────────────
        head_reduce: str = "mean",          # "mean" | "max"
        # ── Top-k config ─────────────────────────────────────────────────────────
        top_k: int = 8,                     # k for attn_topk_mean
        # ── Debug ────────────────────────────────────────────────────────────────
        # debug: bool = False,                # enable row-sum sanity check per sample
        **kwargs,
    ):
        assert primary_score in self.SCORE_TYPES, \
            f"primary_score must be one of {self.SCORE_TYPES}, got '{primary_score}'"
        assert layer_strategy in ("last", "last_k", "all"), \
            f"layer_strategy must be 'last' | 'last_k' | 'all', got '{layer_strategy}'"
        assert head_reduce in ("mean", "max"), \
            f"head_reduce must be 'mean' | 'max', got '{head_reduce}'"

        self._higher_is_better = True   # more attention to memory → more relevant
        self.model_path = model_path
        self.device_map = device_map
        self.dtype = getattr(torch, dtype) if dtype != "float32" else torch.float32

        self.primary_score = primary_score
        self.layer_strategy = layer_strategy
        self.last_k = last_k
        self.head_reduce = head_reduce
        self.top_k = top_k
        self.prompt_mode = self._normalize_prompt_mode(kwargs.pop("prompt_mode", "plain"))
        # self.debug = debug

        # Cache for last computed scores (all types), accessible after score()
        self._last_scores: Optional[Dict[str, float]] = None

        print(
            f"Loading Model for Attention Scorer ({primary_score}): "
            f"{model_path} | prompt_mode={self.prompt_mode}"
        )
        if layer_strategy != "last":
            print(f"  layer_strategy={layer_strategy}(k={last_k}), head_reduce={head_reduce}, top_k={top_k}")
        else:       # if layer strategy=last, then last_k para is disabled
            print(f"  layer_strategy={layer_strategy}, head_reduce={head_reduce}, top_k={top_k}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map=self.device_map,
            trust_remote_code=True,
            attn_implementation="eager",        # to eusure we can get attn matrix
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Verify attention implementation ─────────────────────────────────────
        # We explicitly load with attn_implementation="eager" so that
        # output_attentions=True returns full (num_heads, seq_len, seq_len) matrices.
        # Verify the config reflects this — some models may ignore the kwarg.
        attn_impl  = getattr(self.model.config, "_attn_implementation", "unknown")
        num_heads  = getattr(self.model.config, "num_attention_heads", "?")
        num_layers = getattr(self.model.config, "num_hidden_layers", "?")
        print(f"  Model attention config:")
        print(f"    attn_implementation : {attn_impl}")
        print(f"    num_attention_heads : {num_heads}")
        print(f"    num_hidden_layers   : {num_layers}")

        if attn_impl != "eager":
            raise RuntimeError(
                f"Expected attn_implementation='eager' but model config reports '{attn_impl}'.\n"
                f"This model may not support the eager override, or the kwarg was silently ignored.\n"
                f"Full attention matrices cannot be guaranteed — aborting to avoid silent wrong results."
            )
        print(f"  attn_implementation='eager' confirmed — output_attentions fully supported.\n")

    @property
    def higher_is_better(self) -> bool:
        return self._higher_is_better

    # ─────────────────────────────────────────────────────────────────────────────
    # Span localization
    # ─────────────────────────────────────────────────────────────────────────────

    def _locate_spans_via_offset_mapping(
        self,
        full_text: str,
        question: str,
        memory: str,
        answer: str,
        prompt_mode: str = "plain",
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        Locate memory and answer token spans using character-level offset mapping.

        Returns:
            memory_span: (token_start, token_end)   — end is exclusive
            answer_span: (token_start, token_end)   — end is exclusive
        """
        prompt_mode = self._normalize_prompt_mode(prompt_mode)
        if prompt_mode == "plain":
            prefix_to_memory = self._build_prefix_to_memory(question)
            memory_char_start = len(prefix_to_memory)
            memory_char_end = memory_char_start + len(memory)

            prefix_to_answer = self._build_prefix_to_answer(question, memory)
            answer_char_start = len(prefix_to_answer)
            answer_char_end = answer_char_start + len(answer)
        else:
            prefix_to_answer = self.tokenizer.apply_chat_template(
                self._build_chat_messages(question, memory, answer=None),
                tokenize=False,
                add_generation_prompt=True,
            )
            user_content = self._build_chat_user_content(question, memory)
            user_char_start = prefix_to_answer.find(user_content)
            if user_char_start < 0:
                raise RuntimeError(
                    "Failed to locate rendered user content inside chat-templated prompt."
                )

            memory_in_user_start = len(self._build_chat_user_content(question, ""))
            memory_char_start = user_char_start + memory_in_user_start
            memory_char_end = memory_char_start + len(memory)
            answer_char_start = len(prefix_to_answer)
            answer_char_end = answer_char_start + len(answer)

        # ── Tokenize with offset mapping ────────────────────────────────────────
        encoding = self.tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets: List[Tuple[int, int]] = encoding["offset_mapping"]

        # ── Map character ranges to token index ranges ──────────────────────────
        def char_range_to_token_span(char_start: int, char_end: int) -> Tuple[int, int]:
            """
            Find the contiguous token span that covers [char_start, char_end).
            A token at (tok_char_start, tok_char_end) overlaps the char range iff
              tok_char_start < char_end  AND  tok_char_end > char_start
            (standard interval overlap condition).
            """
            tok_start_idx = None
            tok_end_idx   = None
            for idx, (tok_char_start, tok_char_end) in enumerate(offsets):
                if tok_char_start == tok_char_end:    # zero-width / special token – skip
                    continue
                if tok_char_end > char_start and tok_char_start < char_end:
                    if tok_start_idx is None:
                        tok_start_idx = idx
                    tok_end_idx = idx + 1             # end is exclusive

            if tok_start_idx is None:
                # Span maps to no tokens — return empty
                return (0, 0)
            return (tok_start_idx, tok_end_idx)

        memory_span = char_range_to_token_span(memory_char_start, memory_char_end)
        answer_span = char_range_to_token_span(answer_char_start, answer_char_end)

        return memory_span, answer_span

    def _build_attention_full_text(self, question: str, memory: str, answer: str) -> str:
        """
        Build the full sequence used by attention scorer under the selected prompt protocol.
        """
        if self.prompt_mode == "plain":
            return self._build_full_text(question, memory, answer)
        return self.tokenizer.apply_chat_template(
            self._build_chat_messages(question, memory, answer=answer),
            tokenize=False,
            add_generation_prompt=False,
        )

    # ─────────────────────────────────────────────────────────────────────────────
    # Layer selection
    # ─────────────────────────────────────────────────────────────────────────────

    def _select_layers(self, attentions: Tuple) -> List[torch.Tensor]:
        """
        Return the subset of attention tensors according to layer_strategy.
        Each tensor has shape (1, num_heads, seq_len, seq_len).
        Tensors are moved to CPU here to handle multi-GPU device_map="auto",
        where different layers reside on different CUDA devices.
        """
        num_layers = len(attentions)

        if self.layer_strategy == "last":
            indices = [num_layers - 1]
        elif self.layer_strategy == "last_k":
            k = min(self.last_k, num_layers)
            indices = list(range(num_layers - k, num_layers))
        else:  # "all"
            indices = list(range(num_layers))

        # ── Shape validation before moving to CPU ───────────────────────────────
        # Expected: (batch=1, num_heads, seq_len, seq_len)
        # If any layer returns None → flash-attn backend didn't materialize weights.
        # If ndim ≠ 4 → unexpected format from a custom model.
        selected = []
        for i in indices:
            attn = attentions[i]
            if attn is None:
                raise RuntimeError(
                    f"Layer {i} returned None for attention weights.\n"
                    f"This typically means the model is using Flash Attention or SDPA\n"
                    f"which does not materialise full attention matrices.\n"
                    f"Fix: load with attn_implementation='eager' in AutoModelForCausalLM.from_pretrained()."
                )
            if attn.ndim != 4:
                raise RuntimeError(
                    f"Layer {i} attention has unexpected shape {tuple(attn.shape)} (expected 4-D tensor\n"
                    f"of shape (batch, num_heads, seq_len, seq_len))."
                )
            # batch=1, shape[1]=num_heads, shape[2]=shape[3]=seq_len
            if attn.shape[2] != attn.shape[3]:
                raise RuntimeError(
                    f"Layer {i} attention shape {tuple(attn.shape)}: "
                    f"seq_len dims mismatch ({attn.shape[2]} vs {attn.shape[3]})."
                )
            selected.append(attn.cpu().float())

        # ── Debug: softmax row-sum check (first selected layer only) ────────────
        # Standard softmax attention satisfies: attn[h, t, :].sum() == 1 for all h, t.
        # In causal LM, future positions are masked to 0 after softmax, but the
        # remaining (past) positions still sum to 1 by definition of softmax.
        # Significant deviation from 1 indicates:
        #   - raw logits returned instead of softmax probabilities, or
        #   - a non-standard attention implementation that doesn't normalise.
        if selected:
            first_layer = selected[0]        # (1, num_heads, seq_len, seq_len)
            row_sums = first_layer[0].sum(dim=-1)  # (num_heads, seq_len)
            max_dev  = (row_sums - 1.0).abs().max().item()
            if max_dev > 0.5:
                raise RuntimeError(
                    f"[DEBUG] Attention row-sum sanity check FAILED on layer {indices[0]}.\n"
                    f"  max |row_sum - 1| = {max_dev:.6f} (threshold 0.5)\n"
                    f"  This strongly suggests the model returned raw attention logits\n"
                    f"  instead of softmax-normalised probabilities, or the attention\n"
                    f"  implementation is non-standard."
                )
            elif max_dev > 1e-2:
                print(
                    f"  [DEBUG WARNING] Attention row-sum deviation on layer {indices[0]}: "
                    f"max |row_sum - 1| = {max_dev:.6f}.\n"
                    f"  Possible cause: bfloat16 precision loss, or partial softmax normalisation.\n"
                    f"  Consider verifying attn_implementation='eager'."
                )
            # else:
                # print(f"  [DEBUG] Attention row-sum check passed (layer {indices[0]}): "
                #       f"max |row_sum - 1| = {max_dev:.2e}")

        return selected

    # ─────────────────────────────────────────────────────────────────────────────
    # Score computation
    # ─────────────────────────────────────────────────────────────────────────────

    def _compute_scores(
        self,
        layers: List[torch.Tensor],
        memory_span: Tuple[int, int],
        answer_span: Tuple[int, int],
    ) -> Dict[str, float]:
        """
        Compute all three attention scores from selected layers.

        Args:
            layers:       list of (1, H, L, L) CPU float tensors
            memory_span:  (mem_tok_start, mem_tok_end)
            answer_span:  (ans_tok_start, ans_tok_end)

        Returns:
            dict with keys "attn_mass", "attn_top1", "attn_topk_mean"
        """
        mem_start, mem_end = memory_span
        ans_start, ans_end = answer_span
        fallback = {k: 0.0 for k in self.SCORE_TYPES}

        if mem_end <= mem_start or ans_end <= ans_start:
            return fallback

        # Stack: (num_layers, H, L, L)
        attn_stack = torch.stack([a[0] for a in layers], dim=0)

        # Slice answer rows × memory cols: (num_layers, H, num_ans_toks, num_mem_toks)
        attn_slice = attn_stack[:, :, ans_start:ans_end, mem_start:mem_end]

        if attn_slice.numel() == 0:
            return fallback

        # ── Head aggregation ────────────────────────────────────────────────────
        # → (num_layers, num_ans_toks, num_mem_toks)
        if self.head_reduce == "mean":
            attn_per_layer = attn_slice.mean(dim=1)
        else:  # "max"
            attn_per_layer = attn_slice.max(dim=1).values

        # ── Layer aggregation: mean over layers ─────────────────────────────────
        # → (num_ans_toks, num_mem_toks)
        attn = attn_per_layer.mean(dim=0)

        # ── Score type computation ───────────────────────────────────────────────
        # attn_mass: total attention mass each answer token puts on memory, averaged
        attn_mass = attn.sum(dim=-1).mean().item()

        # attn_top1: max single-memory-token attention per answer token, averaged
        attn_top1 = attn.max(dim=-1).values.mean().item()

        # attn_topk_mean: top-k mean attention to memory per answer token, averaged
        k_eff = min(self.top_k, attn.shape[-1])
        topk_vals = attn.topk(k_eff, dim=-1).values   # (num_ans_toks, k_eff)
        attn_topk_mean = topk_vals.mean().item()

        return {
            "attn_mass":     attn_mass,
            "attn_top1":     attn_top1,
            "attn_topk_mean": attn_topk_mean,
        }

    # ─────────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────────

    def score_all(
        self,
        question: str,
        answer_candidate: str,
        memory: str,
    ) -> Dict[str, float]:
        """
        Compute all three attention scores in a single forward pass.
        Use this when you need all score types without repeating inference.
        Results are also cached in self._last_scores after calling score().
        """
        # Build full sequence
        full_text = self._build_attention_full_text(question, memory, answer_candidate)

        # ── Span localization via offset mapping ────────────────────────────────
        try:
            memory_span, answer_span = self._locate_spans_via_offset_mapping(
                full_text,
                question,
                memory,
                answer_candidate,
                prompt_mode=self.prompt_mode,
            )
        except Exception as e:
            print(f"  [AttentionScorer] Span localization failed: {e}")
            return {k: 0.0 for k in self.SCORE_TYPES}

        # ── Forward pass with attention outputs ─────────────────────────────────
        # compatible with multi-gpus division
        input_device = self.model.get_input_embeddings().weight.device
        encoding = self.tokenizer(
            full_text,
            add_special_tokens=False,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(input_device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, output_attentions=True)

        # ── Select layers (moves to CPU, frees VRAM) ────────────────────────────
        selected_layers = self._select_layers(outputs.attentions)
        del outputs          # free the full output including all attentions on GPU
        torch.cuda.empty_cache()

        # ── Compute scores ───────────────────────────────────────────────────────
        scores = self._compute_scores(selected_layers, memory_span, answer_span)

        del selected_layers
        torch.cuda.empty_cache()

        return scores

    def score(self, question: str, answer_candidate: str, memory: str) -> float:
        """
        Returns the primary attention score (configured by `primary_score`).
        All three scores are also cached in self._last_scores for inspection.

        Higher is Better: more attention from answer tokens to memory → more
        causally/informationally relevant memory.
        """
        all_scores = self.score_all(question, answer_candidate, memory)
        self._last_scores = all_scores
        return all_scores.get(self.primary_score, 0.0)
