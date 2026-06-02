from .base_scorer import BaseScorer
from .nll_scorer import NLLScorer
from .embedding_scorer import EmbeddingScorer
from .ce_scorer import CEScorer
from .mi_scorer import MIScorer
from .attention_scorer import AttentionScorer

# Scorer factory dictionary mapping names to Scorer classes
SCORERS = {
    "nll": NLLScorer,
    "ce": CEScorer,
    "mi": MIScorer,
    "embedding": EmbeddingScorer,
    # ── Attention-based scorers (three variants, one model load each) ──────────
    "attn_mass":  lambda **kw: AttentionScorer(primary_score="attn_mass",  **kw),
    "attn_top1":  lambda **kw: AttentionScorer(primary_score="attn_top1",  **kw),
    "attn_topk":  lambda **kw: AttentionScorer(primary_score="attn_topk_mean", **kw),
}

def get_scorer(name: str, **kwargs) -> BaseScorer:
    """
    Factory function to retrieve initialized scorer instances.
    """
    name = name.lower()
    if name not in SCORERS:
        raise ValueError(f"Unknown scorer: {name}. Available scorers: {list(SCORERS.keys())}")
    
    return SCORERS[name](**kwargs)
