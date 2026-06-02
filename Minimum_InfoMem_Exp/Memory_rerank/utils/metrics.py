from typing import List

def get_rank(scores: List[float], correct_idx: int, higher_is_better: bool) -> int:
    """
    Given a list of scores and the index of the correct candidate,
    returns the rank of the correct candidate (1-indexed).
    If there are ties, it ranks them in the order they appear (or average rank, but simple sort index is fine here).
    """
    # Create a list of tuples (score, original_index)
    indexed_scores = [(score, i) for i, score in enumerate(scores)]
    
    # Sort the list. If higher is better, reverse=True.
    # Note: To handle ties fairly/stably, we can just let Python's stable sort keep original order
    indexed_scores.sort(key=lambda x: x[0], reverse=higher_is_better)
    
    # Find the rank of the correct index
    for rank, (score, idx) in enumerate(indexed_scores, start=1):
        if idx == correct_idx:
            return rank
            
    return -1

def compute_mrr(ranks: List[int]) -> float:
    """Compute Mean Reciprocal Rank"""
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks) / len(ranks)

def compute_hits_at_k(ranks: List[int], k: int) -> float:
    """Compute Hits@k (percentage of times the correct answer is in top k)"""
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r <= k)
    return hits / len(ranks)
