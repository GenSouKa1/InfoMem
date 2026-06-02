import torch
from .base_scorer import BaseScorer

class EmbeddingScorer(BaseScorer):
    """
    Computes Cosine Similarity between (Question + Answer) and Memory using a dense embedding model.
    Higher is Better.

    Backend auto-detection order (try in sequence):
      1. SentenceTransformer  — works for most modern embedding models (e.g., Qwen3-Embedding)
      2. FlagEmbedding         — fallback for models like bge-m3 that use the FlagEmbedding API

    Device: always prefer GPU. Pass device="cuda" (default) or "cuda:0", "cuda:1", etc.
    """
    def __init__(self,
                 model_path,
                 device: str = "cuda",
                 **kwargs):
        self._higher_is_better = True
        self.model_path = model_path
        self.device = device

        print(f"Loading Embedding Model: {model_path}  |  device={device}")

        # ── Backend 1: SentenceTransformer ──────────────────────────────────────
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_path, device=device)
            self.backend = "sentence_transformers"
            print(f"  ✓ Backend: SentenceTransformer")
            return
        except Exception as e_st:
            print(f"  ✗ SentenceTransformer failed: {e_st}")

        # ── Backend 2: FlagEmbedding (e.g., bge-m3) ─────────────────────────────
        try:
            from FlagEmbedding import BGEM3FlagModel
            use_fp16 = "cuda" in device  # fp16 only makes sense on GPU
            self.model = BGEM3FlagModel(model_path, use_fp16=use_fp16)
            self.backend = "flagembedding"
            print(f"  ✓ Backend: FlagEmbedding  (use_fp16={use_fp16})")
            return
        except Exception as e_fe:
            print(f"  ✗ FlagEmbedding failed: {e_fe}")

        raise RuntimeError(
            f"Could not load model '{model_path}' with any supported backend.\n"
            f"  SentenceTransformer error : {e_st}\n"
            f"  FlagEmbedding error       : {e_fe}"
        )

    @property
    def higher_is_better(self) -> bool:
        return self._higher_is_better

    def score(self, question: str, answer_candidate: str, memory: str) -> float:
        """
        Query  = "Question: {q}\\nAnswer: {a}"   (asymmetric retrieval: the side seeking info)
        Document = memory text                    (the candidate passage)
        Returns cosine similarity as a float in [-1, 1].
        """
        query_text = self._build_embedding_question_and_answer(question, answer_candidate)
        doc_text = memory

        if self.backend == "sentence_transformers":
            return self._score_st(query_text, doc_text)
        elif self.backend == "flagembedding":
            return self._score_fe(query_text, doc_text)
        else:
            raise RuntimeError(f"Unknown backend: {self.backend}")

    # ── SentenceTransformer path ─────────────────────────────────────────────────
    def _score_st(self, query_text: str, doc_text: str) -> float:
        # Try model-specific query prompt (e.g., Qwen3-Embedding); fall back gracefully
        try:
            query_emb = self.model.encode(
                [query_text], prompt_name="query", convert_to_tensor=True
            )
        except Exception:
            query_emb = self.model.encode([query_text], convert_to_tensor=True)

        doc_emb = self.model.encode([doc_text], convert_to_tensor=True)
        # model.similarity returns an N×M tensor; [[sim]] here → scalar
        return self.model.similarity(query_emb, doc_emb).item()

    # ── FlagEmbedding path ───────────────────────────────────────────────────────
    def _score_fe(self, query_text: str, doc_text: str) -> float:
        # BGEM3FlagModel.encode returns a dict; 'dense_vecs' are already L2-normalised
        q_vecs = self.model.encode([query_text], batch_size=1, max_length=8192)["dense_vecs"]
        d_vecs = self.model.encode([doc_text],   batch_size=1, max_length=8192)["dense_vecs"]
        # dot product of L2-normalised vectors = cosine similarity
        return float(q_vecs @ d_vecs.T)
