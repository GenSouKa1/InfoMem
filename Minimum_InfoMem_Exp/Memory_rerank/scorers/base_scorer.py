from abc import ABC, abstractmethod

class BaseScorer(ABC):
    """
    Abstract base class for memory ranking scorers.

    ── Unified Prompt Template ──────────────────────────────────────────────────
    All LM-based scorers (CE, MI, NLL, Attention) share the exact same prompt
    structure, centrally defined here.  To change the template, edit ONLY these
    three methods — every scorer will pick up the change automatically.

    Template layout:
        Question:
        {question}

        Memory:
        {memory}

        Answer:
        {answer}
    ─────────────────────────────────────────────────────────────────────────────
    """

    # ── Template builders ────────────────────────────────────────────────────────

    DEFAULT_CHAT_SYSTEM_PROMPT = (
        "You are a question answering system. "
        "Answer the question using the provided memory. "
        "Return only the answer text."
    )

    def _build_full_text(self, question: str, memory: str, answer: str) -> str:
        """Complete sequence fed to the language model."""
        return (
            f"Question:\n{question}\n\n"
            f"Memory:\n{memory}\n\n"
            f"Answer:\n{answer}"
        )

    def _build_prefix_to_memory(self, question: str) -> str:
        """Prefix up to (and including) 'Memory:\\n'.
        Character length of this string == memory_char_start."""
        return f"Question:\n{question}\n\nMemory:\n"

    def _build_prefix_to_answer(self, question: str, memory: str) -> str:
        """Prefix up to (and including) 'Answer:\\n'.
        Used as the masked context for CE/NLL loss computation and as
        prefix_to_answer for attention span localisation.
        Character length of this string == answer_char_start."""
        return f"Question:\n{question}\n\nMemory:\n{memory}\n\nAnswer:\n"

    def _build_embedding_question_and_answer(self, question: str, answer: str) -> str:
        """Query text for embedding-based retrieval (asymmetric: query side).
        Memory is the document; question+answer is the query."""
        return f"Question:\n{question}\n\nAnswer:\n{answer}"

    def _normalize_prompt_mode(self, prompt_mode: str) -> str:
        prompt_mode = str(prompt_mode).strip().lower()
        if prompt_mode not in {"plain", "chat"}:
            raise ValueError(f"Unsupported prompt_mode: {prompt_mode}. Expected 'plain' or 'chat'.")
        return prompt_mode

    def _build_chat_user_content(self, question: str, memory: str) -> str:
        """User message body for chat/instruct-style LM scorers."""
        return (
            f"Question:\n{question}\n\n"
            f"Memory:\n{memory}"
        )

    def _build_chat_messages(self, question: str, memory: str, answer: str | None = None):
        """Shared chat message structure for LM-based scorers."""
        messages = [
            {"role": "system", "content": self.DEFAULT_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": self._build_chat_user_content(question, memory)},
        ]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return messages

    # ── Abstract interface ───────────────────────────────────────────────────────

    @property
    @abstractmethod
    def higher_is_better(self) -> bool:
        """
        Return True if a higher score means the memory is more relevant/better.
        Return False if a lower score is better (e.g., Loss/NLL).
        """
        pass

    @abstractmethod
    def score(self, question: str, answer_candidate: str, memory: str) -> float:
        """
        Score how well the memory matches/supports the answer_candidate for the given question.

        Args:
            question:         The original user question.
            answer_candidate: The model's raw response or extracted answer.
            memory:           The memory text to evaluate.

        Returns:
            A floating-point score.
        """
        pass
