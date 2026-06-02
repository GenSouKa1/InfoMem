from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from recurrent.impls.memory import TEMPLATE as UPDATE_MEMORY_TEMPLATE
from recurrent.impls.memory import TEMPLATE_FINAL_BOXED as FINAL_TEMPLATE_BOXED

from .backends import ChatCompletionConfig, OpenAICompatibleBackend, run_concurrently
from .extraction import extract_solution
from .schema import EvalResult, EvalSample, MemoryStep


@dataclass
class MemoryAgentConfig:
    chunk_size: int = 5000
    max_context_tokens: int | None = None
    update_max_tokens: int = 1024
    final_max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    no_memory: str = "No previous memory"
    update_template: str = UPDATE_MEMORY_TEMPLATE
    final_template: str = FINAL_TEMPLATE_BOXED
    record_steps: bool = True
    record_prompts: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def boxed(cls, **kwargs: Any) -> "MemoryAgentConfig":
        return cls(final_template=FINAL_TEMPLATE_BOXED, **kwargs)


class MemoryAgentRunner:
    def __init__(
        self,
        *,
        backend: OpenAICompatibleBackend,
        tokenizer: Any,
        model: str,
        config: MemoryAgentConfig | None = None,
    ) -> None:
        self.backend = backend
        self.tokenizer = tokenizer
        self.model = model
        self.config = config or MemoryAgentConfig()

    async def run(self, sample: EvalSample) -> EvalResult:
        try:
            return await self._run(sample)
        except Exception as exc:
            return EvalResult(
                sample_id=sample.id,
                answer="",
                memory="",
                raw_response="",
                error=str(exc),
            )

    async def _run(self, sample: EvalSample) -> EvalResult:
        query = sample.query.strip()
        context = sample.context.strip()

        context_ids = self._encode(context)
        original_context_tokens = len(context_ids)
        context_ids = self._clip_context_ids(context_ids)

        memory = self.config.no_memory
        steps: list[MemoryStep] = []
        num_chunks = 0
        for step_id, start in enumerate(range(0, len(context_ids), self.config.chunk_size)):
            num_chunks += 1
            end = min(start + self.config.chunk_size, len(context_ids))
            chunk_ids = context_ids[start:end]
            prompt = self.config.update_template.format(
                prompt=query,
                memory=memory,
                chunk=self._decode(chunk_ids),
            )
            response = await self.backend.complete(
                messages=[{"role": "user", "content": prompt}],
                config=ChatCompletionConfig(
                    model=self.model,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    max_tokens=self.config.update_max_tokens,
                    extra_body=dict(self.config.extra_body),
                ),
            )
            next_memory, _ = extract_solution(response)
            memory = (next_memory if next_memory is not None else response).strip()
            if self.config.record_steps:
                steps.append(
                    MemoryStep(
                        step=step_id,
                        start_token=start,
                        end_token=end,
                        chunk_token_count=len(chunk_ids),
                        response=response,
                        memory=memory,
                        prompt=prompt if self.config.record_prompts else None,
                    )
                )

        final_prompt = self.config.final_template.format(prompt=query, memory=memory)
        raw_response = await self.backend.complete(
            messages=[{"role": "user", "content": final_prompt}],
            config=ChatCompletionConfig(
                model=self.model,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.final_max_tokens,
                extra_body=dict(self.config.extra_body),
            ),
        )

        answer, _ = extract_solution(raw_response)
        answer = (answer if answer is not None else raw_response).strip()
        return EvalResult(
            sample_id=sample.id,
            answer=answer,
            memory=memory,
            raw_response=raw_response,
            steps=steps,
            usage={
                "original_context_tokens": original_context_tokens,
                "used_context_tokens": len(context_ids),
                "chunk_size": self.config.chunk_size,
                "num_chunks": num_chunks,
            },
        )

    async def run_many(self, samples: list[EvalSample], *, max_concurrency: int = 64) -> list[EvalResult]:
        return await run_concurrently([self.run(sample) for sample in samples], max_concurrency)

    def _encode(self, text: str) -> list[int]:
        try:
            return list(self.tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return list(self.tokenizer.encode(text))

    def _decode(self, token_ids: list[int]) -> str:
        try:
            return self.tokenizer.decode(token_ids, skip_special_tokens=False)
        except TypeError:
            return self.tokenizer.decode(token_ids)

    def _clip_context_ids(self, token_ids: list[int]) -> list[int]:
        max_tokens = self.config.max_context_tokens
        if max_tokens is None or len(token_ids) <= max_tokens:
            return token_ids
        first = max_tokens // 2
        second = max_tokens - first
        return token_ids[:first] + token_ids[-second:]
