"""Unit tests for Step 1.15a: Parallel Map-Reduce full-document Deep Read engine."""

import asyncio
from typing import Any
from uuid import uuid4

from app.schemas.chat import LLMChatOutput
from app.schemas.presets import TenantBotConfig
from app.services.rag.llm_client import LLMCompletionResult
from app.services.rag.map_reduce import pack_chunk_batches, run_map_reduce_synthesis
from app.services.rag.retriever import RetrievedChunk


def _chunk(idx: int, content: str, heading: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="poe2_patch_notes.txt",
        source_uri="upload://poe2_patch_notes.txt",
        chunk_index=idx,
        content=content,
        metadata_json={"heading_path": heading} if heading else {},
        similarity=1.0,
    )


class _StubMapReduceLLM:
    def __init__(self) -> None:
        self.map_calls = 0
        self.reduce_calls = 0

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1400,
    ) -> tuple[str, dict[str, Any], str]:
        self.map_calls += 1
        user_msg = messages[-1]["content"]
        hits: list[str] = []
        if "Witch Hunter" in user_msg:
            hits.append("- **Witch Hunter**: Sorcery Ward cap nerfed 32000 -> 5000")
        if "Spectres" in user_msg:
            hits.append("- **Spectres (Bug Fix)**: ~55% less damage at level 20")
        if hits:
            return "\n".join(hits), {"total_tokens": 50}, "stub"
        return "NONE", {"total_tokens": 10}, "stub"

    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        self.reduce_calls += 1
        user_msg = messages[-1]["content"]
        assert "Witch Hunter" in user_msg
        assert "Spectres" in user_msg
        return LLMCompletionResult(
            output=LLMChatOutput(
                answer=(
                    "The patch notes cover major Ascendancy and Bug Fix nerfs.\n\n"
                    "**Nerfs**\n"
                    "- **Witch Hunter**: Sorcery Ward cap reduced from 32,000 to 5,000.\n"
                    "- **Spectres**: ~55% less damage at level 20."
                ),
                citations=["poe2_patch_notes.txt"],
                needs_human=False,
                next_stage="qualifying",
            ),
            token_usage={"total_tokens": 120},
            model="stub",
        )


def test_pack_chunk_batches_covers_100_percent_without_dropping_tail() -> None:
    chunks = [_chunk(i, f"Section {i}: " + ("x" * 1000)) for i in range(210)]
    batches = pack_chunk_batches(chunks, max_chars=36_000, max_batches=8)
    assert 1 <= len(batches) <= 8
    total_packed = sum(len(b) for b in batches)
    assert total_packed == 210
    assert batches[0][0].chunk_index == 0
    assert batches[-1][-1].chunk_index == 209


def test_run_map_reduce_synthesis_reads_first_and_last_slices() -> None:
    chunks = [
        _chunk(0, "Witch Hunter Sorcery Ward cap slashed from 32000 to 5000." + (" filler" * 3500)),
        _chunk(1, "Minor cosmetic audio tweak." + (" filler" * 3500)),
        _chunk(2, "Bug Fix: Spectres deal ~55% less damage at gem level 20." + (" filler" * 3500)),
    ]
    llm = _StubMapReduceLLM()
    res = asyncio.run(
        run_map_reduce_synthesis(
            tenant_name="Wisp Test",
            bot_config=TenantBotConfig(),
            system_prompt_overrides=None,
            chunks=chunks,
            user_query="what is buffed and nerfed",
            current_stage="new",
            llm_client=llm,
            virtual_key=None,
        )
    )
    assert llm.map_calls == res.batches_total
    assert llm.reduce_calls == 1
    assert res.total_chunks_read == 3
    assert "Witch Hunter" in res.completion.output.answer
    assert "Spectres" in res.completion.output.answer
    assert res.total_token_usage["total_tokens"] >= 120
