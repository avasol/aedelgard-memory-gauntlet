"""Red-first acceptance tests for Track A real-MemPalace adapter, runner fixes, and CLI.

Covers:
1. adapters.mempalace_real.MemPalaceRealAdapter:
   - Uses real mempalace.convo_miner.chunk_exchanges + mempalace.palace.get_collection
     + mempalace.searcher.search_memories (verified via injectable module hooks or real package).
   - Stores chunks under wing=session.corridor, prefixes each chunk with [date:<date>],
     and exposes clean close() that cleans up temp dir when caller did not supply one.
   - Returns RetrievalResult with snippets, latency_ms, estimated_tokens, metadata.
2. tracks.track_a.loader:
   - _run_item / run_track_a_slice always calls adapter.close() in a try/finally (even on error).
   - Passes item.question_date into the probe prompt/question context when present.
   - Supports optional resume_existing=True (skipping already-written (adapter_key, item_id)
     pairs from outcomes.jsonl) and incremental flushing of outcomes.jsonl.
   - Groups/reuses an ingested adapter across items sharing the same haystack fingerprint
     when reuse_identical_haystacks=True (saves 5x ingest on LoCoMo's 10 conversations)
     while still isolating distinct haystacks (fresh adapter per unique haystack).
3. tracks.track_a.run_track_a (CLI runner):
   - Builds adapter factories for mempalace-real, aedelgard-live-overlaid, naive-rag,
     long-context (plus optional mem0-local / letta-local).
   - Supports --datasets (longmemeval,locomo), --limit-per-dataset, --adapters,
     --brain, --top-k, --output-dir, --resume, and --dry-run (ContextEchoBrain).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from gauntlet.contracts import RetrievalResult, SessionTurn
from tracks.track_a.loader import TrackAItem, run_track_a_slice


def _make_item(
    item_id: str,
    *,
    corridor: str = "conv-1",
    question: str = "When did we switch the database?",
    question_date: str = "2023-11-30",
    reference: str = "2023-08-10",
    user_msg: str = "We switched the database on 2023-08-10.",
    assistant_msg: str = "Noted: switched on 2023-08-10.",
) -> TrackAItem:
    return TrackAItem(
        dataset="locomo",
        item_id=item_id,
        category="temporal",
        question=question,
        reference_answer=reference,
        is_abstention=False,
        question_date=question_date,
        sessions=(
            SessionTurn(
                session_id=1,
                date="2023-08-10",
                corridor=corridor,
                user_message=user_msg,
                assistant_message=assistant_msg,
            ),
        ),
    )


class _RecordingBrain:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def answer(self, probe: Any, context: Any, session_index: int = 0) -> Any:
        q = getattr(probe, "question", str(probe))
        self.prompts.append(q)
        return types.SimpleNamespace(
            text="2023-08-10",
            latency_ms=1.0,
            input_tokens=10,
            output_tokens=4,
            usd_cost=0.0001,
        )


def test_track_a_loader_closes_adapter_and_passes_question_date(tmp_path: Path) -> None:
    closed: list[int] = []
    created: list[int] = []

    class _TrackedAdapter:
        name = "tracked"

        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.ingested = 0

        def ingest_session(self, turn: SessionTurn) -> None:
            self.ingested += 1

        def recall(self, query: str, *, corridor: str | None = None, top_k: int = 8) -> RetrievalResult:
            return RetrievalResult(snippets=("[date:2023-08-10] switched database",), latency_ms=1.0)

        def close(self) -> None:
            closed.append(self.idx)

    def factory() -> _TrackedAdapter:
        idx = len(created)
        created.append(idx)
        return _TrackedAdapter(idx)

    brain = _RecordingBrain()
    items = [
        _make_item("q1", corridor="c1", question_date="2023-11-30"),
        _make_item("q2", corridor="c2", question_date="2023-12-05", user_msg="Different haystack."),
    ]
    out_dir = tmp_path / "run1"
    run_track_a_slice(items, {"tracked": factory}, brain, out_dir)

    assert len(created) == 2
    assert sorted(closed) == [0, 1], f"expected every adapter closed, got {closed}"
    assert "2023-11-30" in brain.prompts[0], f"question_date missing from probe prompt: {brain.prompts[0]!r}"
    assert "2023-12-05" in brain.prompts[1], f"question_date missing from probe prompt: {brain.prompts[1]!r}"
    assert (out_dir / "RUN_OK").exists()


def test_track_a_loader_reuses_identical_haystack_and_supports_resume(tmp_path: Path) -> None:
    created = 0
    ingested_calls = 0
    closed = 0

    class _CountingAdapter:
        name = "counting"

        def ingest_session(self, turn: SessionTurn) -> None:
            nonlocal ingested_calls
            ingested_calls += 1

        def recall(self, query: str, *, corridor: str | None = None, top_k: int = 8) -> RetrievalResult:
            return RetrievalResult(snippets=("2023-08-10",), latency_ms=0.5)

        def close(self) -> None:
            nonlocal closed
            closed += 1

    def factory() -> _CountingAdapter:
        nonlocal created
        created += 1
        return _CountingAdapter()

    # Two items share the exact same haystack (like LoCoMo questions on one conversation),
    # third item has a different haystack.
    items = [
        _make_item("q1", corridor="conv-26", question="Question 1?"),
        _make_item("q2", corridor="conv-26", question="Question 2?"),
        _make_item("q3", corridor="conv-30", question="Question 3?", user_msg="Other conv."),
    ]
    out_dir = tmp_path / "run_reuse"
    brain = _RecordingBrain()
    run_track_a_slice(
        items,
        {"counting": factory},
        brain,
        out_dir,
        reuse_identical_haystacks=True,
    )
    assert created == 2, f"expected 2 adapters for 2 distinct haystacks, got {created}"
    assert ingested_calls == 2, f"expected 2 session ingests, got {ingested_calls}"
    assert closed == 2, f"expected 2 closes, got {closed}"

    # Now test resume: pre-seed outcomes.jsonl with q1, run with resume_existing=True.
    out_dir2 = tmp_path / "run_resume"
    out_dir2.mkdir(parents=True)
    first_line = (out_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()[0]
    (out_dir2 / "outcomes.jsonl").write_text(first_line + "\n", encoding="utf-8")

    brain2 = _RecordingBrain()
    created_before = created
    run_track_a_slice(
        items,
        {"counting": factory},
        brain2,
        out_dir2,
        reuse_identical_haystacks=True,
        resume_existing=True,
    )
    # q1 should be skipped; only q2 and q3 should hit the brain
    assert len(brain2.prompts) == 2, f"expected 2 newly answered items on resume, got {len(brain2.prompts)}"
    lines = (out_dir2 / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert (out_dir2 / "RUN_OK").exists()


def test_mempalace_real_adapter_uses_chunk_exchanges_and_search_memories(tmp_path: Path) -> None:
    from adapters.mempalace_real import MemPalaceRealAdapter

    added_docs: list[str] = []
    added_metas: list[dict[str, Any]] = []
    search_calls: list[dict[str, Any]] = []

    class _FakeCol:
        def add(self, *, documents: list[str], metadatas: list[dict[str, Any]], ids: list[str]) -> None:
            added_docs.extend(documents)
            added_metas.extend(metadatas)

    def _fake_chunk_exchanges(text: str) -> list[dict[str, str]]:
        return [{"content": text[:120]}, {"content": text[120:] or text[:40]}]

    def _fake_get_collection(palace_path: str, create: bool = True) -> _FakeCol:
        Path(palace_path).mkdir(parents=True, exist_ok=True)
        return _FakeCol()

    def _fake_search_memories(
        query: str,
        *,
        palace_path: str,
        wing: str | None = None,
        n_results: int = 8,
    ) -> dict[str, Any]:
        search_calls.append({"query": query, "palace_path": palace_path, "wing": wing, "n_results": n_results})
        return {
            "results": [
                {"text": added_docs[0], "similarity": 0.91, "wing": wing, "room": "sessions"}
            ]
        }

    adapter = MemPalaceRealAdapter(
        palace_dir=tmp_path / "palace",
        chunk_fn=_fake_chunk_exchanges,
        get_collection_fn=_fake_get_collection,
        search_fn=_fake_search_memories,
    )
    turn = SessionTurn(
        session_id=1,
        date="2023-07-17",
        corridor="lme-07741c44",
        user_message="I initially keep my old sneakers under my bed.",
        assistant_message="Got it, old sneakers under the bed.",
    )
    adapter.ingest_session(turn)
    res = adapter.recall("Where do I initially keep my old sneakers?", corridor="lme-07741c44", top_k=5)
    adapter.close()

    assert len(added_docs) == 2
    assert all("[date:2023-07-17]" in d for d in added_docs)
    assert all(m["wing"] == "lme-07741c44" for m in added_metas)
    assert len(search_calls) == 1
    assert search_calls[0]["wing"] == "lme-07741c44"
    assert search_calls[0]["n_results"] == 5
    assert isinstance(res, RetrievalResult)
    assert len(res.snippets) == 1
    assert "under my bed" in res.snippets[0]


def test_track_a_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    from tracks.track_a.run_track_a import build_parser, main

    parser = build_parser()
    args = parser.parse_args(
        [
            "--output-dir",
            str(tmp_path / "out"),
            "--datasets",
            "locomo",
            "--adapters",
            "naive-rag,long-context",
            "--limit-per-dataset",
            "2",
            "--dry-run",
        ]
    )
    assert args.dry_run is True
    assert args.limit_per_dataset == 2

    # Run against the real frozen LoCoMo dataset on disk if present
    locomo_path = Path(__file__).resolve().parents[1] / "runs" / "_datasets" / "locomo10.json"
    if locomo_path.exists():
        rc = main(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--datasets",
                "locomo",
                "--adapters",
                "naive-rag",
                "--limit-per-dataset",
                "2",
                "--dry-run",
                "--locomo-path",
                str(locomo_path),
            ]
        )
        assert rc == 0
        assert (tmp_path / "out" / "RUN_OK").exists()
        summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
        assert "naive-rag" in summary.get("adapters", {})
