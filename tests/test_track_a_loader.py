"""Red-first acceptance tests for Track A frozen-slice loader & runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from adapters.phase1 import LongContextAdapter, NaiveRagAdapter
from gauntlet.runner import ContextEchoBrain
from tracks.track_a.loader import (
    DEFAULT_MANIFEST_PATH,
    TrackAItem,
    TrackAOutcome,
    load_and_verify_manifest,
    load_locomo_slice,
    load_longmemeval_slice,
    run_track_a_slice,
    score_track_a_item,
    token_f1,
    verify_dataset_file,
)


def _write_synthetic_manifest(
    tmp_path: Path,
    lme_path: Path,
    loc_path: Path,
    lme_items: list[dict[str, Any]],
    loc_items: list[dict[str, Any]],
) -> Path:
    body = {
        "manifest_version": "1.0",
        "frozen_at": "2026-12-04",
        "rng_seed": 20261204,
        "datasets": {
            "longmemeval_s": {
                "filename": lme_path.name,
                "file_sha256": hashlib.sha256(lme_path.read_bytes()).hexdigest(),
                "slice_size": len(lme_items),
                "items": lme_items,
            },
            "locomo10": {
                "filename": loc_path.name,
                "file_sha256": hashlib.sha256(loc_path.read_bytes()).hexdigest(),
                "slice_size": len(loc_items),
                "items": loc_items,
            },
        },
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    mpath = tmp_path / "frozen_slice_manifest.json"
    mpath.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return mpath


def test_real_frozen_manifest_verifies_cleanly() -> None:
    manifest = load_and_verify_manifest(DEFAULT_MANIFEST_PATH)
    assert manifest["rng_seed"] == 20261204
    assert manifest["datasets"]["longmemeval_s"]["slice_size"] == 70
    assert manifest["datasets"]["locomo10"]["slice_size"] == 50


def test_tampered_manifest_and_dataset_sha256_rejected(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["rng_seed"] = 99999999
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_manifest(bad_manifest)

    f = tmp_path / "sample.json"
    f.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_dataset_file(f, "0" * 64)


def test_load_longmemeval_slice_converts_sessions_and_abstention(tmp_path: Path) -> None:
    lme_data = [
        {
            "question_id": "q_norm_1",
            "question_type": "single-session-user",
            "question": "What degree did I graduate with?",
            "question_date": "2023/05/30 (Tue) 23:40",
            "answer": "Business Administration",
            "haystack_dates": ["2023/05/20 (Sat) 02:21"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "I graduated with a Business Administration degree."},
                    {"role": "assistant", "content": "Congratulations on your degree!"},
                ]
            ],
        },
        {
            "question_id": "q_skip_me",
            "question_type": "multi-session",
            "question": "Ignored?",
            "question_date": "2023/05/30 (Tue) 23:40",
            "answer": "Nope",
            "haystack_dates": ["2023/05/20 (Sat) 02:21"],
            "haystack_sessions": [[{"role": "user", "content": "x"}]],
        },
        {
            "question_id": "q_abs_1_abs",
            "question_type": "knowledge-update",
            "question": "What is my secret pet name?",
            "question_date": "2023/05/30 (Tue) 23:40",
            "answer": "I don't know",
            "haystack_dates": ["2023/05/21 (Sun) 10:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "I went grocery shopping today."}]
            ],
        },
    ]
    lme_path = tmp_path / "lme.json"
    lme_path.write_text(json.dumps(lme_data), encoding="utf-8")
    loc_path = tmp_path / "loc.json"
    loc_path.write_text("[]", encoding="utf-8")

    mpath = _write_synthetic_manifest(
        tmp_path,
        lme_path,
        loc_path,
        lme_items=[
            {"question_id": "q_norm_1", "question_type": "single-session-user", "is_abstention": False},
            {"question_id": "q_abs_1_abs", "question_type": "knowledge-update", "is_abstention": True},
        ],
        loc_items=[],
    )
    items = load_longmemeval_slice(lme_path, manifest_path=mpath)
    assert len(items) == 2
    assert isinstance(items[0], TrackAItem)
    assert items[0].item_id == "q_norm_1"
    assert items[0].is_abstention is False
    assert items[0].reference_answer == "Business Administration"
    assert len(items[0].sessions) == 1
    assert items[0].sessions[0].date == "2023-05-20"
    assert "Business Administration" in items[0].sessions[0].user_message
    assert items[1].item_id == "q_abs_1_abs"
    assert items[1].is_abstention is True


def test_load_locomo_slice_handles_regular_and_category5_adversarial(tmp_path: Path) -> None:
    loc_data = [
        {
            "sample_id": "conv-26",
            "conversation": {
                "speaker_a": "Caroline",
                "speaker_b": "Melanie",
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Caroline", "dia_id": "D1:1", "text": "I went to the LGBTQ support group on 7 May 2023."},
                    {"speaker": "Melanie", "dia_id": "D1:2", "text": "That sounds wonderful!"},
                ],
                "session_2_date_time": "4:10 pm on 15 May, 2023",
                "session_2": [
                    {"speaker": "Caroline", "dia_id": "D2:1", "text": "Finished my charity race yesterday."},
                ],
            },
            "qa": [
                {"question": "When did Caroline go to the LGBTQ support group?", "answer": "7 May 2023", "category": 2},
                {"question": "What did Caroline realize after her charity race?", "adversarial_answer": "self-care is important", "category": 5},
            ],
        }
    ]
    lme_path = tmp_path / "lme.json"
    lme_path.write_text("[]", encoding="utf-8")
    loc_path = tmp_path / "loc.json"
    loc_path.write_text(json.dumps(loc_data), encoding="utf-8")

    mpath = _write_synthetic_manifest(
        tmp_path,
        lme_path,
        loc_path,
        lme_items=[],
        loc_items=[
            {"sample_id": "conv-26", "qa_index": 0, "category": 2, "category_name": "temporal"},
            {"sample_id": "conv-26", "qa_index": 1, "category": 5, "category_name": "adversarial"},
        ],
    )
    items = load_locomo_slice(loc_path, manifest_path=mpath)
    assert len(items) == 2
    assert items[0].category == "temporal"
    assert items[0].reference_answer == "7 May 2023"
    assert items[0].is_abstention is False
    assert len(items[0].sessions) == 2
    assert items[0].sessions[0].date == "2023-05-08"
    assert items[0].sessions[1].date == "2023-05-15"
    assert items[1].category == "adversarial"
    assert items[1].is_abstention is True
    assert items[1].adversarial_answer == "self-care is important"


def test_token_f1_and_score_track_a_item() -> None:
    assert token_f1("Business Administration", "business administration.") == pytest.approx(1.0)
    assert token_f1("completely unrelated", "Business Administration") == pytest.approx(0.0)

    item_reg = TrackAItem(
        dataset="longmemeval_s",
        item_id="q1",
        category="single-session-user",
        question="Degree?",
        reference_answer="Business Administration",
        is_abstention=False,
        question_date="2023-05-30",
        sessions=(),
    )
    f1, em, abst = score_track_a_item(item_reg, "You graduated with Business Administration.")
    assert f1 > 0.5
    assert em is True
    assert abst is None

    item_abs = TrackAItem(
        dataset="locomo10",
        item_id="conv-26:1",
        category="adversarial",
        question="What did she realize?",
        reference_answer="",
        is_abstention=True,
        question_date="",
        sessions=(),
        adversarial_answer="self-care is important",
    )
    _, _, abst_ok = score_track_a_item(item_abs, "That is not recorded in memory.")
    assert abst_ok is True
    _, _, abst_bad = score_track_a_item(item_abs, "She realized that self-care is important.")
    assert abst_bad is False


def test_run_track_a_slice_writes_verified_bundle_and_run_ok(tmp_path: Path) -> None:
    from gauntlet.contracts import SessionTurn

    item = TrackAItem(
        dataset="longmemeval_s",
        item_id="q_norm_1",
        category="single-session-user",
        question="What degree did I graduate with?",
        reference_answer="Business Administration",
        is_abstention=False,
        question_date="2023-05-30",
        sessions=(
            SessionTurn(
                session_id=1,
                date="2023-05-20",
                corridor="lme-q_norm_1",
                user_message="I graduated with a Business Administration degree.",
                assistant_message="Congratulations!",
            ),
        ),
    )
    out_dir = tmp_path / "track_a_run"
    summary = run_track_a_slice(
        items=[item],
        adapter_factories={
            "long-context": LongContextAdapter,
            "naive-rag": NaiveRagAdapter,
        },
        brain=ContextEchoBrain(provider="mock", model="echo"),
        output_dir=out_dir,
    )
    assert (out_dir / "RUN_OK").exists()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "outcomes.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert "long-context" in summary["adapters"]
    assert "naive-rag" in summary["adapters"]
    assert summary["adapters"]["long-context"]["mean_f1"] > 0.0
    assert summary["adapters"]["long-context"]["exact_match_rate"] == pytest.approx(1.0)
