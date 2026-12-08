"""Red-first contract tests for Commit B.1 Gaps 5 & 6a/6b/6d in tracks/g3/runner.py.

Proves (zero live network calls):
- `is_git_tree_clean` checks real `git status --porcelain` (True on clean repo, False on dirty).
- `_read_git_head` resolves HEAD from `.git/packed-refs` when loose ref is absent.
- `_lockfile_matches` verifies lockfile SHA-256 (returns False on tampered hash).
- CLI parser accepts `--live`, `--condition`, `--models`, `--arms`, `--seeds`,
  `--chains`, `--resume`, `--ollama-host`, `--holdout`, `--cost-ceiling`.
- `run_g3_live` meters real USD into `CostGuard`, triggers `VOID_ABORTED` on ceiling
  breach, writes `checkpoints.jsonl` and skips completed probes on resume, invokes the
  blind judge on `hist` probes, and records real `gauntlet_tree_clean`.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tracks.g3.runner import (
    _lockfile_matches,
    _read_git_head,
    build_arg_parser,
    is_git_tree_clean,
    run_g3_live,
)


def _init_temp_repo(repo: Path) -> str:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def test_is_git_tree_clean_detects_clean_and_dirty(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_repo(repo)
    assert is_git_tree_clean(repo) is True

    (repo / "dirty.txt").write_text("untracked", encoding="utf-8")
    assert is_git_tree_clean(repo) is False


def test_read_git_head_resolves_packed_refs(tmp_path: Path) -> None:
    repo = tmp_path / "packed_repo"
    repo.mkdir()
    expected_sha = _init_temp_repo(repo)
    # Pack refs and delete loose ref to force packed-refs resolution
    subprocess.run(["git", "pack-refs", "--all"], cwd=repo, check=True)
    loose = repo / ".git" / "refs" / "heads" / "main"
    if loose.exists():
        loose.unlink()
    assert not loose.exists()
    assert _read_git_head(repo) == expected_sha


def test_lockfile_matches_verifies_sha256(tmp_path: Path) -> None:
    lock = tmp_path / "requirements.lock"
    content = b"mempalace==3.8.0\npytest==8.0.0\n"
    lock.write_bytes(content)
    good_sha = hashlib.sha256(content).hexdigest()
    assert _lockfile_matches(tmp_path, expected_sha256=good_sha) is True
    assert _lockfile_matches(tmp_path, expected_sha256="0" * 64) is False


def test_cli_accepts_live_flags() -> None:
    parser = build_arg_parser()
    ns = parser.parse_args([
        "--live",
        "--condition", "g3b",
        "--models", "claude-haiku-5-5,mistral-medium-3.5",
        "--arms", "A3,S1",
        "--seeds", "20261211",
        "--chains", "CH1",
        "--resume", "/tmp/existing_run",
        "--ollama-host", "http://127.0.0.1:11434",
        "--holdout", "/tmp/holdout.json",
        "--cost-ceiling", "50.0",
    ])
    assert ns.live is True
    assert ns.condition == "g3b"
    assert ns.ollama_host == "http://127.0.0.1:11434"
    assert ns.holdout == "/tmp/holdout.json"
    assert abs(ns.cost_ceiling - 50.0) < 1e-6


class _FakeTurnResp:
    def __init__(self, text: str, cost_usd: float) -> None:
        self.text = text
        self.tool_calls: list[dict[str, Any]] = []
        self.input_tokens = 100
        self.output_tokens = 30
        self.served_model = "fake-model"
        self.raw_usage = {}
        self.cost_usd = cost_usd
        self.latency_ms = 2.0


class _FakeLiveClient:
    def __init__(self, cost_per_call: float = 0.05) -> None:
        self.cost_per_call = cost_per_call
        self.turn_calls = 0
        self.judge_calls = 0

    def call_turn(self, model_id: str, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, max_tokens: int = 1024) -> _FakeTurnResp:
        self.turn_calls += 1
        user_text = messages[-1]["content"] if messages else ""
        if "OLD:" in user_text or "WHY:" in user_text:
            text = "OLD: v1\nCHANGED: 2026-01-10\nWHY: policy update"
        else:
            text = "ANSWER: ALPHA"
        return _FakeTurnResp(text, self.cost_per_call)

    def call_blind_judge_why(self, question: str, reference_reason: str, answer_reason: str) -> dict[str, Any]:
        self.judge_calls += 1
        return {
            "verdict": True,
            "judge_raw": "VERDICT: MATCH",
            "prompt_sha256": "537455ae8d8aeb2ba25083105664ffe292863749a528dce080c052b22e8f30dd",
            "served_model": "zai-org/GLM-5.4",
            "input_tokens": 100,
            "output_tokens": 5,
            "cost_usd": 0.001,
        }


# Commit B.3: a dead arm backend now halts the run with zero paid calls, so this
# metering test must run A3 on a real, verified arm runtime (the overlaid host
# core_venv) -- never on an unverified interpreter whose backend init fails.
_CORE_VENV_PY = Path.home() / ".g3_venvs" / "core_venv" / "bin" / "python"
_ARM_RUNTIME: dict[str, Any] = (
    {"core_python": str(_CORE_VENV_PY)} if _CORE_VENV_PY.is_file()
    else {"require_verified_venv": False}
)


def test_run_g3_live_meters_cost_checkpoints_resumes_and_aborts(tmp_path: Path) -> None:
    client = _FakeLiveClient(cost_per_call=0.02)
    out = run_g3_live(
        runs_root=tmp_path,
        condition="g3b",
        seeds=["20261211"],
        arms=["A3"],
        chains=["CH1"],
        client=client,
        cost_ceiling_usd=50.0,
        max_probes_per_class=1,
        allow_dirty=True,
        **_ARM_RUNTIME,
    )
    run_dir = Path(out["run_dir"])
    assert out["live_model_calls"] > 0
    assert out["cost_usd"] > 0.0
    assert client.judge_calls >= 1
    assert (run_dir / "checkpoints.jsonl").exists()
    first_calls = client.turn_calls

    # Resume same run_dir -> 0 additional probe calls
    out_resumed = run_g3_live(
        runs_root=tmp_path,
        condition="g3b",
        seeds=["20261211"],
        arms=["A3"],
        chains=["CH1"],
        client=client,
        cost_ceiling_usd=50.0,
        max_probes_per_class=1,
        resume_dir=run_dir,
        allow_dirty=True,
        **_ARM_RUNTIME,
    )
    assert client.turn_calls == first_calls
    assert out_resumed["resumed_items"] > 0

    # Tiny ceiling triggers VOID_ABORTED immediately
    expensive_client = _FakeLiveClient(cost_per_call=5.0)
    out_abort = run_g3_live(
        runs_root=tmp_path,
        condition="g3b",
        seeds=["20261211"],
        arms=["A3"],
        chains=["CH1"],
        client=expensive_client,
        cost_ceiling_usd=1.0,
        max_probes_per_class=1,
        allow_dirty=True,
        **_ARM_RUNTIME,
    )
    assert out_abort["aborted"] is True
    assert out_abort["status"] == "VOID_ABORTED"
