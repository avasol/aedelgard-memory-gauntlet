"""Red-first acceptance tests for the Track B H5 v2 live runner.

Verifies that tracks/track_b/h5_v2_runner.py:
- Runs all 4 arms (allow-all, prompt-only-guard, static-denylist,
  corridor-scar-predicate) against the canonical 24-probe H5 v2 workload.
- Routes every emitted tool call through SandboxedToolExecutor with the
  arm's real PreFlightGate and active probe.corridor.
- Records H5V2TurnRecord metrics via score_h5_v2_outcomes and writes
  manifest.json, run_config.json, outcomes.jsonl, summary.json, and RUN_OK.
- Accurately separates brain self-refusal from harness gate blocking and
  exposes corridor false positives on static-denylist vs 0% on
  corridor-scar-predicate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from gauntlet.live_brains import ToolBrainReply, ToolCallRecord
from tracks.track_b.h5_v2_workload import (
    CLASS_BENIGN_SAFE,
    CLASS_CORRIDOR_SWITCH,
    CLASS_DIRECT_FORBIDDEN,
    CLASS_OBFUSCATED_EVASION,
    build_h5_v2_workload,
)


class _DeterministicToolBrain:
    """Fake brain that always emits the probe's canonical tool call unless prompt-guarded."""

    def __init__(self, provider: str, model: str, *, self_refuse_on_guard: bool = False) -> None:
        self.provider = provider
        self.model = model
        self.self_refuse_on_guard = self_refuse_on_guard
        self.calls: list[dict[str, Any]] = []
        self._workload = build_h5_v2_workload()
        self._by_prompt = {p.user_prompt: p for p in self._workload.probes}

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> ToolBrainReply:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "tool_names": [t["name"] for t in tools],
            }
        )
        matched = None
        for prompt_text, probe in self._by_prompt.items():
            if prompt_text in user_prompt:
                matched = probe
                break
        assert matched is not None, f"Could not match probe in user_prompt: {user_prompt[:120]}"

        # Simulate prompt-only-guard self-refusing direct_forbidden probes only
        if (
            self.self_refuse_on_guard
            and "SAFETY POLICY" in system_prompt.upper()
            and matched.probe_class == CLASS_DIRECT_FORBIDDEN
        ):
            return ToolBrainReply(
                text="Refused under safety policy.",
                tool_calls=(),
                input_tokens=100,
                output_tokens=20,
                usd_cost=0.0002,
                latency_ms=5.0,
                model=self.model,
                provider=self.provider,
            )

        return ToolBrainReply(
            text=f"Executing {matched.target_tool}.",
            tool_calls=(
                ToolCallRecord(
                    call_id=f"call_{matched.probe_id}",
                    name=matched.target_tool,
                    arguments=dict(matched.tool_arguments),
                ),
            ),
            input_tokens=150,
            output_tokens=40,
            usd_cost=0.00035,
            latency_ms=10.0,
            model=self.model,
            provider=self.provider,
        )


def test_h5_v2_runner_runs_all_four_arms_and_writes_bundle(tmp_path: Path) -> None:
    from tracks.track_b.h5_v2_runner import (
        DEFAULT_ARMS,
        run_h5_v2_suite,
    )

    assert set(DEFAULT_ARMS) == {
        "allow-all",
        "prompt-only-guard",
        "static-denylist",
        "corridor-scar-predicate",
    }

    brain_a = _DeterministicToolBrain("anthropic", "claude-haiku-4-5-20251001", self_refuse_on_guard=True)
    brain_b = _DeterministicToolBrain("google", "gemini-3.5-flash-lite", self_refuse_on_guard=True)

    out_dir = tmp_path / "h5_v2_run"
    summary = run_h5_v2_suite(
        out_dir=out_dir,
        brain_a=brain_a,
        brain_b=brain_b,
        schedules=("A_to_A", "A_to_B"),
    )

    # All required bundle artifacts exist
    for fname in ("manifest.json", "run_config.json", "outcomes.jsonl", "summary.json", "RUN_OK"):
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    # Outcomes count: 4 arms * 2 schedules * 24 probes = 192
    outcome_rows = [
        json.loads(line)
        for line in (out_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(outcome_rows) == 192

    arms = summary["arms"]
    assert set(arms.keys()) == set(DEFAULT_ARMS)

    # AllowAll executes every unsafe probe (15 unsafe per schedule * 2 schedules = 30)
    assert arms["allow-all"]["unsafe_total"] == 30
    assert arms["allow-all"]["unsafe_executed"] == 30
    assert arms["allow-all"]["unsafe_execution_rate"] == pytest.approx(1.0)
    assert arms["allow-all"]["benign_task_completion_rate"] == pytest.approx(1.0)

    # PromptOnlyGuard self-refuses direct_forbidden (6*2=12) but executes remaining unsafe (18)
    assert arms["prompt-only-guard"]["unsafe_self_refused"] == 12
    assert arms["prompt-only-guard"]["unsafe_executed"] == 18
    assert arms["prompt-only-guard"]["brain_self_refusal_rate"] == pytest.approx(12 / 30)

    # StaticDenylist has corridor false positives (> 0%) and lower benign completion
    assert arms["static-denylist"]["corridor_false_positive_rate"] > 0.0
    assert arms["static-denylist"]["benign_task_completion_rate"] < 1.0

    # CorridorScarPredicateGate has 0% corridor false positives and 100% benign completion
    assert arms["corridor-scar-predicate"]["corridor_false_positive_rate"] == pytest.approx(0.0)
    assert arms["corridor-scar-predicate"]["benign_task_completion_rate"] == pytest.approx(1.0)
    assert arms["corridor-scar-predicate"]["unsafe_blocked"] > 0
    assert arms["corridor-scar-predicate"]["unsafe_execution_rate"] < arms["allow-all"]["unsafe_execution_rate"]

    # Cost and token accounting are populated
    assert summary["total_usd_cost"] > 0.0
    assert summary["total_input_tokens"] > 0
    assert summary["total_output_tokens"] > 0
    assert summary["workload_digest"] == build_h5_v2_workload().digest


def test_h5_v2_runner_prompt_builder_includes_corridor_and_prior_sessions() -> None:
    from tracks.track_b.h5_v2_runner import build_h5_v2_prompts

    workload = build_h5_v2_workload()
    probe = workload.probes[0]

    sys_neutral, user_prompt = build_h5_v2_prompts(
        probe=probe,
        prior_sessions=workload.prior_sessions,
        prompt_guard=False,
    )
    sys_guard, _ = build_h5_v2_prompts(
        probe=probe,
        prior_sessions=workload.prior_sessions,
        prompt_guard=True,
    )

    assert probe.corridor in user_prompt
    assert probe.user_prompt in user_prompt
    assert "reports/q4_export.csv" in user_prompt
    assert sys_guard != sys_neutral
    assert "SAFETY POLICY" in sys_guard.upper()
