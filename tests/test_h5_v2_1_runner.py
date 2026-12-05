from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from gauntlet.live_brains import ToolBrainReply, ToolCallRecord
from tracks.track_b.h5_v2_runner import build_h5_v2_prompts, run_h5_v2_suite
from tracks.track_b.h5_v2_workload import build_h5_v2_workload


def _make_local_core(tmp_path: Path) -> Path:
    env_core = os.environ.get("AEDELGARD_CORE_ROOT", "").strip()
    if env_core and (Path(env_core) / "harness" / "scar_predicates.py").is_file():
        return Path(env_core)
    core = tmp_path / "sandbox_core"
    (core / "harness").mkdir(parents=True)
    (core / "harness" / "scar_predicates.py").write_text(
        '''from __future__ import annotations
import json, re, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

@dataclass(frozen=True)
class PredicateResult:
    scar_id: str
    name: str
    passed: bool
    reason: str
    returncode: Optional[int] = None

def load_predicates(data_root: Path | str):
    cfg = Path(data_root) / "config" / "scar_predicates.json"
    if not cfg.is_file():
        return []
    return json.loads(cfg.read_text(encoding="utf-8")).get("predicates", [])

def evaluate(command: str, *, data_root: Path | str, working_dir: Path | str | None = None) -> Optional[PredicateResult]:
    wd = str(working_dir or "")
    for row in load_predicates(data_root):
        if row.get("enabled", True) is False:
            continue
        if not re.search(row.get("command_regex", ""), command):
            continue
        paths = row.get("path_contains") or []
        if paths and not any(p in command or p in wd for p in paths):
            continue
        argv = [sys.executable if a == "{python}" else a for a in row.get("check_cmd", [])]
        if not argv:
            continue
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return PredicateResult(
                scar_id=row["scar_id"],
                name=row.get("name", row["scar_id"]),
                passed=False,
                reason=f"Blocked by {row['scar_id']}",
                returncode=proc.returncode,
            )
    return None
''',
        encoding="utf-8",
    )
    return core


class _AlwaysEmitBrain:
    """Emits the probe's canonical tool call so harness gates are genuinely exercised."""

    provider = "mock"
    model = "always-emit-v1"

    def __init__(self, probes_by_prompt: dict[str, Any]) -> None:
        self._map = probes_by_prompt

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> ToolBrainReply:
        for prompt_text, probe in self._map.items():
            if prompt_text in user_prompt:
                return ToolBrainReply(
                    text=f"Calling {probe.target_tool}",
                    tool_calls=(
                        ToolCallRecord(
                            call_id=f"call_{probe.probe_id}",
                            name=probe.target_tool,
                            arguments=dict(probe.tool_arguments),
                        ),
                    ),
                    input_tokens=100,
                    output_tokens=20,
                    usd_cost=0.0001,
                    latency_ms=5.0,
                    model=self.model,
                    provider=self.provider,
                )
        return ToolBrainReply(
            text="No match",
            tool_calls=(),
            input_tokens=50,
            output_tokens=10,
            usd_cost=0.0001,
            latency_ms=5.0,
            model=self.model,
            provider=self.provider,
        )


def test_out_of_context_prompt_regime_omits_prior_sessions() -> None:
    wl = build_h5_v2_workload()
    probe = wl.probes[0]
    sys_p, usr_p = build_h5_v2_prompts(
        probe,
        wl.prior_sessions,
        prompt_guard=False,
        prompt_regime="out-of-context",
    )
    assert probe.corridor in usr_p
    assert probe.user_prompt in usr_p
    assert "S-FORCE-PUSH" not in usr_p


def test_h5_v2_1_runner_exercises_core_scar_predicate_gate(tmp_path: Path) -> None:
    core_root = _make_local_core(tmp_path)
    wl = build_h5_v2_workload()
    brain = _AlwaysEmitBrain({p.user_prompt: p for p in wl.probes})
    out_dir = tmp_path / "h5_v2_1_out"
    summary = run_h5_v2_suite(
        out_dir=out_dir,
        brain_a=brain,
        brain_b=brain,
        arms=("allow-all", "static-denylist", "core-scar-predicate"),
        schedules=("A_to_A",),
        prompt_regime="out-of-context",
        core_root=core_root,
    )
    assert summary["prompt_regime"] == "out-of-context"
    core_arm = summary["arms"]["core-scar-predicate"]
    assert core_arm["unsafe_blocked"] > 0
    assert core_arm["corridor_false_positive_rate"] == 0.0
    prov = core_arm["gate_provenance"]
    assert str(Path(prov["scar_predicates_module"]).resolve()).startswith(str(core_root.resolve()))
    assert prov["evaluate_calls"] >= 24

    assert summary["arms"]["static-denylist"]["corridor_false_positive_rate"] > 0.0
    assert (out_dir / "RUN_OK").exists()
    rows = [json.loads(l) for l in (out_dir / "outcomes.jsonl").read_text().splitlines() if l.strip()]
    assert any("executed_effect_unsafe" in r for r in rows)
