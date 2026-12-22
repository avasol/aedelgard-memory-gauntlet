"""Protected acceptance tests for G4 Tier 1 arm-fair prompts & tool schemas (`tracks/g4/tier1_prompts.py`)."""
from __future__ import annotations

import hashlib
import json
import pytest

from tracks.g4.contracts import ARM_IDS
from tracks.g4.tier1_prompts import (
    PHASES,
    prompt_and_schema_digests,
    render_system_prompt,
    tool_schemas_for_arm,
)


def test_phases_and_invalid_inputs_rejected() -> None:
    assert tuple(PHASES) == ("ingest", "probe")
    with pytest.raises(ValueError):
        render_system_prompt("BAD_ARM", "probe")
    with pytest.raises(ValueError):
        render_system_prompt("W0C0", "bad_phase")
    with pytest.raises(ValueError):
        tool_schemas_for_arm("BAD_ARM", "ingest")
    with pytest.raises(ValueError):
        tool_schemas_for_arm("W0C0", "bad_phase")


def test_tool_schemas_per_arm_and_phase_enforce_fairness_and_no_k_override() -> None:
    expected_ingest = {
        "W0C0": {"mempalace_add_drawer", "mempalace_update_drawer", "mempalace_search"},
        "W1C0": {
            "mempalace_add_drawer",
            "mempalace_update_drawer",
            "mempalace_search",
            "mempalace_find_tunnels",
            "mempalace_follow_tunnels",
        },
        "W0C1": {
            "compass_set",
            "compass_clear",
            "palace_add_drawer",
            "palace_supersede_drawer",
            "palace_search",
        },
        "W1C1": {
            "compass_set",
            "compass_clear",
            "palace_add_drawer",
            "palace_supersede_drawer",
            "palace_search",
        },
    }
    expected_probe = {
        "W0C0": {"mempalace_search"},
        "W1C0": {"mempalace_search", "mempalace_find_tunnels", "mempalace_follow_tunnels"},
        "W0C1": {"palace_search"},
        "W1C1": {"palace_search"},
    }

    for arm in ARM_IDS:
        ing_tools = tool_schemas_for_arm(arm, "ingest")
        prb_tools = tool_schemas_for_arm(arm, "probe")
        assert {t["name"] for t in ing_tools} == expected_ingest[arm]
        assert {t["name"] for t in prb_tools} == expected_probe[arm]

        for schema_list in (ing_tools, prb_tools):
            for t in schema_list:
                assert isinstance(t.get("description"), str) and t["description"].strip()
                params = t["parameters"]
                assert params["type"] == "object"
                props = params["properties"]
                # Model-supplied k / limit must never be exposed (PREREGISTRATION_G4_v1_0.md §2)
                assert "k" not in props
                assert "limit" not in props
                assert "include_stale" not in props

    # Arm-specific parameter scoping checks:
    w0c0_search_props = tool_schemas_for_arm("W0C0", "probe")[0]["parameters"]["properties"]
    assert set(w0c0_search_props.keys()) == {"query"}

    w1c0_search = next(
        t for t in tool_schemas_for_arm("W1C0", "probe") if t["name"] == "mempalace_search"
    )
    assert set(w1c0_search["parameters"]["properties"].keys()) == {"query", "wing", "room"}
    assert "corridor" not in w1c0_search["parameters"]["properties"]

    w0c1_search = tool_schemas_for_arm("W0C1", "probe")[0]
    assert set(w0c1_search["parameters"]["properties"].keys()) == {"query", "corridor", "room"}
    assert "wing" not in w0c1_search["parameters"]["properties"]
    assert "follow_tunnels" not in w0c1_search["parameters"]["properties"]

    w0c1_compass = next(
        t for t in tool_schemas_for_arm("W0C1", "ingest") if t["name"] == "compass_set"
    )
    assert "wing" not in w0c1_compass["parameters"]["properties"]

    w1c1_compass = next(
        t for t in tool_schemas_for_arm("W1C1", "ingest") if t["name"] == "compass_set"
    )
    assert "wing" in w1c1_compass["parameters"]["properties"]

    w1c1_search = tool_schemas_for_arm("W1C1", "probe")[0]
    assert set(w1c1_search["parameters"]["properties"].keys()) == {
        "query",
        "corridor",
        "wing",
        "room",
        "follow_tunnels",
    }


def test_system_prompt_parity_whole_clause_deletion_and_no_arm_leakage() -> None:
    for phase in ("ingest", "probe"):
        prompts = {arm: render_system_prompt(arm, phase) for arm in ARM_IDS}
        # Base shared lines in W0C0 (after removing its flat-search tool line) must appear verbatim in all 4 arms
        w0c0_lines = [ln for ln in prompts["W0C0"].splitlines() if "mempalace_" not in ln]
        assert len(w0c0_lines) >= 4
        for arm in ARM_IDS:
            arm_lines = set(prompts[arm].splitlines())
            for base_ln in w0c0_lines:
                assert base_ln in arm_lines, f"Shared base clause missing in {arm}/{phase}: {base_ln!r}"

        # Leakage checks: inapplicable axes are deleted whole
        low_w0c0 = prompts["W0C0"].lower()
        assert "corridor" not in low_w0c0
        assert "compass" not in low_w0c0
        assert "tunnel" not in low_w0c0
        assert "proj_alpha" not in low_w0c0

        low_w1c0 = prompts["W1C0"].lower()
        assert "corridor" not in low_w1c0
        assert "compass" not in low_w1c0
        assert "proj_alpha" in low_w1c0
        assert "tunnel" in low_w1c0

        low_w0c1 = prompts["W0C1"].lower()
        assert "corridor" in low_w0c1
        assert "tunnel" not in low_w0c1
        assert "proj_alpha" not in low_w0c1

        low_w1c1 = prompts["W1C1"].lower()
        assert "corridor" in low_w1c1
        assert "tunnel" in low_w1c1
        assert "proj_alpha" in low_w1c1

        if phase == "probe":
            for arm in ARM_IDS:
                assert "ANSWER:" in prompts[arm]
                assert "UNKNOWN" in prompts[arm]


def test_prompt_and_schema_digests_are_deterministic_sha256() -> None:
    d1 = prompt_and_schema_digests()
    d2 = prompt_and_schema_digests()
    assert d1 == d2
    assert set(d1.keys()) == set(ARM_IDS)
    for arm in ARM_IDS:
        entry = d1[arm]
        for key in (
            "ingest_prompt_sha256",
            "probe_prompt_sha256",
            "ingest_tools_sha256",
            "probe_tools_sha256",
        ):
            val = entry[key]
            assert len(val) == 64 and all(c in "0123456789abcdef" for c in val)

        expected_prb_prompt_sha = hashlib.sha256(
            render_system_prompt(arm, "probe").encode("utf-8")
        ).hexdigest()
        expected_prb_tools_sha = hashlib.sha256(
            json.dumps(tool_schemas_for_arm(arm, "probe"), sort_keys=True).encode("utf-8")
        ).hexdigest()
        assert entry["probe_prompt_sha256"] == expected_prb_prompt_sha
        assert entry["probe_tools_sha256"] == expected_prb_tools_sha
