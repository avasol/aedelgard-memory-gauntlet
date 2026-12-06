"""Red-first S006 / G2 v1.1 Rule 4 tests: zero fallback_replica mirror in adapters/aedelgard_live.py."""
from __future__ import annotations

import ast
from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
ADAPTER_PATH = REPO_ROOT / "adapters" / "aedelgard_live.py"


def test_no_fallback_replica_or_journal_mirror_in_adapter_source() -> None:
    """Rule 4: fallback_replica mirror code and _journal_recall must be completely deleted."""
    src = ADAPTER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ADAPTER_PATH))

    func_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_journal_recall" not in func_names, (
        "Internal mirror method _journal_recall must be completely removed from adapters/aedelgard_live.py"
    )

    # Check string literals: 'fallback_replica' must not appear as a retrieval path literal.
    # (The metadata key 'used_fallback_replica' is allowed for backward-compatible telemetry = False.)
    bad_literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "fallback_replica":
                bad_literals.append(node.lineno)
    assert not bad_literals, (
        f"Literal 'fallback_replica' retrieval path still exists in adapters/aedelgard_live.py at lines {bad_literals}"
    )


def test_recall_raises_when_palace_not_active(tmp_path: Path) -> None:
    """When palace_active is False, recall must fail loudly instead of falling back to a mirror."""
    from adapters.aedelgard_live import LiveAedelgardAdapter

    adapter = LiveAedelgardAdapter(data_root=tmp_path, overlaid=False)
    adapter._palace_runtime = None  # simulate missing palace runtime
    with pytest.raises(RuntimeError, match="palace"):
        adapter.recall("What is the deployment branch?", corridor="alpha")
