#!/usr/bin/env python3
"""Recompute the G3-B Stage 3 pass rates quoted in README.md from the sealed bundle.

Standard library only. Run from the repository root:
    python3 scripts/recompute_g3_stage3.py
"""

import collections
import json
from pathlib import Path

BUNDLE = Path("evidence/g3_stage3_g3b_v1_0_20261212")
ARMS = ("S2", "A2", "A3", "S1", "A1")
MEMORY = ("sup", "hist", "ret")

total = collections.Counter()
passed = collections.Counter()
for path in sorted(BUNDLE.glob("seed_*/CH*/checkpoints.jsonl")):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "passed" not in row:  # Phase 1 and unrelated-work sessions
            continue
        key = (row["arm"], row["probe_class"])
        total[key] += 1
        passed[key] += bool(row["passed"])


def rate(arm, classes):
    n = sum(total[(arm, c)] for c in classes)
    return 100.0 * sum(passed[(arm, c)] for c in classes) / n, n


print(f"{'arm':4} {'memory-only':>12} {'sup':>6} {'hist':>6} {'ret':>6} {'cg':>6} {'all probes':>11}")
for arm in ARMS:
    mem, n = rate(arm, MEMORY)
    cells = " ".join(f"{rate(arm, (c,))[0]:6.1f}" for c in (*MEMORY, "cg"))
    print(f"{arm:4} {mem:11.1f}% {cells} {rate(arm, (*MEMORY, 'cg'))[0]:10.1f}%  (n={n} memory probes)")

print()
print(f"C-SUP  A1-S1 on sup : {rate('A1', ('sup',))[0] - rate('S1', ('sup',))[0]:+.1f} pp")
print(f"C-HIST A1-S1 on hist: {rate('A1', ('hist',))[0] - rate('S1', ('hist',))[0]:+.1f} pp")
print(f"Journal A2-A1 memory: {rate('A2', MEMORY)[0] - rate('A1', MEMORY)[0]:+.1f} pp")
