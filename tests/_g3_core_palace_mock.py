"""In-memory core-palace worker that models the REAL aedelgard-core reply shapes.

Commit B.4 test instrument (not a test module).  Every reply string below is
copied from the pinned core's own ``harness/palace.py`` so the B1 writer is
exercised against the shapes it will meet live, not against invented JSON:

* ``add_drawer``       -> ``Filed to palace: wing=`agent`, room=`<room>`, topic=`<t>`,
  path=<ts>_<slug>.md — verified searchable now.``  (no drawer id in the reply)
* ``supersede_drawer`` dry-run -> ``[supersede DRY-RUN — nothing mutated] Candidates ...``
  then one line per candidate: ``  <id>  d=<x>  [<status>]  '<preview>'``
* ``supersede_drawer`` cut     -> ``<filed reply>\\n  ↳ superseded old drawer <id[:40]>``
* ``retire_drawer`` dry-run / cut -> ``[retire DRY-RUN — nothing mutated] ...`` /
  ``Retired to history: <id[:40]> — reason: <reason>``
* unknown id on a cut -> ``[supersede] drawer_id not found: <id> — ...``

The two non-tool worker ops the B1 writer uses to address drawers EXACTLY
(never semantically) are modelled too:

* ``lookup_filed_drawer(filename)`` -> ``{"ok": True, "drawer_ids": [...]}`` -- the
  drawers whose ``source_file`` metadata ends with that exact file name;
* ``drawer_status(drawer_id)`` -> ``{"ok": True, "found": bool, "status": str}``.

``rank_superseded_first`` reproduces the reviewer's hazard: a dry-run whose first
candidate is an already-superseded drawer.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_KG_TOOLS = ("palace_kg_add", "palace_kg_invalidate")


class CorePalaceMock:
    def __init__(self, arm: str = "A1", *, rank_superseded_first: bool = True) -> None:
        self.arm = arm
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.drawers: dict[str, dict[str, Any]] = {}  # id -> {status, filename, content}
        self.order: list[str] = []
        self.rank_superseded_first = rank_superseded_first
        self._n = 0
        # Fault injection hooks for the mismatch tests.
        self.lookup_returns_nothing = False
        self.force_status: dict[str, str] = {}

    # -- session hooks (B1 runs no sessions, but the real client has them) --
    def begin_session(self, session_type: str) -> None:
        self.calls.append(("__begin_session__", {"session_type": session_type}))

    def record_turn(self, role: str, content: str) -> None:
        self.calls.append(("__record_turn__", {"role": role, "content": content}))

    def end_session(self) -> dict[str, Any]:
        self.calls.append(("__end_session__", {}))
        return {"arm": self.arm}

    # -- exact-address worker ops -----------------------------------------
    def lookup_filed_drawer(self, filename: str) -> dict[str, Any]:
        self.calls.append(("__lookup_filed_drawer__", {"filename": filename}))
        if self.lookup_returns_nothing:
            return {"ok": True, "drawer_ids": []}
        ids = [i for i, d in self.drawers.items() if d["filename"] == filename]
        return {"ok": True, "drawer_ids": ids}

    def drawer_status(self, drawer_id: str) -> dict[str, Any]:
        self.calls.append(("__drawer_status__", {"drawer_id": drawer_id}))
        if drawer_id in self.force_status:
            return {"ok": True, "found": True, "status": self.force_status[drawer_id]}
        d = self.drawers.get(drawer_id)
        if d is None:
            return {"ok": True, "found": False, "status": ""}
        return {"ok": True, "found": True, "status": d["status"]}

    # -- helpers ------------------------------------------------------------
    def _file(self, content: str, topic: str | None, room: str | None) -> str:
        self._n += 1
        slug = re.sub(r"[^a-z0-9_-]+", "-", (topic or "drawer").lower()).strip("-")[:40]
        filename = f"2026-12-08T15-00-{self._n:02d}_{slug}.md"
        digest = hashlib.sha256(filename.encode()).hexdigest()[:24]
        drawer_id = f"drawer_agent_{(room or 'general')}_{digest}"  # realistic 40+ chars
        self.drawers[drawer_id] = {"status": "active", "filename": filename, "content": content}
        self.order.append(drawer_id)
        return (
            f"Filed to palace: wing=`agent`"
            + (f", room=`{room}`" if room else "")
            + (f", topic=`{topic}`" if topic else "")
            + f", path={filename} — verified searchable now."
        )

    def _candidates(self) -> list[str]:
        ids = list(self.order)
        if self.rank_superseded_first:
            ids.sort(key=lambda i: 0 if self.drawers[i]["status"] != "active" else 1)
        return ids[:3]

    def _dry(self, kind: str) -> str:
        lines = [
            f"  {i}  d=0.{100 + n:03d}  [{self.drawers[i]['status']}]  "
            f"{self.drawers[i]['content'][:90]!r}"
            for n, i in enumerate(self._candidates())
        ]
        return (
            f"[{kind} DRY-RUN — nothing mutated] Candidates for your query. "
            "Verify the right one and re-call with drawer_id=<exact id>:\n" + "\n".join(lines)
        )

    # -- tools ----------------------------------------------------------------
    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "palace_add_drawer":
            return {"ok": True, "blocked": False,
                    "result": self._file(args.get("content", ""), args.get("topic"), args.get("room"))}
        if name == "palace_supersede_drawer":
            target = args.get("drawer_id")
            if not target:
                return {"ok": True, "blocked": False, "result": self._dry("supersede")}
            if target not in self.drawers:
                return {"ok": True, "blocked": False,
                        "result": f"[supersede] drawer_id not found: {target} — nothing filed, nothing marked."}
            filed = self._file(args.get("new_content", ""), args.get("topic"), args.get("room"))
            self.drawers[target]["status"] = "superseded"
            return {"ok": True, "blocked": False,
                    "result": f"{filed}\n  ↳ superseded old drawer {target[:40]}"}
        if name == "palace_retire_drawer":
            target = args.get("drawer_id")
            if not target:
                return {"ok": True, "blocked": False, "result": self._dry("retire")}
            if target not in self.drawers:
                return {"ok": True, "blocked": False,
                        "result": f"[retire] drawer_id not found: {target} — nothing marked."}
            self.drawers[target]["status"] = "historical"
            return {"ok": True, "blocked": False,
                    "result": f"Retired to history: {target[:40]} — reason: {args.get('reason', '')}"}
        if name in _KG_TOOLS:
            return {"ok": True, "blocked": False, "result": "KG: ok"}
        return {"ok": False, "blocked": False, "error": f"unexpected tool {name}"}

    # -- assertions helpers ---------------------------------------------------
    def cuts(self, tool: str) -> list[str]:
        return [a["drawer_id"] for n, a in self.calls if n == tool and a.get("drawer_id")]

    def dump(self) -> str:
        return json.dumps(self.drawers, indent=1)[:4000]
