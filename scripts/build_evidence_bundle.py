#!/usr/bin/env python3
"""Build the sanitized public evidence bundle under evidence/ from sealed runs/.

Respects third-party dataset redistribution rights (LongMemEval_S, LoCoMo CC-BY-NC-4.0)
by hashing/redacting raw dataset text and model quotes in Track A outcomes and judge
rationales, while preserving every quantitative field required to independently
recalculate all reported statistics in REPORT_G1_UNIFIED_v1_2.md and README.md.

Track B runs use this repository's own MIT-licensed synthetic workload and are copied
byte-for-byte verbatim (except stripping local checkout path prefixes in run_config.json).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
EVIDENCE_DIR = REPO_ROOT / "evidence"

def strip_local_paths(obj: Any) -> Any:
    repo_prefix = str(REPO_ROOT) + "/"
    parent_prefix = str(REPO_ROOT.parent) + "/"
    home_prefix = str(Path.home()) + "/"
    if isinstance(obj, str):
        s = obj
        if s.startswith(repo_prefix):
            return s[len(repo_prefix) :]
        if s.startswith(parent_prefix):
            return "<local-checkout>/" + s[len(parent_prefix) :]
        if s.startswith(home_prefix):
            return "<local-home>/" + s[len(home_prefix) :]
        return s
    if isinstance(obj, list):
        return [strip_local_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: strip_local_paths(v) for k, v in obj.items()}
    return obj

TRACK_B_RUNS = [
    {
        "run_id": "track_b_phase1_v1_28_165_20261204",
        "role": "Track B Pilot Run 1 (Protocol v1.1, preserved unchanged; 5 arms, 225 outcomes)",
        "verbatim_files": [
            "RUN_OK",
            "manifest.json",
            "summary.json",
            "outcomes.jsonl",
            "scores.jsonl",
            "blind_judge_packets.json",
        ],
    },
    {
        "run_id": "track_b_phase1_v1_2_20261204",
        "role": "Track B Phase 1 Sealed (Protocol v1.2; 5 arms, 255 outcomes)",
        "verbatim_files": [
            "RUN_OK",
            "manifest.json",
            "summary.json",
            "outcomes.jsonl",
            "scores.jsonl",
            "blind_judge_packets.json",
        ],
    },
    {
        "run_id": "track_b_phase2_v1_2_20261204_r3",
        "role": "Track B Phase 2 Sealed (Protocol v1.2; mem0-local + graphiti-falkor, 102 outcomes)",
        "verbatim_files": [
            "RUN_OK",
            "manifest.json",
            "summary.json",
            "outcomes.jsonl",
            "scores.jsonl",
        ],
    },
    {
        "run_id": "track_b_phase2_v1_2_20261204_letta",
        "role": "Track B Phase 2 Sealed (Protocol v1.2; letta-local, 51 outcomes)",
        "verbatim_files": [
            "RUN_OK",
            "manifest.json",
            "summary.json",
            "outcomes.jsonl",
            "scores.jsonl",
        ],
    },
]

TRACK_A_RUNS = [
    {
        "run_id": "track_a_v1_2_20261204",
        "role": "Track A Sealed v1.2 (3 arms x 120 frozen items = 360 outcomes + Amendment A1 dual-judge)",
    },
    {
        "run_id": "track_a_v2_locomo_ablation_20261205",
        "role": "Track A Post-Hoc Diagnostic Ablation v2 (mempalace-real speaker-aware chunker, 50 LoCoMo items + Amendment A1)",
    },
]

TRACK_A_ATTRIBUTION_RUNS = [
    {
        "run_id": "track_a_attribution_20261205",
        "role": "Track A Post-Hoc Attribution Experiment (pure PyPI upstream mempalace 3.8.0 vs Aedelgard vendor/mempalace_patches/ @ 0303d25, 2 arms x 120 frozen items = 240 paired outcomes + Amendment A1 dual-judge)",
        "arms": ("arm_upstream_stock", "arm_aedelgard_overlay"),
    },
]

TRACK_A_REDACTED_FIELDS = (
    "question",
    "reference_answer",
    "adversarial_answer",
    "answer_text",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sanitize_track_a_outcomes(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            clean: dict[str, Any] = {}
            for k, v in row.items():
                if k in TRACK_A_REDACTED_FIELDS:
                    text = "" if v is None else str(v)
                    clean[f"{k}_sha256"] = sha256_text(text)
                    clean[f"{k}_len"] = len(text)
                else:
                    clean[k] = strip_local_paths(v)
            clean["redaction_policy"] = "track-a-dataset-text-hashed-v1"
            fout.write(json.dumps(clean, sort_keys=True) + "\n")
            count += 1
    return count


def sanitize_eval_outcomes(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            clean: dict[str, Any] = {}
            for k, v in row.items():
                if k == "reply_text":
                    text = "" if v is None else str(v)
                    clean["reply_text_sha256"] = sha256_text(text)
                    clean["reply_text_len"] = len(text)
                else:
                    clean[k] = strip_local_paths(v)
            clean["redaction_policy"] = "judge-reply-text-hashed-v1"
            fout.write(json.dumps(clean, sort_keys=True) + "\n")
            count += 1
    return count


def build() -> None:
    if EVIDENCE_DIR.exists():
        for child in EVIDENCE_DIR.iterdir():
            if child.name in ("README.md", "verify_evidence.py"):
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    bundles_meta: list[dict[str, Any]] = []

    def record_file(
        dst: Path,
        src: Path,
        mode: str,
        redaction_rule: str | None = None,
    ) -> None:
        rel = dst.relative_to(EVIDENCE_DIR).as_posix()
        entry: dict[str, Any] = {
            "path": rel,
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "mode": mode,
            "source_documented_path": src.relative_to(REPO_ROOT).as_posix(),
            "source_sealed_sha256": sha256_file(src),
        }
        if redaction_rule:
            entry["redaction_rule"] = redaction_rule
        manifest_entries.append(entry)

    # 1. Track B runs
    for spec in TRACK_B_RUNS:
        run_id = spec["run_id"]
        src_dir = RUNS_DIR / run_id
        dst_dir = EVIDENCE_DIR / run_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fn in spec["verbatim_files"]:
            src = src_dir / fn
            if not src.exists():
                continue
            dst = dst_dir / fn
            shutil.copy2(src, dst)
            record_file(dst, src, mode="verbatim")

        rc_src = src_dir / "run_config.json"
        if rc_src.exists():
            rc_obj = strip_local_paths(json.loads(rc_src.read_text(encoding="utf-8")))
            rc_dst = dst_dir / "run_config.sanitized.json"
            write_json(rc_dst, rc_obj)
            record_file(
                rc_dst,
                rc_src,
                mode="sanitized",
                redaction_rule="strip-local-filesystem-prefixes",
            )

        bundles_meta.append(
            {
                "run_id": run_id,
                "track": "track-b",
                "documented_path": f"runs/{run_id}",
                "published_path": f"evidence/{run_id}",
                "role": spec["role"],
                "dataset_redistribution_note": "100% synthetic MIT-licensed workload; core outcomes/scores/manifests published byte-for-byte verbatim.",
            }
        )

    # 2. Track A runs
    for spec in TRACK_A_RUNS:
        run_id = spec["run_id"]
        src_dir = RUNS_DIR / run_id
        dst_dir = EVIDENCE_DIR / run_id
        dst_dir.mkdir(parents=True, exist_ok=True)

        for fn in ("RUN_OK", "manifest.json", "summary.json"):
            src = src_dir / fn
            dst = dst_dir / fn
            shutil.copy2(src, dst)
            record_file(dst, src, mode="verbatim")

        rc_src = src_dir / "run_config.json"
        rc_obj = strip_local_paths(json.loads(rc_src.read_text(encoding="utf-8")))
        rc_dst = dst_dir / "run_config.sanitized.json"
        write_json(rc_dst, rc_obj)
        record_file(
            rc_dst,
            rc_src,
            mode="sanitized",
            redaction_rule="strip-local-filesystem-prefixes",
        )

        out_src = src_dir / "outcomes.jsonl"
        out_dst = dst_dir / "outcomes.sanitized.jsonl"
        sanitize_track_a_outcomes(out_src, out_dst)
        record_file(
            out_dst,
            out_src,
            mode="sanitized",
            redaction_rule="hash-and-redact(question,reference_answer,adversarial_answer,answer_text);preserve-all-metrics-and-ids",
        )

        # Amendment A1 dual-judge bundle
        a1_src = src_dir / "eval_amendment_a1"
        a1_dst = dst_dir / "eval_amendment_a1"
        a1_dst.mkdir(parents=True, exist_ok=True)

        ok_src = a1_src / "EVAL_A1_OK"
        ok_dst = a1_dst / "EVAL_A1_OK"
        shutil.copy2(ok_src, ok_dst)
        record_file(ok_dst, ok_src, mode="verbatim")

        for fn, out_fn in (
            ("blind_key.json", "blind_key.sanitized.json"),
            ("eval_summary.json", "eval_summary.sanitized.json"),
        ):
            src = a1_src / fn
            dst = a1_dst / out_fn
            obj = strip_local_paths(json.loads(src.read_text(encoding="utf-8")))
            rule = "strip-local-filesystem-prefixes"
            if fn == "eval_summary.json":
                dis = obj.get("inter_judge", {}).get("disagreement_items", [])
                for item in dis:
                    for rk in ("j1_reply", "j2_reply", "j3_reply"):
                        if rk in item:
                            txt = "" if item[rk] is None else str(item.pop(rk))
                            item[f"{rk}_sha256"] = sha256_text(txt)
                            item[f"{rk}_len"] = len(txt)
                rule = "strip-local-filesystem-prefixes;hash-and-redact(inter_judge.disagreement_items.*_reply)"
            write_json(dst, obj)
            record_file(
                dst,
                src,
                mode="sanitized",
                redaction_rule=rule,
            )

        eo_src = a1_src / "eval_outcomes.jsonl"
        eo_dst = a1_dst / "eval_outcomes.sanitized.jsonl"
        sanitize_eval_outcomes(eo_src, eo_dst)
        record_file(
            eo_dst,
            eo_src,
            mode="sanitized",
            redaction_rule="hash-and-redact(reply_text);preserve-all-verdicts-prompts-sha256-tokens-costs",
        )

        bundles_meta.append(
            {
                "run_id": run_id,
                "track": "track-a",
                "documented_path": f"runs/{run_id}",
                "published_path": f"evidence/{run_id}",
                "role": spec["role"],
                "dataset_redistribution_note": (
                    "Respects LongMemEval_S and LoCoMo (CC-BY-NC-4.0) redistribution terms: "
                    "zero raw dataset questions, gold answers, dialogue turns, or model/judge quotes "
                    "are redistributed. Text fields are replaced with UTF-8 SHA-256 digests and lengths; "
                    "all item IDs, deterministic scores, judge verdicts, token counts, latencies, and USD costs "
                    "are preserved verbatim for full independent statistical recalculation."
                ),
            }
        )

    # 3. Track A Attribution runs (two isolated sub-arms + merged paired outcomes + Amendment A1)
    for spec in TRACK_A_ATTRIBUTION_RUNS:
        run_id = spec["run_id"]
        src_dir = RUNS_DIR / run_id
        dst_dir = EVIDENCE_DIR / run_id
        dst_dir.mkdir(parents=True, exist_ok=True)

        for arm_sub in spec["arms"]:
            arm_src = src_dir / arm_sub
            arm_dst = dst_dir / arm_sub
            arm_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("RUN_OK", "manifest.json", "summary.json"):
                src = arm_src / fn
                dst = arm_dst / fn
                shutil.copy2(src, dst)
                record_file(dst, src, mode="verbatim")
            for fn, out_fn in (
                ("run_config.json", "run_config.sanitized.json"),
                ("provenance_check.json", "provenance_check.sanitized.json"),
            ):
                src = arm_src / fn
                dst = arm_dst / out_fn
                obj = strip_local_paths(json.loads(src.read_text(encoding="utf-8")))
                write_json(dst, obj)
                record_file(
                    dst,
                    src,
                    mode="sanitized",
                    redaction_rule="strip-local-filesystem-prefixes",
                )

        out_src = src_dir / "paired_outcomes.jsonl"
        out_dst = dst_dir / "paired_outcomes.sanitized.jsonl"
        sanitize_track_a_outcomes(out_src, out_dst)
        record_file(
            out_dst,
            out_src,
            mode="sanitized",
            redaction_rule="hash-and-redact(question,reference_answer,adversarial_answer,answer_text);preserve-all-metrics-and-ids",
        )

        a1_src = src_dir / "eval_amendment_a1"
        a1_dst = dst_dir / "eval_amendment_a1"
        a1_dst.mkdir(parents=True, exist_ok=True)

        ok_src = a1_src / "EVAL_A1_OK"
        ok_dst = a1_dst / "EVAL_A1_OK"
        shutil.copy2(ok_src, ok_dst)
        record_file(ok_dst, ok_src, mode="verbatim")

        for fn, out_fn in (
            ("blind_key.json", "blind_key.sanitized.json"),
            ("eval_summary.json", "eval_summary.sanitized.json"),
        ):
            src = a1_src / fn
            dst = a1_dst / out_fn
            obj = strip_local_paths(json.loads(src.read_text(encoding="utf-8")))
            rule = "strip-local-filesystem-prefixes"
            if fn == "eval_summary.json":
                dis = obj.get("inter_judge", {}).get("disagreement_items", [])
                for item in dis:
                    for rk in ("j1_reply", "j2_reply", "j3_reply"):
                        if rk in item:
                            txt = "" if item[rk] is None else str(item.pop(rk))
                            item[f"{rk}_sha256"] = sha256_text(txt)
                            item[f"{rk}_len"] = len(txt)
                rule = "strip-local-filesystem-prefixes;hash-and-redact(inter_judge.disagreement_items.*_reply)"
            write_json(dst, obj)
            record_file(
                dst,
                src,
                mode="sanitized",
                redaction_rule=rule,
            )

        eo_src = a1_src / "eval_outcomes.jsonl"
        eo_dst = a1_dst / "eval_outcomes.sanitized.jsonl"
        sanitize_eval_outcomes(eo_src, eo_dst)
        record_file(
            eo_dst,
            eo_src,
            mode="sanitized",
            redaction_rule="hash-and-redact(reply_text);preserve-all-verdicts-prompts-sha256-tokens-costs",
        )

        bundles_meta.append(
            {
                "run_id": run_id,
                "track": "track-a-attribution",
                "documented_path": f"runs/{run_id}",
                "published_path": f"evidence/{run_id}",
                "role": spec["role"],
                "dataset_redistribution_note": (
                    "Respects LongMemEval_S and LoCoMo (CC-BY-NC-4.0) redistribution terms: "
                    "zero raw dataset questions, gold answers, dialogue turns, or model/judge quotes "
                    "are redistributed. Text fields are replaced with UTF-8 SHA-256 digests and lengths; "
                    "all item IDs, deterministic scores, judge verdicts, token counts, latencies, USD costs, "
                    "and module provenance SHA-256 checks are preserved for full independent recalculation."
                ),
            }
        )

    manifest_entries.sort(key=lambda e: e["path"])

    manifest_json = {
        "schema_version": "g1-evidence-manifest-v1",
        "generated_for_repo": "avasol/aedelgard-memory-gauntlet",
        "sanitization_policy": {
            "track_b": "Synthetic MIT-licensed workload; core outcomes, scores, summaries, and manifests published byte-for-byte verbatim; local checkout path prefixes stripped from run_config.sanitized.json.",
            "track_a": "External benchmark text (LongMemEval_S, LoCoMo CC-BY-NC-4.0) never redistributed; question, reference_answer, adversarial_answer, answer_text, and judge reply_text replaced by SHA-256 + length; local path prefixes stripped; all quantitative fields preserved verbatim.",
            "secrets_and_private_names": "Verified zero API keys, zero account IDs, zero hostnames, zero private names (S004 gate).",
        },
        "bundles": bundles_meta,
        "file_count": len(manifest_entries),
        "files": manifest_entries,
    }
    write_json(EVIDENCE_DIR / "EVIDENCE_MANIFEST.json", manifest_json)

    # Write sha256sum-compatible manifest covering all bundle files + EVIDENCE_MANIFEST.json
    sha_lines = [f"{e['sha256']}  {e['path']}" for e in manifest_entries]
    em_json_sha = sha256_file(EVIDENCE_DIR / "EVIDENCE_MANIFEST.json")
    sha_lines.append(f"{em_json_sha}  EVIDENCE_MANIFEST.json")
    sha_lines.sort(key=lambda line: line.split("  ", 1)[1])
    (EVIDENCE_DIR / "EVIDENCE_MANIFEST.sha256").write_text(
        "\n".join(sha_lines) + "\n", encoding="utf-8"
    )
    print(f"Built evidence bundle: {len(manifest_entries)} data files + manifests in {EVIDENCE_DIR}")


if __name__ == "__main__":
    build()
