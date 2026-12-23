"""Automatic gate checks per phase -> reports/<phase>.md. Each check is (name, pass, detail)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.training.common import GPU_BUDGET_HOURS, LEDGER, ROOT, ledger_total

NONINFERIORITY_PTS = 1.5


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _phase_hours(phase: str) -> float:
    if not LEDGER.exists():
        return 0.0
    df = pd.read_csv(LEDGER)
    return float(df.loc[df.phase == phase, "gpu_hours"].sum())


def _train_rows(phase: str, spec: dict) -> list[dict]:
    rows = []
    for job in spec["jobs"]:
        if job.get("kind") != "train":
            continue
        d = ROOT / "runs" / phase / job["name"]
        done, metrics, hist = _json(d / "done.json"), _json(d / "metrics.json"), _json(d / "history.json")
        val = done.get("val_best", float("nan"))
        test = metrics.get("test", {})
        last = hist[-1] if isinstance(hist, list) and hist else {}
        cal = _json(d / "calibration.json").get("metrics", {})  # scripts.calibrate_runs (balanced BCTS on cal)
        bcts = {part: (cal.get(part) or {}).get("bcts_bal", {}).get("balanced_accuracy") for part in ("val", "test")}
        rows.append({"job": job["name"], "done": bool(done), "epochs_run": len(hist) if isinstance(hist, list) else 0,
                     "val_bal_acc": val, "test_bal_acc": test.get("balanced_accuracy"),
                     "val_bal_acc_bcts": bcts["val"], "test_bal_acc_bcts": bcts["test"],
                     "test_macro_auroc": test.get("macro_auroc_ovr"), "test_mel_sens": test.get("mel_sensitivity"),
                     "concept_auroc": (test.get("concept_auroc_human") or {}).get("mean"),
                     "residual_share": test.get("residual_share_mean"),
                     "decision_res_share": test.get("decision_residual_share_mean"),
                     "img_per_s": last.get("img_per_s"), "util_mean": (done.get("telemetry") or {}).get("util_mean"),
                     "gpu_h": done.get("gpu_hours_this_attempt")})
    return rows


def _noninferiority(rows: list[dict]) -> list[tuple[str, bool, str]]:
    checks = []
    by = {r["job"]: r for r in rows}
    for name, r in by.items():
        if not name.startswith("scope-"):
            continue
        twin = "bb-" + name[len("scope-"):]
        if twin not in by:
            continue
        # balanced-BCTS accuracy (the primary decision rule) when both runs are calibrated, raw otherwise
        key = "val_bal_acc_bcts" if r.get("val_bal_acc_bcts") is not None and by[twin].get("val_bal_acc_bcts") is not None \
            else "val_bal_acc"
        if r[key] is not None and by[twin][key] is not None:
            gap = 100 * (by[twin][key] - r[key])
            checks.append((f"SCOPE non-inferior on validation: {name} vs {twin}", gap <= NONINFERIORITY_PTS,
                           f"black-box minus SCOPE = {gap:+.2f} pts on {key} (margin {NONINFERIORITY_PTS})"))
    return checks


def gate_checks(phase: str, spec: dict, states: dict[str, str]) -> tuple[list, list]:
    checks: list[tuple[str, bool, str]] = []
    implemented = {k: v for k, v in states.items() if v != "not-implemented"}
    checks.append(("All implemented jobs finished", all(v == "done" for v in implemented.values()),
                   f"{sum(v == 'done' for v in implemented.values())}/{len(implemented)} done"))
    rows = _train_rows(phase, spec)
    if phase == "phase0":
        audit = _json(ROOT / "data" / "registry" / "audit.json")
        checks.append(("Registry audit passes (counts, decode, one split per group, no cross-split ids)",
                       bool(audit.get("all_pass")), "see data/registry/audit.md"))
        gs = audit.get("group_stats", {})
        checks.append(("No oversized groups from near-duplicate merging", gs.get("max_group_size", 0) <= 50,
                       f"max group size {gs.get('max_group_size')}"))
    if phase == "phase1":
        tests = ROOT / "runs" / "phase1" / "_done" / "unit-tests"
        checks.append(("Unit tests pass", tests.exists(), "pytest -q tests"))
        smoke = [r for r in rows if r["job"].startswith("smoke-")]
        for r in smoke:
            fast = (r["img_per_s"] or 0) >= 140 if "swin" in r["job"] else True
            checks.append((f"Throughput {r['job']}", fast, f"{r['img_per_s']} img/s, mean util {r['util_mean']}%"))
        monet = _json(ROOT / "data" / "registry" / "monet_report.json")
        cal = {k: v for k, v in monet.items() if v.get("calibrated")}
        checks.append(("MONET pseudo-labels calibrated on human labels", bool(cal),
                       ", ".join(f"{k}: AUROC {v['heldout_auroc']:.2f}" for k, v in cal.items()) or "missing"))
        prereg = ROOT / "PREREGISTRATION.md"
        frozen = prereg.exists() and re.search(r"^\*{0,2}Status: FROZEN", prereg.read_text(), re.M) is not None
        checks.append(("Preregistration frozen before Phase 2", frozen, "set the status line to 'Status: FROZEN (...)'"))
    if phase in ("phase2", "phase3", "phase4"):
        bad = [r["job"] for r in rows if r["done"] and r["test_bal_acc"] is None]
        checks.append(("Every finished run has test metrics", not bad, ", ".join(bad) or "ok"))
        checks += _noninferiority(rows)
    if phase == "phase4":
        for job in spec["jobs"]:
            if job["name"].startswith("shortcut-"):
                if job.get("kind") != "train":
                    continue
                s = _json(ROOT / "runs" / "phase4" / job["name"] / "xai" / f"shortcut_{job['set']['shortcut']['kind']}_summary.json")
                if s:
                    checks.append((f"Shortcut learned ({job['name']})", s.get("flip_rate", 0) >= 0.9, f"flip rate {s.get('flip_rate')}"))
    if phase == "phase5":
        missing = [j["name"] for j in spec["jobs"] if j.get("kind") == "script" and states.get(j["name"]) != "done"]
        checks.append(("External predictions written for every model", not missing, ", ".join(missing) or "ok"))
    checks.append(("Cumulative GPU hours within budget", ledger_total() <= GPU_BUDGET_HOURS,
                   f"{ledger_total():.2f} / {GPU_BUDGET_HOURS:.0f} h"))
    return checks, rows


def write_report(phase: str, spec: dict, states: dict[str, str]) -> tuple[Path, bool]:
    checks, rows = gate_checks(phase, spec, states)
    ok = all(c[1] for c in checks)
    lines = [f"# {phase}: {spec.get('title', '')}", "",
             f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')}. "
             f"GPU hours this phase: {_phase_hours(phase):.2f} (estimate {spec.get('budget_hours', '?')}).", "",
             f"## Gate: **{'PASS' if ok else 'FAIL'}**", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if p else 'FAIL'} | {d} |" for n, p, d in checks]
    lines += ["", "## Jobs", "", "| Job | State |", "|---|---|"] + [f"| {k} | {v} |" for k, v in states.items()]
    if rows:
        lines += ["", "## Training runs", "", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f")]
    lines += ["", "Review the logs under `runs/" + phase + "/` before starting the next phase."]
    out = ROOT / "reports" / f"{phase}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out, ok
