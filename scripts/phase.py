"""Run the thesis phase by phase, with resumable jobs, a 60 GPU-hour budget and gate reports.

    python -m scripts.phase status               # every phase: done / partial / pending, GPU hours used
    python -m scripts.phase run phase1           # run pending jobs of a phase (resumes partial jobs)
    python -m scripts.phase run phase2 --only scope-swin-ham-s1
    python -m scripts.phase run phase2 --dry-run # print the commands only
    python -m scripts.phase report phase2        # gate checks -> reports/phase2.md

Job lists live in configs/phases/<phase>.yaml. A training job is done when its run directory has
done.json; a script job is done when runs/<phase>/_done/<name> exists. Before starting, the runner
refuses to exceed the remaining budget (estimated hours of pending jobs vs. runs/ledger.csv).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from src.training.common import GPU_BUDGET_HOURS, ROOT, ledger_total

PHASE_DIR = ROOT / "configs" / "phases"
PHASES = [p.stem for p in sorted(PHASE_DIR.glob("phase*.yaml"))]


def load_phase(name: str) -> dict:
    spec = yaml.safe_load((PHASE_DIR / f"{name}.yaml").read_text())
    spec.setdefault("jobs", [])
    return spec


def run_dir(phase: str, job: dict) -> Path:
    return ROOT / "runs" / phase / job["name"]


def marker(phase: str, job: dict) -> Path:
    return ROOT / "runs" / phase / "_done" / job["name"]


def job_state(phase: str, job: dict) -> str:
    if job.get("kind") == "pending":
        return "not-implemented"
    if job["kind"] == "train":
        d = run_dir(phase, job)
        if (d / "done.json").exists():
            return "done"
        return "partial" if (d / "last.pth").exists() else "pending"
    return "done" if marker(phase, job).exists() else "pending"


def expand(value, phase: str):
    """Placeholders: {runs} -> runs dir, {run:<phase>/<job>} -> that job's run dir."""
    if isinstance(value, list):
        return [expand(v, phase) for v in value]
    if not isinstance(value, str):
        return value
    value = value.replace("{runs}", str(ROOT / "runs")).replace("{phase}", phase)
    while "{run:" in value:
        start = value.index("{run:")
        end = value.index("}", start)
        ref = value[start + 5:end]
        value = value[:start] + str(ROOT / "runs" / ref) + value[end + 1:]
    return value


def command(phase: str, job: dict) -> list[str]:
    if job["kind"] == "train":
        cmd = [sys.executable, "-m", "scripts.train", "--config", str(ROOT / job["config"]),
               "--run-dir", str(run_dir(phase, job)), "--phase", phase]
        for key, val in (job.get("set") or {}).items():
            cmd += ["--set", f"{key}={yaml.safe_dump(val, default_flow_style=True).strip().removesuffix('...').strip()}"]
        cmd += [str(a) for a in job.get("args", [])]
        return cmd
    return [sys.executable if c == "python" else c for c in expand(job["cmd"], phase)]


def cmd_status(phases: list[str]) -> None:
    used = ledger_total()
    print(f"GPU budget: {used:.2f} h used of {GPU_BUDGET_HOURS:.0f} h ({GPU_BUDGET_HOURS - used:.2f} h left)\n")
    for ph in phases:
        spec = load_phase(ph)
        states = [(j, job_state(ph, j)) for j in spec["jobs"]]
        pending_h = sum(j.get("est_hours", 0) for j, s in states if s in ("pending", "partial"))
        counts = {s: sum(1 for _, x in states if x == s) for s in ("done", "partial", "pending", "not-implemented")}
        print(f"{ph}: {spec.get('title', '')}")
        print(f"   {counts}  est. remaining {pending_h:.1f} GPU h")
        for j, s in states:
            print(f"     [{s:>15}] {j['name']:<40} ~{j.get('est_hours', 0):.2f} h")
        print()


def cmd_run(phase: str, only: list[str] | None, dry: bool, force_budget: bool, keep_going: bool) -> int:
    spec = load_phase(phase)
    jobs = [j for j in spec["jobs"] if not only or j["name"] in only]
    todo = [j for j in jobs if job_state(phase, j) in ("pending", "partial")]
    skipped = [j["name"] for j in jobs if job_state(phase, j) == "not-implemented"]
    if skipped:
        print(f"Skipping jobs without an implementation yet: {skipped}")
    est = sum(j.get("est_hours", 0) for j in todo)
    left = GPU_BUDGET_HOURS - ledger_total()
    print(f"{phase}: {len(todo)} jobs to run, est. {est:.2f} GPU h; budget left {left:.2f} h")
    if est > left and not force_budget and not dry:
        print("Refusing: estimate exceeds remaining budget. Trim the job list or pass --force-budget.")
        return 2
    failures = 0
    for job in todo:
        cmd = command(phase, job)
        print("\n$ " + " ".join(cmd), flush=True)
        if dry:
            continue
        log = ROOT / "runs" / phase / f"{job['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as handle:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                handle.write(line)
            code = proc.wait()
        if code == 0:
            if job["kind"] != "train":
                marker(phase, job).parent.mkdir(parents=True, exist_ok=True)
                marker(phase, job).touch()
        else:
            failures += 1
            print(f"Job {job['name']} failed with exit code {code}; see {log}")
            if not keep_going:
                return code
    print(f"\n{phase}: finished with {failures} failure(s). Next: python -m scripts.phase report {phase}")
    return 1 if failures else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("phase", nargs="?")
    r = sub.add_parser("run")
    r.add_argument("phase", choices=PHASES)
    r.add_argument("--only", nargs="+")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--force-budget", action="store_true")
    r.add_argument("--keep-going", action="store_true")
    g = sub.add_parser("report")
    g.add_argument("phase", choices=PHASES)
    args = p.parse_args(argv)
    if args.cmd == "status":
        cmd_status([args.phase] if args.phase else PHASES)
        return 0
    if args.cmd == "run":
        return cmd_run(args.phase, args.only, args.dry_run, args.force_budget, args.keep_going)
    from src.phases.gates import write_report

    spec = load_phase(args.phase)
    path, ok = write_report(args.phase, spec, {j["name"]: job_state(args.phase, j) for j in spec["jobs"]})
    print(path.read_text())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
