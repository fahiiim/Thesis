"""The telemetry sampler must not outlive a trainer that is killed with SIGKILL (out-of-memory killer)."""

import os
import signal
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")

PARENT = """
import subprocess, sys, time
sys.path.insert(0, {root!r})
from src.training.common import die_with_parent
child = subprocess.Popen(["sleep", "60"], preexec_fn={hook})
print(child.pid, flush=True)
time.sleep(60)
"""


def run_parent(hook: str) -> tuple[subprocess.Popen, int]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parent = subprocess.Popen([sys.executable, "-c", PARENT.format(root=root, hook=hook)], stdout=subprocess.PIPE, text=True)
    return parent, int(parent.stdout.readline())


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as f:  # a zombie is dead for our purpose
        return f.read().split()[2] != "Z"


def test_child_dies_when_parent_is_killed():
    parent, child = run_parent("die_with_parent")
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    for _ in range(50):
        if not alive(child):
            break
        time.sleep(0.05)
    assert not alive(child)


def test_without_the_hook_the_child_survives():  # shows what the hook prevents
    parent, child = run_parent("None")
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    time.sleep(0.3)
    try:
        assert alive(child)
    finally:
        os.kill(child, signal.SIGTERM)
