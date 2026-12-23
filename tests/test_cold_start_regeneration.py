"""``report/generated/`` must be buildable from nothing.

The suite has 57 test files and exactly one of them runs a subprocess. Nothing
else executes the pipeline: the stage-coverage test beside this one reads
``scripts/regenerate_report.py`` as text, so it can tell you the stage list is
complete while every stage in it is broken. That is not a missing test, it is
a category of verification the project did not have, and it is precisely the
category a reviewer exercises by cloning the repository and running the
documented command.

It cost us a real failure. A generator gained an ``\\input``-coverage check
that asks whether files exist before the stages that write them have run, and
the pipeline stopped part way through on any tree where ``report/generated/``
was empty. The suite stayed green for hours, because the suite never ran it.

This test runs ``regenerate_report.py --check``, which copies the tree, empties
``report/generated/`` in the copy, runs every stage against the saved
``results/``, and writes nothing to the real tree. Passing it means a fresh
clone can rebuild the manuscript's inputs.

**Opt in.** It takes minutes rather than seconds, which does not belong in
the suite people run while editing. It was nine minutes on 2026-12-22, most
of it one probe stage, and it grows as stages are added::

    uv run --locked python -m pytest -m coldstart
    RECOMB_COLD_START=1 uv run --locked python -m pytest tests/test_cold_start_regeneration.py

**A skip says so out loud.** A check that can disappear quietly is how the gap
above lasted as long as it did, so when this does not run it writes a line to
the terminal naming itself and how to run it, rather than contributing one
more ``s`` to a summary nobody reads.

**It asserts on the orchestrator's own report, not on its output.** The
progress lines are written for people and get reworded; a test that scrapes
them is reading an instrument standing next to the measurement. ``--report``
writes the outcome as JSON, on failure as well as success, so the assertions
below name the stage that actually stopped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR = ROOT / "scripts" / "regenerate_report.py"

#: Set to 1 to run without naming the marker, for a CI job that wants only
#: this test.
OPT_IN_ENV = "RECOMB_COLD_START"

#: Generous. The point is to distinguish a hung stage from a slow one, not to
#: police the running time; the slowest stage today takes about fifty seconds.
TIMEOUT_S = 1800

HOW = ("run it with:  uv run --locked python -m pytest -m coldstart")


def _opted_in(config: pytest.Config) -> bool:
    if os.environ.get(OPT_IN_ENV) == "1":
        return True
    return "coldstart" in (config.getoption("markexpr", default="") or "")


def _announce(config: pytest.Config, message: str) -> None:
    """Write to the terminal itself, bypassing pytest's output capture.

    ``print`` here would be captured and shown only for a failure, which is
    the one case where this message is not needed.
    """
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(message, yellow=True)
    else:                                       # pragma: no cover
        print(message, file=sys.stderr)


@pytest.mark.coldstart
def test_report_generated_rebuilds_from_empty(request: pytest.FixtureRequest,
                                              tmp_path: Path) -> None:
    if not _opted_in(request.config):
        _announce(request.config,
                  "SKIPPED cold-start rebuild (minutes, not seconds). Nothing "
                  "else in the suite runs the pipeline. " + HOW)
        pytest.skip(f"opt in with -m coldstart or {OPT_IN_ENV}=1")

    assert ORCHESTRATOR.is_file(), f"{ORCHESTRATOR} is missing"
    report = tmp_path / "pipeline.json"

    try:
        proc = subprocess.run(
            [sys.executable, str(ORCHESTRATOR), "--check",
             "--report", str(report)],
            cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the pipeline did not finish within {TIMEOUT_S}s; a "
                    "stage is hung rather than slow")

    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])

    assert report.is_file(), (
        "the orchestrator wrote no --report file, so it failed before the "
        f"first stage ran.\n{tail}")
    r = json.loads(report.read_text(encoding="utf-8"))

    assert r["failed_stage"] is None, (
        f"stage {r['failed_index']} of {r['stages_total']}, "
        f"{r['failed_stage']!r}, failed on a tree whose report/generated/ "
        "was empty. A fresh clone cannot rebuild the manuscript's inputs, "
        "whatever the rest of the suite says.\n"
        f"completed first: {', '.join(r['stages_completed']) or 'none'}\n"
        f"{tail}")

    assert r["completed_all"] and \
        len(r["stages_completed"]) == r["stages_total"], (
        f"only {len(r['stages_completed'])} of {r['stages_total']} stages "
        "ran, and none of them reported a failure, so the pipeline stopped "
        f"without saying why.\n{tail}")

    assert proc.returncode == 0, (
        "every stage ran, so the pipeline bootstraps, but --check still "
        f"exited {proc.returncode}: the rebuild does not match the committed "
        "report/generated/, or a structural check found a problem. That is a "
        "staleness failure rather than a bootstrap one.\n"
        f"{tail}")
