"""Every producer of a file a staged generator reads must be orchestrated.

The defect, once: a script writes a file under ``results/``, a STAGED
generator reads that file and turns it into macros, and the writer is not a
stage. ``scripts/regenerate_report.py`` then rebuilds those macros from
whatever the writer last left on disk, while every number around them
updates. Nothing in the repository noticed.

Two existing checks are blind to it by construction.
``tests/test_regenerate_report_stages.py`` triggers on a script that writes
into the generated directory; these write JSON into ``results/``.
``tests/test_floor_bound_audit.py`` reads the generated layer, and this
lives one layer above it.

The two instances found by hand -- the expected-improvement underflow probe
and the log EI divergence audit -- surfaced only because their macros
happened to sit in a file being audited for an unrelated reason. That is
luck, not a method, so this tests the shape instead.
"""
from __future__ import annotations

import importlib.util
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "results_producer_audit", ROOT / "scripts" / "results_producer_audit.py")
rpa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rpa)


# Scripts this audit cannot read well enough to classify. Each one counts as
# unorchestrated, and each is listed here deliberately rather than silently
# tolerated: a NEW unclassifiable script fails this test and has to be
# looked at. ei_underflow_probe.py is the honest case -- its --out has no
# default, so no static reading can know where it writes, which is why it
# needed a driver (scripts/run_underflow_probes.py) to become a stage.
KNOWN_UNRESOLVED = {
    "analyze_search_space.py", "auxiliary_count_sweep.py", "block_level.py",
    "crossed_auxiliary.py", "degradation_audit.py", "ei_underflow_probe.py",
    "experiment_inventory.py", "figure_quality_ladder.py",
    "figure_seed_rho.py", "figure_threshold.py", "leak_audit.py",
    "preprocessing_audit.py", "regenerate_tables.py",
    "run_crossed_parallel.py", "scale_protocol.py", "selection_diagnosis.py",
    "train_prior.py",
}


def test_no_unorchestrated_producer_feeds_a_stage():
    """The defect proper."""
    loose = rpa.unorchestrated()
    assert not loose, (
        "these scripts write a file that a staged generator reads, but are "
        "not stages of scripts/regenerate_report.py, so the documented "
        "regeneration command rebuilds those macros from whatever was last "
        "left on disk:\n  "
        + "\n  ".join(f"{r['script']} -> {', '.join(r['feeds_a_stage'])}"
                      for r in loose)
        + "\n\nAdd each to STAGES, or to EXEMPT in "
          "scripts/results_producer_audit.py with the reason.")


def test_the_set_this_audit_cannot_read_has_not_grown():
    """Fail closed. A script the audit cannot classify is not thereby safe;
    it is a script nobody has checked. Holding the set fixed means a new one
    has to be looked at rather than absorbed."""
    now = {r["script"] for r in rpa.unresolved_producers()}
    new = sorted(now - KNOWN_UNRESOLVED)
    assert not new, (
        "new scripts this audit cannot classify. Each writes somewhere it "
        "cannot resolve while referring to results/, so it may be feeding a "
        "stage: " + ", ".join(new))
    gone = sorted(KNOWN_UNRESOLVED - now)
    assert not gone, (
        "these became classifiable or went away; drop them from "
        "KNOWN_UNRESOLVED so the list keeps meaning something: "
        + ", ".join(gone))


def test_the_two_probes_that_started_this_are_stages_now():
    """The instances, kept as a regression. Named rather than counted: if
    either falls out of the pipeline the macros go stale silently, and the
    log EI control is load-bearing for the generality argument."""
    done = rpa.staged()
    assert "run_underflow_probes.py" in done, (
        "the underflow probe driver must run before acquisition_scan_table "
        "globs results/ei_underflow_*.json")
    assert "logei_divergence_audit.py" in done, (
        "the divergence audit must run before generality_acquisition_table "
        "reads results/logei_divergence.json")


def test_the_dependency_is_declared_and_not_left_to_position():
    """Ordering by luck is the same defect with a longer fuse. The
    orchestrator enforces `requires`, so the dependency has to be stated."""
    src = (ROOT / "scripts" / "regenerate_report.py").read_text(
        encoding="utf-8")
    assert 'requires=("underflow_probes",)' in src
    assert 'requires=("logei_divergence",)' in src


def test_the_audit_detects_a_hole_it_has_not_been_told_about(tmp_path,
                                                             monkeypatch):
    """The test that stops this file passing for the wrong reason.

    An audit that finds nothing is indistinguishable from an audit that
    looks for nothing. This plants a producer and a staged consumer in a
    temporary tree and asserts the sweep flags the pair.
    """
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "regenerate_report.py").write_text(textwrap.dedent('''
        STAGES = (
            Stage("reader", ("scripts/reader.py",)),
        )
    '''), encoding="utf-8")
    (scripts / "writer.py").write_text(textwrap.dedent('''
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[1]
        OUT = ROOT / "results" / "planted.json"
        OUT.write_text("{}", encoding="utf-8")
    '''), encoding="utf-8")
    (scripts / "reader.py").write_text(textwrap.dedent('''
        import json
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[1]
        SRC = ROOT / "results" / "planted.json"
        data = json.loads(SRC.read_text(encoding="utf-8"))
    '''), encoding="utf-8")

    monkeypatch.setattr(rpa, "SCRIPTS", scripts)
    monkeypatch.setattr(rpa, "ORCHESTRATOR", scripts / "regenerate_report.py")
    monkeypatch.setattr(rpa, "EXEMPT", {})

    loose = rpa.unorchestrated()
    names = {r["script"] for r in loose}
    assert "writer.py" in names, (
        "the sweep failed to notice an unstaged script writing a file the "
        f"one stage reads; it found {names or 'nothing'}")
    row = next(r for r in loose if r["script"] == "writer.py")
    assert row["feeds_a_stage"], "the consumer link must be reported too"


def test_a_producer_nothing_reads_is_not_called_a_defect(tmp_path,
                                                         monkeypatch):
    """The other half of the same question. Flagging every script that
    writes under results/ would flag most of the repository, and an audit
    that cries wolf is one nobody runs. A producer no stage reads is
    reported as latent, not as a failure."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "regenerate_report.py").write_text(
        'STAGES = (Stage("reader", ("scripts/reader.py",)),)\n',
        encoding="utf-8")
    (scripts / "writer.py").write_text(textwrap.dedent('''
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[1]
        OUT = ROOT / "results" / "nobody_reads_this.json"
        OUT.write_text("{}", encoding="utf-8")
    '''), encoding="utf-8")
    (scripts / "reader.py").write_text(textwrap.dedent('''
        import json
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[1]
        SRC = ROOT / "results" / "something_else.json"
        data = json.loads(SRC.read_text(encoding="utf-8"))
    '''), encoding="utf-8")

    monkeypatch.setattr(rpa, "SCRIPTS", scripts)
    monkeypatch.setattr(rpa, "ORCHESTRATOR", scripts / "regenerate_report.py")
    monkeypatch.setattr(rpa, "EXEMPT", {})

    assert not rpa.unorchestrated()
    rows = rpa.audit()
    writer = next(r for r in rows if r["script"] == "writer.py")
    assert writer["kind"] == "PRODUCER"
    assert not writer["feeds_a_stage"]
