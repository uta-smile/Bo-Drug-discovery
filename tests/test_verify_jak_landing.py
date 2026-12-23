"""The check that runs when the generality sweep's last cell lands.

``scripts/verify_jak_landing.py`` tests a prediction rather than reporting a
number: log EI is a strictly increasing transform of expected improvement,
so the two rules cannot select differently, so ``gen_ei_jak_b300`` is
required to be bit-identical to ``gen_logei_jak_b300``.

A check that can only pass is worth nothing, so the failing path is tested
first and in more detail than the passing one. These tests run against
synthetic artefacts in a temporary directory, so they work before the real
cell exists -- which is the whole point, since the check must be known good
before the one moment it is needed.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "verify_jak_landing", ROOT / "scripts" / "verify_jak_landing.py")
vjl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vjl)


def artefact(mt, stl):
    return {
        "family": "jak", "budget": 300, "acquisition": "x", "repeats": 2,
        "batch": 10, "k": 10, "history": 50, "history_cluster": 0.0,
        "history_excludes_top": False, "n_pool": 100,
        "per_target": {"A": {}},
        "arms": {
            "stl": {"recall": list(stl), "auc": [1.0] * len(stl),
                    "recall_mean": sum(stl) / len(stl), "delta_vs_stl": 0.0},
            "mt": {"recall": list(mt), "auc": [1.0] * len(mt),
                   "recall_mean": sum(mt) / len(mt),
                   "delta_vs_stl": sum(mt) / len(mt) - sum(stl) / len(stl)},
        },
    }


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A sweep with every cell but the last, ready for it to arrive."""
    res = tmp_path / "generality"
    res.mkdir()
    # six complete families for both rules, identical as the rules require
    for i, fam in enumerate(("cathepsin", "cyp", "dpp", "hdac", "mmp",
                             "pi3k")):
        for b in (200, 300):
            mt = [0.5 + 0.01 * i, 0.52 + 0.01 * i]
            stl = [0.4, 0.42]
            for rule in ("ei", "logei"):
                (res / f"gen_{rule}_{fam}_b{b}.json").write_text(
                    json.dumps(artefact(mt, stl)), encoding="utf-8")
    # jak at budget 200 only, for both rules: the state before the landing
    for rule in ("ei", "logei"):
        (res / f"gen_{rule}_jak_b200.json").write_text(
            json.dumps(artefact([0.60, 0.62], [0.50, 0.52])),
            encoding="utf-8")
    # and the twin the pending cell will be checked against
    (res / "gen_logei_jak_b300.json").write_text(
        json.dumps(artefact([0.70, 0.72], [0.55, 0.57])), encoding="utf-8")

    macro_dir = tmp_path / "macros"
    macro_dir.mkdir()
    (macro_dir / "macros_generality.tex").write_text(
        "\\newcommand{\\genAcqGainEi}{$+11.30$}\n"
        "\\newcommand{\\genAcqUnchanged}{$1$}\n", encoding="utf-8")
    (macro_dir / "macros_acquisition.tex").write_text("", encoding="utf-8")

    monkeypatch.setattr(vjl, "RESULTS", res)
    monkeypatch.setattr(vjl, "MACRO_DIR", macro_dir)
    monkeypatch.setattr(vjl, "GENERATORS", ())   # no real regeneration here
    return res, macro_dir


def test_it_declines_while_the_cell_is_missing(staged, capsys):
    """Reporting on an absent cell is worse than reporting nothing: the
    numbers would look final and be six families old."""
    assert vjl.main() == 2
    out = capsys.readouterr().out
    assert "has not landed yet" in out
    assert "Re-run" in out


def test_a_cell_that_breaks_the_prediction_stops_the_run(staged, capsys):
    """The case that matters. If the arrays differ, log EI's monotonicity
    has been violated, which cannot happen arithmetically -- so the sweep is
    at fault and the number must not be written. A nonzero exit and an
    explicit instruction to stop, not a warning buried in output."""
    res, _ = staged
    (res / "gen_ei_jak_b300.json").write_text(
        json.dumps(artefact([0.70, 0.73], [0.55, 0.57])),  # second repeat off
        encoding="utf-8")
    assert vjl.main() == 1
    out = capsys.readouterr().out
    assert "PREDICTION FAILED" in out
    assert "largest difference" in out
    assert "Stop here" in out


def test_a_difference_that_leaves_the_mean_alone_is_still_caught(staged,
                                                                 capsys):
    """The subtle version of the same failure: two repeats swapped keeps the
    cell mean exactly, so a check on recall_mean would pass it. The
    comparison is elementwise for this reason."""
    res, _ = staged
    (res / "gen_ei_jak_b300.json").write_text(
        json.dumps(artefact([0.72, 0.70], [0.55, 0.57])),  # same mean
        encoding="utf-8")
    assert vjl.main() == 1
    assert "PREDICTION FAILED" in capsys.readouterr().out


def test_the_predicted_cell_passes_and_the_families_agree(staged, capsys):
    """The expected path: identical arrays, seven families, ei equal to
    logei on every one."""
    res, _ = staged
    (res / "gen_ei_jak_b300.json").write_text(
        json.dumps(artefact([0.70, 0.72], [0.55, 0.57])), encoding="utf-8")
    assert vjl.main() == 0
    out = capsys.readouterr().out
    assert "bit-identical" in out
    assert "ei and logei agree on every family." in out
    assert "over 7 families" in out


def test_it_reports_every_macro_that_moved(staged, capsys):
    """Regeneration without a before-and-after is an assertion. The report
    has to name added, removed and changed macros, so a value that moves
    under a sentence quoting it cannot pass unnoticed."""
    res, macro_dir = staged
    (res / "gen_ei_jak_b300.json").write_text(
        json.dumps(artefact([0.70, 0.72], [0.55, 0.57])), encoding="utf-8")

    def rewrite():
        (macro_dir / "macros_generality.tex").write_text(
            "\\newcommand{\\genAcqGainEi}{$+10.60$}\n"
            "\\newcommand{\\genAcqUnchanged}{$1$}\n"
            "\\newcommand{\\genAcqBrandNew}{$7$}\n", encoding="utf-8")

    original = vjl.macros

    def macros_then_rewrite():
        got = original()
        if not getattr(macros_then_rewrite, "done", False):
            macros_then_rewrite.done = True
            rewrite()
        return got

    vjl.macros = macros_then_rewrite
    try:
        assert vjl.main() == 0
    finally:
        vjl.macros = original
    out = capsys.readouterr().out
    assert "genAcqGainEi" in out and "+11.30" in out and "+10.60" in out
    assert "genAcqBrandNew" in out and "(absent)" in out
    assert "genAcqUnchanged" not in out, "an unchanged macro is noise"
