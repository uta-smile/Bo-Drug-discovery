"""The acquisition scan generator, against synthetic cells it cannot misread.

``scripts/acquisition_scan_table.py`` turns 84 stored campaign artefacts into
the supplement's answer to Reviewer 3. Three things in it can go wrong quietly.

First, the EI row does not come from the scan at all. EI was run earlier, by a
different driver, and is paired with the scan only because the two share a
protocol. If that pairing is ever accepted on the strength of a filename, the
table grows a reference column built from campaigns with a different budget or
a different history and still renders perfectly.

Second, the unit of inference. A cell holds campaigns that share a library, a
history draw and an initial design, and two budgets of one family are not two
families. Collapsing in the wrong order inflates ``n`` and shrinks every
interval, and the output looks the same either way.

Third, the statistics have to match the rest of the package. The house
convention lives in ``scripts/family_inference_audit.py``; a second, subtly
different implementation here would put two numbers for one quantity into one
manuscript.

The fixtures below are hand-computable on purpose, so a failure says which of
the three broke rather than that a number moved.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("acquisition_scan_table")

TARGETS = {"A": {}, "B": {}}


def artefact(family, budget, acquisition, diff, *, base=0.40, repeats=2,
             n_pool=100, history=50, k=100, batch=10, excludes_top=True):
    """One stored cell. ``diff`` is the mt-minus-stl recall difference."""
    # k is 100, not the 10 the real sweep uses, so that every recall in
    # these fixtures is a whole number of hits. Recall lives on a 1/k
    # grid and the generator refuses anything off it, because rounding
    # an off-grid value would invent or destroy a tie and the tie is
    # what selects the exact signed-rank test. Points are diff*100
    # either way, so no expected number in this file changes.
    n = 2 * repeats                      # two held-out targets
    h_stl, h_mt = round(base * k), round((base + diff) * k)
    stl = [h_stl / k] * n
    mt = [h_mt / k] * n
    return {
        "family": family, "budget": budget, "acquisition": acquisition,
        "repeats": repeats, "batch": batch, "k": k, "history": history,
        "history_cluster": 0.0, "history_excludes_top": excludes_top,
        "n_pool": n_pool, "per_target": dict(TARGETS),
        "arms": {
            "stl": {"recall": stl, "auc": [1.0] * n, "recall_mean": stl[0],
                    "delta_vs_stl": 0.0},
            "mt": {"recall": mt, "auc": [1.0 + diff] * n,
                   "recall_mean": mt[0], "delta_vs_stl": diff},
        },
    }


# Family "aaa" averages 10 and 20 points; family "bbb" averages 30 and 10.
# So the family vector is [15, 20] and its mean is 17.5.
SCAN = {("aaa", 10): 0.10, ("aaa", 20): 0.20,
        ("bbb", 10): 0.30, ("bbb", 20): 0.10}
# EI's own family vector is [5, 5], mean 5.
EI = {("aaa", 10): 0.05, ("aaa", 20): 0.05,
      ("bbb", 10): 0.05, ("bbb", 20): 0.05}


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A results directory holding one rule, its EI partner and a main cell."""
    res = tmp_path / "results"
    res.mkdir()
    for (fam, b), d in SCAN.items():
        (res / f"acq_{fam}_b{b}_ucb.json").write_text(
            json.dumps(artefact(fam, b, "ucb", d)), encoding="utf-8")
    for (fam, b), d in EI.items():
        (res / f"win_{fam}_b{b}.json").write_text(
            json.dumps(artefact(fam, b, "ei", d)), encoding="utf-8")
        (res / f"win32_{fam}_b{b}.json").write_text(
            json.dumps(artefact(fam, b, "ei", d, repeats=8)), encoding="utf-8")
    monkeypatch.setattr(gen, "RESULTS", res)
    monkeypatch.setattr(gen, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(gen, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(gen, "OUT_JSON", tmp_path / "scan.json")
    return tmp_path


# ---------------------------------------------------------------------------
# the unit of inference

def test_budgets_collapse_into_families_before_anything_is_tested():
    cells = {("aaa", 10): 10.0, ("aaa", 20): 20.0,
             ("bbb", 10): 30.0, ("bbb", 20): 10.0}
    assert gen.to_families(cells) == {"aaa": 15.0, "bbb": 20.0}


def test_family_summary_is_over_families_not_cells():
    """Four cells, two families. If `n` ever becomes 4 the intervals halve and
    nothing else about the output changes."""
    s = gen.summarize(gen.to_families(
        {("aaa", 10): 10.0, ("aaa", 20): 20.0,
         ("bbb", 10): 30.0, ("bbb", 20): 10.0}).values())
    assert s["n"] == 2
    assert s["mean"] == pytest.approx(17.5)
    assert s["positive"] == 2
    assert s["p_floor"] == pytest.approx(0.5)


def test_summarize_matches_the_house_implementation():
    """The same vector through this generator and through the package's own
    inference audit. Two implementations of one convention is how a manuscript
    ends up quoting two different intervals for one quantity."""
    audit = _load("family_inference_audit")
    for values in ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                   [-1.0, 2.0, 3.0, -4.0, 5.0, 6.0],
                   [2.0, 2.0, 3.0, 4.0, 5.0, 6.0]):     # a tie, so not exact
        mine = gen.summarize(values)
        theirs = audit.summarize(values, unit="family", name="t", source="t")
        assert mine["mean"] == pytest.approx(theirs["estimate"])
        assert mine["ci95"] == pytest.approx(theirs["ci95"])
        assert mine["p"] == pytest.approx(theirs["p"])
        assert mine["p_floor"] == pytest.approx(theirs["p_floor"])
        assert mine["positive"] == theirs["positive"]


def test_the_wilcoxon_floor_is_reported_with_the_p_value():
    """At six families a unanimous result sits exactly on the floor, and the
    p then carries no more information than the sign count."""
    s = gen.summarize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert s["p"] == pytest.approx(2 / 2 ** 6)
    assert s["p_floor"] == pytest.approx(2 / 2 ** 6)


# ---------------------------------------------------------------------------
# the EI pairing

def test_ei_partner_is_accepted_only_on_a_matching_protocol(results):
    cells = gen.load_scan()
    partners, notes = gen.ei_partners(cells)
    assert set(partners) == set(SCAN)
    assert notes == []
    assert all(p["_path"].startswith("win_") for p in partners.values())


def test_a_partner_with_the_wrong_protocol_is_refused_and_reported(results):
    """`win32_*` carries 8 repeats against the scan's 2. It matches on family
    and budget, which is exactly the trap: only the protocol separates them."""
    for path in (results / "results").glob("win_*.json"):
        path.unlink()
    for path in (results / "results").glob("win32_*.json"):
        path.rename(path.with_name(path.name.replace("win32_", "win_")))
    partners, notes = gen.ei_partners(gen.load_scan())
    assert partners == {}
    assert len(notes) == len(SCAN)
    assert all("no EI artefact matches" in n for n in notes)


def test_a_cell_without_a_partner_leaves_the_rest_intact(results):
    (results / "results" / "win_aaa_b10.json").unlink()
    partners, notes = gen.ei_partners(gen.load_scan())
    assert ("aaa", 10) not in partners
    assert len(partners) == len(SCAN) - 1
    assert len(notes) == 1


# ---------------------------------------------------------------------------
# end to end

def test_generated_table_and_macros_are_well_formed(results):
    gen.main()
    table = (results / "table.tex").read_text(encoding="utf-8")
    cols = len(re.search(r"\\begin\{tabular\}\{([a-z|]+)\}", table).group(1))
    body = [l for l in table.splitlines() if l and not l.startswith("%")]
    for line in body:
        if "&" in line:
            assert line.rstrip().endswith("\\\\"), f"row lost its break: {line}"
            if "multicolumn" not in line:
                assert line.count("&") + 1 == cols, f"wrong width: {line}"
    assert table.count("\\begin{tabular}") == table.count("\\end{tabular}") == 1

    macros = (results / "macros.tex").read_text(encoding="utf-8")
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros)
    assert len(names) == len(set(names)), "a macro is defined twice"
    assert all(n.startswith(("acqScan", "eiUnderflow")) for n in names)
    for line in macros.splitlines():
        if line and not line.startswith("%"):
            assert re.fullmatch(r"\\newcommand\{\\[A-Za-z]+\}\{.*\}", line)


def test_emitted_numbers_are_the_hand_computed_ones(results):
    gen.main()
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                             (results / "macros.tex").read_text(encoding="utf-8")))
    assert macros["acqScanCells"] == "4"
    assert macros["acqScanFamilies"] == "2"
    assert macros["acqScanGainUcb"] == "$+17.50$"
    assert macros["acqScanGainEi"] == "$+5.00$"
    # ucb minus ei, family by family: (15-5) and (20-5), mean 12.5.
    assert macros["acqScanVsEiUcb"] == "$+12.50$"
    assert macros["acqScanCellPosUcb"] == "4/4"
    assert macros["acqScanPosUcb"] == "2/2"
    # The power comparison is read off a main-grid artefact, never typed.
    assert macros["acqScanMainRepeats"] == "8"


def test_rerunning_changes_nothing(results):
    """The generator is read-only over its inputs, so a second run on an
    unchanged results directory must produce the same bytes."""
    gen.main()
    first = [(results / n).read_bytes()
             for n in ("table.tex", "macros.tex", "scan.json")]
    gen.main()
    second = [(results / n).read_bytes()
              for n in ("table.tex", "macros.tex", "scan.json")]
    assert first == second


def test_rule_order_follows_the_library_tuple(results):
    """Row order is taken from `molbo.acquisition.ACQUISITIONS` so a rule added
    there appears without this generator being edited. Hard-coding the order
    here instead would silently drop a new rule from the table."""
    for fam, b in SCAN:
        src = results / "results" / f"acq_{fam}_b{b}_ucb.json"
        for rule in ("pi", "ts"):
            src.with_name(f"acq_{fam}_b{b}_{rule}.json").write_text(
                src.read_text(encoding="utf-8"), encoding="utf-8")
    gen.main()
    table = (results / "table.tex").read_text(encoding="utf-8")
    order = [l.split("&")[0].strip() for l in table.splitlines()
             if "&" in l and "Rule" not in l and "multicolumn" not in l]
    assert order == ["EI", "UCB", "PI", "Thompson"]


def test_macro_names_survive_an_underscored_rule():
    assert gen.macro_name("switch_rr") == "SwitchRr"
    assert gen.macro_name("ei") == "Ei"
