"""Limitation claims the artefacts have falsified.

Every other check in the suite protects a sentence that quotes a quantity. A
limitation claim quotes nothing, so no macro behind it can go stale, nothing
regenerates it, and it survives a correct build and a green suite while being
false. The registry in ``scripts/family_inference_audit.py`` inverts the
trigger: the sentence is falsified by an artefact appearing rather than by a
number moving.

``test_no_registered_claim_is_stale`` is the gate. It is expected to fail
while a registered sentence is still in the manuscript and its artefact is on
disk. That is the check working, not the check being broken. It goes green
when the prose is corrected, and it must not be skipped or softened to make
the suite quiet.

The other tests here pin the registry's shape and its two-halves rule, so a
future entry cannot be written in a way that reports an alarm it has not
established.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "family_inference_audit", ROOT / "scripts" / "family_inference_audit.py")
fia = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fia)

PAPERS = [ROOT / "report" / "paper.tex", ROOT / "report" / "supplement.tex"]


# ---------------------------------------------------------------------------
# the gate

def test_no_registered_claim_is_stale():
    """Each registered sentence is absent, or its falsifying artefact is."""
    problems: list[str] = []
    fia.stale_claim_check(PAPERS, problems)
    assert problems == [], "\n".join(problems)


# ---------------------------------------------------------------------------
# the registry's shape

def test_every_entry_is_complete_and_hand_written():
    assert fia.STALE_CLAIMS, "the registry is empty"
    for entry in fia.STALE_CLAIMS:
        assert set(entry) == {"name", "claim", "falsified_by", "why"}
        assert entry["name"] and entry["name"] == entry["name"].lower()
        assert entry["claim"].strip() == entry["claim"]
        assert callable(entry["falsified_by"])
        assert entry["why"], f"{entry['name']} does not say why"


def test_entry_names_are_unique():
    names = [e["name"] for e in fia.STALE_CLAIMS]
    assert len(names) == len(set(names))


def test_every_predicate_returns_a_verdict_and_its_evidence():
    for entry in fia.STALE_CLAIMS:
        falsified, evidence = entry["falsified_by"]()
        assert isinstance(falsified, bool)
        assert isinstance(evidence, str) and evidence, (
            f"{entry['name']} gives no evidence for its verdict")


def test_registered_claims_are_literal_sentences_not_patterns():
    """A regular expression would reintroduce the general scan this registry
    exists instead of. Entries are matched as plain substrings."""
    for entry in fia.STALE_CLAIMS:
        assert not any(ch in entry["claim"] for ch in r"\^$*+?|[]()"), (
            f"{entry['name']} looks like a pattern, not a sentence")


# ---------------------------------------------------------------------------
# a claim is flagged only when both halves hold

@pytest.fixture
def two_halves(tmp_path, monkeypatch):
    """A registry of one entry whose artefact and sentence can be toggled."""
    results = tmp_path / "results"
    results.mkdir()
    paper = tmp_path / "paper.tex"

    def present():
        hits = sorted(results.glob("evidence_*.json"))
        return bool(hits), f"{len(hits)} artefacts on disk"

    monkeypatch.setattr(fia, "STALE_CLAIMS", (
        {"name": "example", "claim": "This is untested",
         "falsified_by": present, "why": "it has been tested"},))

    def run(*, artefact: bool, sentence: bool):
        for stale in results.glob("evidence_*.json"):
            stale.unlink()
        if artefact:
            (results / "evidence_one.json").write_text("{}", encoding="utf-8")
        paper.write_text(
            "Some prose. This is untested. More prose.\n" if sentence
            else "Some prose. More prose.\n", encoding="utf-8")
        problems: list[str] = []
        report = fia.stale_claim_check([paper], problems)
        return report["claims"][0], problems

    return run


def test_artefact_and_sentence_together_are_flagged(two_halves):
    claim, problems = two_halves(artefact=True, sentence=True)
    assert claim["stale"] is True
    assert len(problems) == 1
    assert "This is untested" in problems[0]
    assert "it has been tested" in problems[0], "the problem must say why"
    assert "paper.tex" in problems[0], "the problem must name where"


def test_an_artefact_without_the_sentence_is_silent(two_halves):
    """The usual healthy state after the prose is corrected."""
    claim, problems = two_halves(artefact=True, sentence=False)
    assert claim["artefact_present"] is True
    assert claim["sites"] == []
    assert claim["stale"] is False
    assert problems == []


def test_a_sentence_without_its_artefact_is_silent(two_halves):
    """A claim may be registered before the work that falsifies it exists."""
    claim, problems = two_halves(artefact=False, sentence=True)
    assert claim["artefact_present"] is False
    assert claim["sites"] == ["paper.tex"]
    assert claim["stale"] is False
    assert problems == []


def test_neither_half_is_silent(two_halves):
    claim, problems = two_halves(artefact=False, sentence=False)
    assert claim["stale"] is False
    assert problems == []


# ---------------------------------------------------------------------------
# the acquisition predicate reads the scan rather than naming rules

def test_acquisition_predicate_reads_rules_off_the_filenames(tmp_path,
                                                             monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(fia, "RESULTS", results)

    found, evidence = fia._non_ei_acquisition_rules()
    assert found is False
    assert "no non-EI" in evidence

    # EI alone is the rule the campaigns already run, so it falsifies nothing.
    (results / "acq_cyp_b74_ei.json").write_text("{}", encoding="utf-8")
    found, evidence = fia._non_ei_acquisition_rules()
    assert found is False

    # A rule name carrying an underscore must survive the split.
    (results / "acq_cyp_b74_switch_rr.json").write_text("{}", encoding="utf-8")
    (results / "acq_mmp_b55_ucb.json").write_text("{}", encoding="utf-8")
    found, evidence = fia._non_ei_acquisition_rules()
    assert found is True
    assert "switch_rr" in evidence and "ucb" in evidence
    assert "ei" not in evidence.split(": ")[1].split(", ")


def test_the_live_scan_covers_more_than_one_rule():
    """Grounding the registered entry in what is actually on disk, so the
    gate cannot pass merely because the artefacts went missing."""
    found, evidence = fia._non_ei_acquisition_rules()
    assert found is True, f"the acquisition scan is gone: {evidence}"


# ---------------------------------------------------------------------------
# the check follows the manuscript rather than opening two named files

def test_the_check_follows_inputs_into_the_supplement():
    """S8 is reached only through ``\\input{revision_controls}``. A check that
    opened the named files alone would cover less than it reports."""
    problems: list[str] = []
    report = fia.stale_claim_check(PAPERS, problems)
    assert "revision_controls.tex" in report["documents"]
    assert "paper.tex" in report["documents"]
    assert "supplement.tex" in report["documents"]
