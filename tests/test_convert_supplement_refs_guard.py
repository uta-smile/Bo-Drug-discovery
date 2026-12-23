"""The --apply guard on scripts/convert_supplement_refs.py.

The conversion was retired because applying it alone turns 28 working
literals into 28 undefined references, and because the two changes that
would make it safe live in files the script does not own. A module
docstring records that. A docstring does not stop somebody who runs
``--apply`` in six months, so the script refuses instead, and these tests
exist because an untested guard is one refactor away from waving everything
through while still looking like a guard.

The case that matters most is not that it refuses today. It is that it
refuses for each reason separately, stops refusing once both requirements
are met, and treats anything it cannot read as unmet rather than as safe.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "convert_supplement_refs", ROOT / "scripts" / "convert_supplement_refs.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

PREAMBLE = "\\usepackage{xr-hyper}\n\\externaldocument{supplement}\n"

CHECK_BLOCK = (
    "  if grep -Eq '(Citation|Reference) .* undefined|"
    "There were undefined references' \"$doc.log\"; then\n"
    "    echo \"ERROR: unresolved citations or references in $doc.log\"\n"
    "    exit 1\n"
    "  fi\n")

LOOP_BUILD = (
    "#!/usr/bin/env bash\n"
    "set -eu\n"
    "for doc in paper supplement; do\n"
    "  pdflatex \"$doc\" >/dev/null\n"
    + CHECK_BLOCK +
    "done\n")

# the remedy: compile both, then check both, so supplement.aux exists before
# the paper's references are judged
AFTER_BUILD = (
    "#!/usr/bin/env bash\n"
    "set -eu\n"
    "for doc in paper supplement; do\n"
    "  pdflatex \"$doc\" >/dev/null\n"
    "done\n"
    "for doc in paper supplement; do\n"
    + CHECK_BLOCK +
    "done\n")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Point the guard at a scratch paper.tex and build.sh."""
    def build(paper: str | None, sh: str | None) -> Path:
        if paper is not None:
            (tmp_path / "paper.tex").write_text(paper, encoding="utf-8")
        if sh is not None:
            (tmp_path / "build.sh").write_text(sh, encoding="utf-8")
        monkeypatch.setattr(conv, "PAPER", tmp_path / "paper.tex")
        monkeypatch.setattr(conv, "BUILD", tmp_path / "build.sh")
        return tmp_path
    return build


def test_the_repository_as_it_stands_is_refused():
    """The live tree must not satisfy the guard, or it guards nothing."""
    assert conv.unmet_requirements(), (
        "the guard accepts the repository as it stands; either the two "
        "preamble lines and the build.sh restructure have landed, in which "
        "case this test should be updated deliberately, or the guard has "
        "stopped working")


def test_a_missing_package_is_named_on_its_own(tree):
    tree("\\documentclass{article}\n", AFTER_BUILD)
    unmet = conv.unmet_requirements()
    assert any("xr-hyper" in u for u in unmet)


def test_loading_the_package_without_declaring_the_document_is_refused(tree):
    """xr-hyper alone resolves nothing; the declaration is the other half."""
    tree("\\usepackage{xr-hyper}\n", AFTER_BUILD)
    unmet = conv.unmet_requirements()
    assert any("externaldocument" in u for u in unmet)


def test_a_commented_out_package_does_not_count_as_loaded(tree):
    tree("% \\usepackage{xr-hyper}\n% \\externaldocument{supplement}\n",
         AFTER_BUILD)
    assert conv.unmet_requirements()


def test_the_preamble_alone_does_not_clear_the_guard(tree):
    """The condition the two preamble lines cannot fix on their own."""
    tree(PREAMBLE, LOOP_BUILD)
    unmet = conv.unmet_requirements()
    assert len(unmet) == 1
    assert "inside its compile loop" in unmet[0]


def test_deleting_the_reference_check_is_not_an_escape_hatch(tree):
    """Removing the check would make the conversion pointless, not safe."""
    tree(PREAMBLE, LOOP_BUILD.replace(CHECK_BLOCK, ""))
    unmet = conv.unmet_requirements()
    assert any("no undefined-reference check" in u for u in unmet)


@pytest.mark.parametrize("paper, sh", [
    (PREAMBLE, None),                       # build.sh absent
    (None, AFTER_BUILD),                    # paper.tex absent
    (PREAMBLE, "#!/bin/sh\necho hello\n"),  # shape not recognised
])
def test_what_cannot_be_read_counts_as_unmet(tree, paper, sh):
    """Fail closed: "I could not tell" must not equal "it is safe"."""
    tree(paper, sh)
    assert conv.unmet_requirements()


def test_meeting_both_requirements_clears_the_guard(tree):
    """Without this the suite would pass on a guard that refuses always."""
    tree(PREAMBLE + "\\documentclass{article}\n", AFTER_BUILD)
    assert conv.unmet_requirements() == []
