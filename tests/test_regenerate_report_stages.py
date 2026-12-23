"""The orchestrator's stage list has to stay complete on its own.

``scripts/regenerate_report.py`` is the one documented way to rebuild
``report/generated/`` from ``results/``. It is only worth that billing while
its STAGES list names every generator. A missing stage does not announce
itself: the orchestrator exits 0, the build succeeds, the suite stays green,
and the file that nobody regenerated simply keeps whatever value it had when
someone last ran its script by hand. That is how
``experiments/reproduce_numbers.sh`` came to run 9 of 15 generators while the
README claimed it rebuilt every number.

Generators arrive often during a revision. Six appeared in one afternoon.
Relying on whoever notices is the same vigilance that let the shell script
rot, so the list is checked here instead.

Two directions, because neither alone is enough.

``test_every_generator_is_a_stage`` catches a generator the moment the script
exists, before it has written anything. ``test_every_generated_file_has_a
_stage`` catches output whose producer was renamed, moved, or never added.
A script can exist without output, and output can outlive its script, so
both run.

If one fails, the fix is normally a line in STAGES. If the script genuinely
should not be orchestrated, add it to EXEMPT with the reason, so the next
reader sees a decision rather than an oversight.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
GENERATED = ROOT / "report" / "generated"
ORCHESTRATOR = SCRIPTS / "regenerate_report.py"

#: Scripts that name ``report/generated`` but must not be stages.
EXEMPT = {
    "regenerate_report.py": "the orchestrator itself",
    "verify_reproduction.py": "the rehearsal harness; runs the orchestrator",
    "build_evidence.py": "packages the evidence tree; runs other scripts",
    "regenerate_tables.py": "a checker; recomputes and compares, writes no "
                            ".tex",
    "experiment_inventory.py": "writes only where --tex points, which "
                               "defaults to nothing and is never aimed at "
                               "report/generated",
    "page_slack.py": "measures the remaining main-text page budget by "
                     "building a throwaway copy of report/; writes nothing "
                     "anywhere in this tree, generated or otherwise",
}

#: A script whose output lands in report/generated says so in its source,
#: either as a path constant or in the help for the flag that puts it there.
MENTIONS_GENERATED = re.compile(r'"generated"|report/generated')


def staged_scripts() -> set[str]:
    src = ORCHESTRATOR.read_text(encoding="utf-8")
    return set(re.findall(r'"scripts/([A-Za-z0-9_]+)\.py"', src))


def test_orchestrator_exists() -> None:
    assert ORCHESTRATOR.is_file(), (
        "scripts/regenerate_report.py is the documented entry point in "
        "README.md and is invoked by experiments/reproduce_numbers.sh")


def test_every_generator_is_a_stage() -> None:
    """A script that writes into report/generated must be orchestrated."""
    staged = staged_scripts()
    missing = []
    for path in sorted(SCRIPTS.glob("*.py")):
        if path.name in EXEMPT:
            continue
        if not MENTIONS_GENERATED.search(
                path.read_text(encoding="utf-8", errors="replace")):
            continue
        if path.stem not in staged:
            missing.append(path.name)

    assert not missing, (
        "these scripts write into report/generated but are not stages of "
        "scripts/regenerate_report.py, so the documented regeneration "
        "command silently skips them:\n  "
        + "\n  ".join(missing)
        + "\n\nAdd each to STAGES, or to EXEMPT in this test with the "
          "reason it should not be orchestrated.")


def test_every_generated_file_has_a_stage() -> None:
    """Every generated .tex must come from a script the orchestrator runs."""
    if not GENERATED.is_dir():
        pytest.skip("report/generated is absent")
    staged = staged_scripts()
    sources = {name: (SCRIPTS / f"{name}.py").read_text(
        encoding="utf-8", errors="replace")
        for name in sorted(staged) if (SCRIPTS / f"{name}.py").is_file()}
    argv = ORCHESTRATOR.read_text(encoding="utf-8")

    orphans = []
    for path in sorted(GENERATED.glob("*.tex")):
        named_by_script = any(path.name in src for src in sources.values())
        # Some generators take their output path as an argument, so the
        # filename lives in STAGES rather than in the script.
        if not named_by_script and path.name not in argv:
            orphans.append(path.name)

    assert not orphans, (
        "these files are in report/generated but no stage of "
        "scripts/regenerate_report.py produces them, so a reviewer "
        "regenerating from results/ cannot reproduce them:\n  "
        + "\n  ".join(orphans)
        + "\n\nAdd the producing script to STAGES, or remove the files if "
          "they are stale.")
