#!/usr/bin/env python3
r"""Regenerate every derived file in ``report/generated/`` from ``results/``.

One command, in the one order that works::

    uv run --locked python scripts/regenerate_report.py           # regenerate
    uv run --locked python scripts/regenerate_report.py --check   # verify only

Why this script exists
----------------------
The stages listed below feed ``report/generated/``.  Deliberately no count
here: stages are being added several times an hour, and a number in prose is
wrong within minutes while reading as though somebody had checked it.  It has
already been wrong three times today.  Some of them write no LaTeX at
all: probes that write JSON into ``results/`` which a later stage turns
into macros, and one freshness check that writes nothing anywhere.  The
probes are stages because leaving them out is invisible -- the command
then rebuilds those macros from whatever the probe last left on disk, and
no check in the repository notices, which is exactly what happened until
``scripts/results_producer_audit.py`` went looking for the class.  Where a
producer is too slow to run every time, it is exempt there and guarded by
``scripts/check_derived_freshness.py`` instead, so the staleness stops the
build rather than reaching the page.
Five more generators write no LaTeX at
all unless given ``--tex-dir``, ``--tex`` or ``--emit-tex``; one writes none
unless also given ``--run``; and three read files that other generators write,
so running them in alphabetical order yields stale output with no error.  None
of that is discoverable from ``--help``.  A reviewer who cannot regenerate the tables cannot check the
paper, and a reviewer who regenerates them in the wrong order silently checks
the wrong numbers.  This script is the documented entry point that removes
every one of those traps.

``--check`` runs the whole pipeline inside a temporary copy of the repository
and compares the result against the committed files.  It does **not** write to
``report/generated/`` or to ``results/``, not even briefly: several people and
tools may be reading this tree, and a file that is wrong for even a few
seconds is a file somebody can build against.

What a regeneration touches outside ``report/generated/``
---------------------------------------------------------
Nine derived JSON files under ``results/``.  ``git status`` will list them
after a run; that is expected and not a sign that anything went wrong::

    results/summaries.json
    results/family_inference_audit.json
    results/avoidance_calibration.json
    results/crossed_auxiliary_v1/full/summary.json
    results/acquisition_scan.json
    results/transfer_slope.json
    results/generality_acquisition.json
    results/synthetic_separation.json
    results/covariance_structure.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Derived JSON written outside ``report/generated``.  Named so that a
#: reviewer seeing these in ``git status`` knows they are expected.
DIRTIED_BY_REGENERATION = (
    "results/summaries.json",
    "results/family_inference_audit.json",
    "results/avoidance_calibration.json",
    "results/crossed_auxiliary_v1/full/summary.json",
    "results/acquisition_scan.json",
    "results/transfer_slope.json",
    "results/pairwise_complete_audit.json",
    "results/generality_acquisition.json",
    "results/synthetic_separation.json",
    "results/covariance_structure.json",
    "results/auxiliary_count.json",
)


@dataclass(frozen=True)
class Stage:
    """One generator, with the flags it actually needs to emit LaTeX."""

    name: str
    argv: tuple[str, ...]
    #: Stages that must run first.
    requires: tuple[str, ...] = ()
    #: The file that creates the dependency, for the error message.
    why: str = ""
    #: The trap this stage would present if run by hand.
    note: str = ""


# The order below is load-bearing.  ``_validate_order`` enforces it, so a
# future edit that moves a stage above its dependency fails immediately
# instead of producing output that is quietly one revision stale.
STAGES: tuple[Stage, ...] = (
    # First, because it costs a handful of stat calls and because failing
    # here saves the rest of the run.  Not every producer under results/
    # can be a stage: scripts/covariance_sign_audit.py replays campaigns
    # and takes 25-35 minutes at the fidelity its artefact records, which
    # is too much to pay on every regeneration.  Exempting it alone would
    # permit the staleness this pipeline exists to prevent, so the
    # exemption is paired with this check: it compares modification times
    # and stops the build when a derived artefact is older than the cells
    # it was derived from, or when running its producer with no arguments
    # would rebuild it at a different fidelity.
    Stage("derived_freshness",
          ("scripts/check_derived_freshness.py",),
          note="compares mtimes and rebuilds nothing; the guard that makes "
               "an EXEMPT producer safe"),
    Stage("summaries",
          ("scripts/summaries.py", "--json", "results/summaries.json",
           "--tex-dir", "report/generated"),
          note="writes nothing without --tex-dir"),
    Stage("family_table",
          ("scripts/family_table.py", "--tex",
           "report/generated/table_families.tex"),
          note="writes nothing without --tex; also emits macros_families.tex"),
    Stage("decompose_design", ("scripts/decompose_design.py",)),
    Stage("decompose_gain", ("scripts/decompose_gain.py",)),
    Stage("panel_alpha_table", ("scripts/panel_alpha_table.py",)),
    Stage("avoidance_calibration",
          ("scripts/avoidance_calibration.py", "--run", "--iterate", "1",
           "--tex-dir", "report/generated"),
          # --iterate 1 is carried over from experiments/reproduce_numbers.sh,
          # which this script replaced.  On the published artefacts it is a
          # no-op: the achieved ratio is already inside --tol, so no secant
          # step is taken and the output is byte-identical without it.  It is
          # kept so that a future artefact set landing outside tolerance gets
          # the correction the experiments workflow always asked for, rather
          # than silently losing it in the move to one code path.
          note="--run is required with --tex-dir: only measured runs become "
               "macros. It reuses the committed results/avoidcal_cyp_*.json "
               "artefacts, so it costs about a second, not the two minutes "
               "per cell that a cold run would"),
    Stage("summarize_crossed_auxiliary",
          ("scripts/summarize_crossed_auxiliary.py", "--stage", "full",
           "--emit-tex"),
          note="writes nothing without --emit-tex"),
    Stage("make_crossed_figure",
          ("scripts/make_crossed_figure.py", "--stage", "full")),
    Stage("coupling_by_family",
          ("scripts/coupling_by_family.py", "--tex",
           "report/generated/macros_coupling.tex"),
          note="writes nothing without --tex"),
    # The two probe stages below write into results/, not into the
    # generated directory, which is why nothing caught their absence for so
    # long: tests/test_regenerate_report_stages.py triggers on a script
    # writing a .tex, and these write JSON that a later stage turns into
    # macros.  Without them the command rebuilt the underflow and log EI
    # macros from whatever the probes last left on disk, while every number
    # around them updated.  scripts/results_producer_audit.py now sweeps for
    # the whole class rather than these two instances.
    Stage("underflow_probes",
          ("scripts/run_underflow_probes.py",),
          note="runs the six ei_underflow_probe.py cells, each reproducing "
               "its stored campaign exactly. SLOW: tens of minutes for the "
               "set, scaling with pool size, not budget (cathepsin b37 ~6s "
               "on 167 compounds, cyp b111 ~5m46s on 335). Measured, not "
               "estimated"),
    Stage("acquisition_scan_table",
          ("scripts/acquisition_scan_table.py",),
          requires=("underflow_probes",),
          why="globs results/ei_underflow_*.json, which "
              "run_underflow_probes.py writes"),
    Stage("transfer_slope", ("scripts/transfer_slope.py",)),
    Stage("pairwise_complete_audit",
          ("scripts/pairwise_complete_audit.py", "--fetch"),
          requires=("transfer_slope",),
          why="reads results/transfer_slope.json to compare its own "
              "complete-case predictor against the published one",
          note="--fetch fills data/cache/bindingdb_rest/ and is a no-op once "
               "it is full, so this costs seconds on a warm tree and one "
               "72 MB pull on a clean clone. The partially observed "
               "measurements cannot come from the committed blocks: "
               "build_block drops every compound missing any of the four "
               "targets, which is the filter this stage audits"),
    Stage("logei_divergence",
          ("scripts/logei_divergence_audit.py",),
          note="re-runs only the campaigns whose stored traces differ "
               "between EI and log EI; seconds, not a sweep"),
    Stage("generality_acquisition_table",
          ("scripts/generality_acquisition_table.py",),
          requires=("logei_divergence",),
          why="reads results/logei_divergence.json, which "
              "logei_divergence_audit.py writes"),
    # No predecessors, and that is deliberate rather than an omission. It
    # reads results/generality/gen_*.json, which the 07_generality.sh sweep
    # writes, and experiments/07_generality.sh itself for the expected cell
    # list. It reads no other stage's output, not even the generality table
    # it sits beside: the two answer different questions off the same files,
    # so making one depend on the other would assert a coupling that is not
    # there. It is placed here because it is read in the same section.
    Stage("acquisition_gain_decomposition",
          ("scripts/acquisition_gain_decomposition.py",),
          note="splits the rule-induced change in the gain into its "
               "single-task and multitask terms; runs against whatever the "
               "sweep has landed and records which"),
    Stage("synthetic_separation",
          ("scripts/synthetic_separation.py", "--tex-dir", "report/generated"),
          note="writes nothing without --tex-dir"),
    # Reads the auxiliary-count sweep under results/ and nothing another
    # stage writes, so it has no predecessors. It needs --emit-tex: without
    # it the script still answers its pre-registered questions on stdout and
    # refreshes results/auxiliary_count.json, but writes no macros, and the
    # manuscript would be left with whatever was on disk.
    Stage("summarize_auxiliary_count",
          ("scripts/summarize_auxiliary_count.py", "--emit-tex"),
          note="writes nothing to report/generated without --emit-tex"),
    Stage("revision_controls_tables",
          ("scripts/revision_controls_tables.py",)),
    # Third instance of the probe-gap class, found by
    # scripts/results_producer_audit.py rather than by hand: the sign audit
    # writes results/covariance_sign_audit.json, which the table below
    # reads, and it was not a stage.  It is NOT staged, on measured cost:
    # its owner timed it at 25-35 minutes to replay at the fidelity its
    # artefact records.  It is exempted in the audit and guarded instead by
    # the freshness stage at the top of this list, which fails the build
    # when the artefact falls behind the cells it derives from.  That keeps
    # the invariant -- no generator reads a stale input -- without paying
    # half an hour on every regeneration.
    Stage("covariance_structure_table",
          ("scripts/covariance_structure_table.py",)),
    Stage("history_design_contrasts",
          ("scripts/history_design_contrasts.py",)),
    # This one is an auditor as well as a generator: it compares the
    # manuscript's hand-typed numbers against the artefacts, and exits
    # non-zero when they disagree.  To do that it reads the *whole* generated
    # macro set -- including \gain* from decompose_gain and \cross* from
    # summarize_crossed_auxiliary -- so it has to run after them, not near
    # the front where its alphabetical position would put it.  A failure
    # here means the manuscript is stale, not that regeneration broke.
    Stage("family_inference_audit",
          ("scripts/family_inference_audit.py",
           "--tex-dir", "report/generated"),
          requires=("summaries", "decompose_gain",
                    "summarize_crossed_auxiliary"),
          why="reads report/generated/macros.tex from summaries.py and "
              "audits the \\gain* and \\cross* macros that decompose_gain.py "
              "and summarize_crossed_auxiliary.py write",
          note="writes nothing without --tex-dir"),
    Stage("make_uniform_family_figure",
          ("scripts/make_uniform_family_figure.py",),
          requires=("family_inference_audit",),
          why="reads results/family_inference_audit.json, which "
              "family_inference_audit.py writes"),
    # Last, because it globs every report/generated/macros*.tex and checks
    # each family-level p against the floor its own exact test cannot go
    # below.  Run it earlier and it audits whatever macros happen to be on
    # disk, which is the stale-number failure it exists to catch.  It reads
    # its own output too, but takes no rows from it: deleting
    # macros_floorbound.tex and rerunning gives a byte-identical file, so
    # the self-reference does not make the pipeline order-dependent.
    Stage("floor_bound_audit",
          ("scripts/floor_bound_audit.py",),
          requires=("summaries", "acquisition_scan_table",
                    "summarize_crossed_auxiliary", "decompose_design",
                    "decompose_gain", "generality_acquisition_table",
                    "acquisition_gain_decomposition",
                    "history_design_contrasts", "transfer_slope",
                    "family_inference_audit"),
          why="audits every exact-test p-value in the generated layer, which "
              "ten of these files carry: macros.tex, macros_acqdecomp, "
              "macros_acquisition, macros_crossed, macros_decomp, "
              "macros_gaindecomp, macros_generality, macros_history_design, "
              "macros_permutation and macros_transferslope, so all of them "
              "must exist first. "
              "The list grew when the audit stopped pairing p-values with "
              "floors by name: the name rule was dropping four whole files "
              "in silence, so the stage depended on fewer generators than it "
              "actually read"),
)


def _validate_order() -> None:
    """Fail if any stage is listed before something it depends on."""
    seen: set[str] = set()
    for stage in STAGES:
        for need in stage.requires:
            if need not in seen:
                raise SystemExit(
                    f"stage order is wrong: {stage.name!r} requires "
                    f"{need!r}, which does not run before it ({stage.why})")
        seen.add(stage.name)


# --------------------------------------------------------------------------
# Structural checks on what the generators produced
# --------------------------------------------------------------------------

#: A generated macro of this project: camelCase, e.g. ``\avoidWFifty``.
#: LaTeX and package primitives used in the manuscript (``\section``,
#: ``\textbf``, ``\begin``) are lowercase words without internal capitals, so
#: this pattern separates "a number the pipeline owes the manuscript" from "a
#: command the class provides" without a hand-maintained whitelist.
PROJECT_MACRO = re.compile(r"^[a-z]+[A-Z][A-Za-z]*$")

#: camelCase commands that come from the document class or a package rather
#: than from this pipeline, and so are not the pipeline's to define.
#: ``\orcidID`` is llncs's, used on the author line of report/paper.tex.
CLASS_MACROS = frozenset({"orcidID"})
DEFINE = re.compile(r"\\(?:new|renew|provide)command\*?\s*\{?\\([A-Za-z]+)")
USE = re.compile(r"\\([A-Za-z]+)")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def defined_macros(gen: Path) -> dict[str, str]:
    """macro name -> the generated file that defines it."""
    out: dict[str, str] = {}
    for path in sorted(gen.glob("*.tex")):
        for name in DEFINE.findall(_read(path)):
            out[name] = path.name
    return out


def empty_macro_files(gen: Path) -> list[str]:
    r"""Generated ``macros*.tex`` that define nothing.

    Reported as a note, not a failure.  The first version of this check
    treated a macro file with no macros as always wrong, because that is how
    ``avoidance_calibration.py`` broke the build: it wrote three header
    comments, defined nothing, and exited 0, leaving every ``\avoid*``
    reference undefined.

    That rule was too strong.  ``covariance_structure_table.py`` writes a
    header-only file on purpose while its sweep is incomplete, on the
    argument that a partial family count would let the prose render a
    sentence that is locally accurate and wrong about the study, which no
    build step would catch, whereas a missing macro stops LaTeX by name.
    That is a deliberate fail-loud design, not a defect.

    The property worth enforcing is ``undefined_in_manuscript``: a macro the
    manuscript actually uses must be defined somewhere.  That catches the
    avoidance failure exactly, and lets a file be empty while nothing reads
    it yet.
    """
    return [p.name for p in sorted(gen.glob("macros*.tex"))
            if not DEFINE.search(_read(p))]


def undefined_in_manuscript(root: Path) -> list[str]:
    """Project-style macros the manuscript uses that nothing defines."""
    gen = root / "report" / "generated"
    known = set(defined_macros(gen))
    for tex in sorted((root / "report").glob("*.tex")):
        known.update(DEFINE.findall(_read(tex)))
    missing: set[str] = set()
    for name in ("paper.tex", "supplement.tex"):
        path = root / "report" / name
        if not path.exists():
            continue
        for used in USE.findall(_read(path)):
            if (used not in known and used not in CLASS_MACROS
                    and PROJECT_MACRO.match(used)):
                missing.add(used)
    return sorted(missing)


def verify(root: Path, *, label: str) -> int:
    """Structural checks.  Returns the number of problems found."""
    gen = root / "report" / "generated"
    problems = 0

    # A note, not a problem: see empty_macro_files for why an empty macro
    # file can be the right answer while nothing reads it yet.
    empty = empty_macro_files(gen)
    if empty:
        print(f"  [{label}] note, macro files that define nothing "
              "(fine while unused):")
        for name in empty:
            print(f"      {name}")
    else:
        print(f"  [{label}] every macros*.tex defines at least one macro")

    missing = undefined_in_manuscript(root)
    if missing:
        problems += len(missing)
        print(f"  [{label}] macros the manuscript uses but nothing defines:")
        for name in missing:
            print(f"      \\{name}")
    else:
        print(f"  [{label}] every project macro the manuscript uses "
              "is defined")

    return problems


# --------------------------------------------------------------------------
# Running the pipeline
# --------------------------------------------------------------------------

def run_pipeline(root: Path, *, quiet: bool, report: Path | None = None) -> None:
    """Run every stage in order, failing loudly on the first error.

    ``report`` names a JSON file to write the outcome to, on success and on
    failure alike. It exists so that another program can ask what happened
    without reading the progress lines above, which are written for people
    and change whenever the wording improves. A caller that scrapes those
    lines is reading an instrument pointed next to the measurement, which is
    how a green result gets taken from a check that was not looking.

    The file is written from a ``finally``, so a stage that fails still
    leaves a record naming it.
    """
    _validate_order()
    width = max(len(s.name) for s in STAGES)
    record: dict = {"root": str(root), "stages_total": len(STAGES),
                    "stages_completed": [], "failed_stage": None,
                    "failed_index": None, "completed_all": False}
    try:
        _run_stages(root, quiet=quiet, width=width, record=record)
        record["completed_all"] = True
    finally:
        if report is not None:
            report.write_text(json.dumps(record, indent=2) + "\n",
                              encoding="utf-8")


def _run_stages(root: Path, *, quiet: bool, width: int, record: dict) -> None:
    for i, stage in enumerate(STAGES, 1):
        argv = [sys.executable,
                *(str(root / a) if a.startswith("scripts/") else a
                  for a in stage.argv)]
        t0 = time.time()
        proc = subprocess.run(argv, cwd=root, capture_output=True, text=True)
        dt = time.time() - t0
        if not quiet:
            status = "ok" if proc.returncode == 0 else "FAILED"
            print(f"  {i:2d}/{len(STAGES)}  {stage.name:<{width}}  "
                  f"{status:>6}  {dt:5.1f}s")
        if proc.returncode != 0:
            record["failed_stage"] = stage.name
            record["failed_index"] = i
            print(f"\n{stage.name} failed (exit {proc.returncode}):",
                  file=sys.stderr)
            print(f"  command: {' '.join(argv)}", file=sys.stderr)
            for line in (proc.stdout + proc.stderr).strip().splitlines()[-25:]:
                print(f"  | {line}", file=sys.stderr)
            raise SystemExit(
                f"\nstopped at stage {i} of {len(STAGES)}; "
                "report/generated/ is incomplete and must not be committed")
        record["stages_completed"].append(stage.name)


def sandbox(root: Path, dst: Path) -> Path:
    """A throwaway copy of everything the generators read or write.

    ``--check`` runs here so that verifying never changes the real tree, not
    even for the moment between a bad write and its repair.
    """
    # Copy everything rather than a hand-listed subset.  An earlier version
    # listed the directories the generators were known to read and missed
    # ``experiments/``, so generality_acquisition_table.py could not find its
    # plan file and silently emitted "unknown" for three macros instead of
    # failing.  A check that quietly degrades is worse than no check, so the
    # rule here is to copy the tree and skip only what can never be an input.
    # Dot-entries (.git, .venv, .pytest_cache) are never pipeline inputs, and
    # some are locked by whatever tool owns them, so they are skipped by rule
    # rather than by name.
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    skip = {"node_modules"}
    for src in sorted(root.iterdir()):
        if src.name.startswith(".") or src.name in skip:
            continue
        if src.is_dir():
            shutil.copytree(src, dst / src.name, ignore=ignore)
        elif src.is_file():
            shutil.copy2(src, dst / src.name)
    # Start with no generated LaTeX, so --check also proves the pipeline can
    # bootstrap from a fresh clone rather than merely refresh what is there.
    for stale in (dst / "report" / "generated").glob("*.tex"):
        stale.unlink()
    return dst


def compare(real: Path, built: Path) -> int:
    """Diff the committed generated LaTeX against a freshly built copy."""
    names = sorted({p.name for p in real.glob("*.tex")}
                   | {p.name for p in built.glob("*.tex")})
    bad = 0
    for name in names:
        a, b = real / name, built / name
        if not a.exists():
            print(f"  MISSING from report/generated: {name} "
                  "(the pipeline produces it; it is not committed)")
            bad += 1
            continue
        if not b.exists():
            print(f"  ORPHAN in report/generated: {name} "
                  "(no stage produces it)")
            bad += 1
            continue
        have, want = _read(a).splitlines(), _read(b).splitlines()
        if have != want:
            bad += 1
            print(f"  STALE: {name}")
            diff = list(difflib.unified_diff(have, want, "committed",
                                             "rebuilt", lineterm="", n=0))
            for line in diff[:12]:
                print(f"      {line}")
            if len(diff) > 12:
                print(f"      ... {len(diff) - 12} more diff lines")
    if not bad:
        print(f"  all {len(names)} generated .tex files match a fresh rebuild")
    return bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true",
                   help="rebuild in a temporary copy and compare, without "
                        "writing to report/generated/ or results/")
    p.add_argument("--quiet", action="store_true", help="only report problems")
    p.add_argument("--report", type=Path, metavar="PATH",
                   help="write the run's outcome to PATH as JSON: which "
                        "stages completed, which one failed, whether all "
                        "of them ran. Written on failure too. Give an "
                        "absolute path with --check, because the temporary "
                        "copy is deleted before this returns")
    args = p.parse_args(argv)
    report = args.report.resolve() if args.report else None

    _validate_order()
    t0 = time.time()

    if args.check:
        print(f"checking {len(STAGES)} generators in a temporary copy "
              "(nothing in this tree is written)\n")
        tmp = Path(tempfile.mkdtemp(prefix="regen-check-"))
        try:
            work = sandbox(ROOT, tmp)
            run_pipeline(work, quiet=args.quiet, report=report)
            print("\nstructural checks")
            # Both trees: the rebuild proves the generators are sound, the
            # committed tree is what a build would actually use.  Checking
            # only the rebuild would report a hollowed-out committed file as
            # a vague "stale" rather than naming it as defining no macros.
            problems = verify(work, label="rebuilt")
            problems += verify(ROOT, label="committed")
            print("\ncomparison against the committed files")
            problems += compare(ROOT / "report" / "generated",
                                work / "report" / "generated")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{time.time() - t0:.0f}s")
        if problems:
            print(f"\n{problems} problem(s): report/generated/ does not match "
                  "a clean rebuild from results/.\n"
                  "Run this script without --check to regenerate it.")
            return 1
        print("\nreport/generated/ reproduces exactly from results/.")
        return 0

    print("regenerating report/generated/ from results/ "
          f"({len(STAGES)} generators)\n")
    run_pipeline(ROOT, quiet=args.quiet, report=report)
    print("\nstructural checks")
    problems = verify(ROOT, label="generated")
    print(f"\n{time.time() - t0:.0f}s")
    print("\nalso rewritten, as expected -- these will show in git status:")
    for name in DIRTIED_BY_REGENERATION:
        print(f"    {name}")
    if problems:
        print(f"\n{problems} problem(s) found; see above.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
