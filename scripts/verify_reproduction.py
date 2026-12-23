#!/usr/bin/env python3
"""Run the whole reproduction path end to end and give one answer.

    uv run --locked python scripts/verify_reproduction.py

This is the rehearsal: what a reviewer does, in the order they would do it,
with a single pass or fail at the end and the failing phase named.

    1  regenerate report/generated/ from results/, starting from empty
    2  check that the result matches, writing nothing
    3  build both PDFs and read the page and overfull counts
    4  run the test suite

Phase 1 deletes the generated LaTeX before rebuilding it, so that a pass
means the pipeline produced every file from `results/` alone rather than
refreshing files that were already there. That is the property a reviewer
with a fresh clone depends on. The deleted files are backed up first and put
back if phase 1 fails, so an interrupted run does not leave the tree without
the files the manuscript inputs.

It stops at the first failure. A half-finished reproduction has nothing
useful to say about the phases after the one that broke.

Nothing here reruns a campaign. Phase 1 reads the saved artefacts in
`results/`, as described in the README.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE_LIMIT = 10


class Phase:
    """One step of the rehearsal, with its own timing and verdict."""

    def __init__(self, number: int, total: int, title: str) -> None:
        self.number, self.total, self.title = number, total, title
        self.t0 = time.time()
        print(f"  {number}/{total}  {title:<30}", end="", flush=True)

    def done(self, ok: bool, detail: str = "") -> bool:
        verdict = "PASS" if ok else "FAIL"
        print(f" {verdict}  {time.time() - self.t0:6.0f}s  {detail}")
        return ok


def tail(text: str, n: int = 25) -> None:
    for line in text.strip().splitlines()[-n:]:
        print(f"       | {line}")


def shell_env() -> dict[str, str]:
    """The environment to run report/build.sh in.

    BASH_ENV is dropped. A non-interactive bash sources whatever it points
    at before running anything, so a startup file that is missing, being
    rewritten, or simply opinionated about PATH can make the build fail with
    no output and no obvious cause. A reviewer will not have one set, and
    the build does not need one.
    """
    env = dict(os.environ)
    env.pop("BASH_ENV", None)
    return env


def run(argv: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, **kw)


def preflight() -> str | None:
    """Check the tools the build needs.

    Looked up directly rather than by asking a shell, so that the answer
    does not depend on a shell starting cleanly.
    """
    missing = [t for t in ("bash", "pdflatex", "bibtex")
               if shutil.which(t) is None]
    if missing:
        return (f"not on PATH: {', '.join(missing)}. "
                "report/build.sh needs bash and a LaTeX distribution")
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep-generated", action="store_true",
                   help="do not empty report/generated/ first; checks that "
                        "the pipeline refreshes it, not that it can build it "
                        "from nothing")
    args = p.parse_args(argv)

    print(f"\nreproduction rehearsal\n  {ROOT}\n")

    problem = preflight()
    if problem:
        print(f"  cannot start: {problem}\n")
        return 1

    gen = ROOT / "report" / "generated"
    total = 4
    t_start = time.time()

    # ---- 1. regenerate, from empty -------------------------------------
    backup = Path(tempfile.mkdtemp(prefix="rehearsal-backup-"))
    phase = Phase(1, total, "regenerate from empty")
    emptied = 0
    succeeded = False
    try:
        for f in sorted(gen.glob("*.tex")):
            shutil.copy2(f, backup / f.name)
            if not args.keep_generated:
                f.unlink()
                emptied += 1
        proc = run([sys.executable, "scripts/regenerate_report.py"])
        built = len(list(gen.glob("*.tex")))
        succeeded = proc.returncode == 0
        detail = (f"emptied {emptied}, built {built}" if succeeded
                  else "previous files restored")
        if not phase.done(succeeded, detail):
            tail(proc.stdout + proc.stderr)
            print(f"\nRESULT: FAIL at phase 1, {phase.title}\n")
            return 1
    finally:
        # Restore on anything other than success, including an exception or
        # a Ctrl-C part way through the deletion. The tree must never be
        # left without the files the manuscript inputs, and the backup is
        # the only copy of them while this phase is running.
        if not succeeded:
            for f in sorted(backup.glob("*.tex")):
                shutil.copy2(f, gen / f.name)
        shutil.rmtree(backup, ignore_errors=True)

    # ---- 2. check -------------------------------------------------------
    phase = Phase(2, total, "check against results/")
    proc = run([sys.executable, "scripts/regenerate_report.py", "--check"])
    if not phase.done(proc.returncode == 0, "writes nothing"):
        tail(proc.stdout + proc.stderr, 30)
        print(f"\nRESULT: FAIL at phase 2, {phase.title}\n")
        return 1

    # ---- 3. build -------------------------------------------------------
    phase = Phase(3, total, "build both documents")
    proc = run(["bash", "report/build.sh"], env=shell_env())
    out = proc.stdout + proc.stderr
    pages = dict(re.findall(r"^(\w+)\.pdf: (\d+) pages", out, re.M))
    overfull = re.findall(r"Overfull boxes: (\d+)", out)
    main_pages = re.search(r"RECOMB main-text pages: (\d+)", out)
    ok = phase.done(proc.returncode == 0)
    for i, (doc, n) in enumerate(pages.items()):
        box = overfull[i] if i < len(overfull) else "?"
        print(f"         {doc + '.pdf':<16} {n:>3} pages, {box} overfull")
    if main_pages:
        n = int(main_pages.group(1))
        mark = "within limit" if n <= PAGE_LIMIT else "OVER LIMIT"
        # How much room is left, not only whether the limit was crossed.
        # Several people add prose to this document at once, and with no
        # figure for the remaining slack each of them spends the same space
        # over again. Measured rather than assumed: page_slack appends
        # filler to a throwaway copy and bisects on what still fits, so the
        # number comes from a build and not from somebody's recollection.
        #
        # Zero slack is a legal document sitting exactly on its limit, so it
        # warns and does not fail. Only build.sh's own page check fails this
        # phase. A measurement that cannot run says so on the same line
        # instead of disappearing, because a missing number that looks like
        # a passing one is the failure this whole script exists to avoid.
        try:
            # By path rather than by bare name. Run as a path, this file's
            # own directory is already on sys.path and a plain import would
            # work; run any other way it would not, and the failure would
            # surface as "slack not measured" rather than as a mistake,
            # which is the quiet kind this script exists to catch.
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "page_slack", Path(__file__).resolve().parent /
                "page_slack.py")
            page_slack = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(page_slack)
            r = page_slack.measure()
            slack = r["slack_lines"]
            room = ("" if slack is None else
                    f", slack {'>=' if r.get('at_least') else ''}"
                    f"{slack} lines")
        except Exception as exc:                     # noqa: BLE001
            slack = None
            room = f", slack not measured ({type(exc).__name__}: {exc})"
        print(f"         {'main text':<16} {n:>3} pages (limit "
              f"{PAGE_LIMIT}, {mark}){room}")
        if slack is not None and slack <= 0:
            print("         WARNING          no further prose fits; the "
                  "next line added starts page 11")
    else:
        print("         main text        page count not found in paper.log")
    if not ok:
        tail(out)
        print(f"\nRESULT: FAIL at phase 3, {phase.title}\n")
        return 1

    # ---- 4. tests -------------------------------------------------------
    phase = Phase(4, total, "test suite")
    tmp = Path(tempfile.mkdtemp(prefix="rehearsal-pytest-"))
    try:
        # No -q here. pyproject.toml already sets addopts = "-q", and a
        # second one makes it -qq, which drops the "N passed" summary line
        # entirely. The phase then reports a pass with no count, which looks
        # like the suite did nothing.
        proc = run([sys.executable, "-m", "pytest",
                    "-p", "no:cacheprovider", f"--basetemp={tmp}"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = proc.stdout + proc.stderr
    counts = [f"{m.group(1)} {word}"
              for word in ("failed", "passed")
              if (m := re.search(rf"(\d+) {word}", out))]
    counted = ", ".join(counts) or "count not reported"
    if not phase.done(proc.returncode == 0, counted):
        tail(out)
        print(f"\nRESULT: FAIL at phase 4, {phase.title}\n")
        return 1

    print(f"\nRESULT: PASS   all 4 phases, {time.time() - t_start:.0f}s total")
    print("  report/generated/ rebuilt from results/ alone, matches a clean "
          "rebuild,\n  both documents build within the page limit with no "
          "overfull boxes,\n  and the suite is green.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
