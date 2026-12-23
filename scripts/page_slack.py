"""Measure how much ordinary body text the main text can still absorb.

RECOMB allows 10 pages of main text excluding the bibliography. ``paper.tex``
reports its own count to the log, and ``report/build.sh`` fails the build when
that count exceeds the limit. What neither tells you is how much room is left,
and several people add prose to the same document without knowing what the
others have spent. The first sign of an overrun is then a failed build, by
which point the cuts are rushed.

This answers the question directly: append filler to the end of the main text,
binary search on how much of it fits, and report the largest amount that still
leaves the count at or under the limit.

    uv run --locked python scripts/page_slack.py
    uv run --locked python scripts/page_slack.py --json

One line means one line of body text at the document's own ``\\baselineskip``,
so the number reads as "this many more lines of prose".

**It measures, it never reclaims.** ``paper.tex`` carries an instruction not to
swap the LLNCS class or adjust layout to shorten the paper. Nothing here edits
the preamble, the class, the margins, or any generated file. The only edit is
filler appended to a throwaway copy.

**The live tree is never written to.** Everything happens in a copy of
``report/`` under the system temp directory, which is all a build needs,
because ``build.sh`` itself runs from that directory. There is no restore step
because there is nothing to restore, which is the one version of a restore
that cannot be skipped by an exception or an interrupt.

**The filler cannot reach a real build.** Every inserted block carries the
sentinel below, and this script refuses to run at all when the sentinel is
already present in the live ``paper.tex``, so a leak stops the next
measurement instead of hiding in the document.

Exit status is 0 when the document is within its limit, including when the
slack is zero. Zero slack is a document sitting exactly on a legal limit, not
a failure. Only exceeding the limit exits 1.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

SENTINEL = "PAGESLACKPROBE"

# The filler goes immediately before this, the last thing in the main text
# before the bibliography is flushed onto its own page.
ANCHOR = "% Flush main-text floats before the excluded bibliography."

# The count paper.tex writes to its own log.
COUNT = re.compile(r"^RECOMB main-text pages: (\d+)", re.MULTILINE)

PAGE_LIMIT = 10

# A paragraph holding a strut one line tall: exactly one line of body text,
# and breakable from its neighbours, so a block of them spills onto the next
# page the way real prose does. A single tall box would move all at once and
# report less slack than the document actually has.
LINE = r"\noindent\rule{0pt}{\baselineskip}\par"


def filler(lines: int) -> str:
    """A block of ``lines`` lines of body text, marked so it cannot hide."""
    if lines <= 0:
        return ""
    body = "\n".join([LINE] * lines)
    return (f"% {SENTINEL} begin: inserted by scripts/page_slack.py, "
            f"{lines} lines\n"
            "\\begingroup\\parskip=0pt\\relax\n"
            f"{body}\n"
            "\\endgroup\n"
            f"% {SENTINEL} end\n")


def guard_live_tree() -> None:
    """Refuse to measure if a previous probe leaked into the real paper."""
    text = (REPORT / "paper.tex").read_text(encoding="utf-8")
    if SENTINEL in text:
        raise SystemExit(
            f"report/paper.tex already contains {SENTINEL}. A probe has "
            "leaked into the real document. Remove it before measuring; the "
            "number would be wrong and the submission would carry filler.")
    if text.count(ANCHOR) != 1:
        raise SystemExit(
            f"expected exactly one {ANCHOR!r} in report/paper.tex, found "
            f"{text.count(ANCHOR)}. The main text no longer ends where this "
            "script inserts, so the measurement would not mean what it says.")


def latex(name: str, cwd: Path) -> subprocess.CompletedProcess:
    argv = ([name, "-interaction=nonstopmode", "-halt-on-error", "paper"]
            if name == "pdflatex" else [name, "paper"])
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True)


def main_pages(work: Path) -> int:
    """Compile twice and read the count the document reports about itself.

    Twice because the count is a difference of two page references, and a
    single pass resolves them from the previous run's aux file.
    """
    for _ in range(2):
        proc = latex("pdflatex", work)
        if proc.returncode != 0:
            tail = (proc.stdout or "").strip().splitlines()[-12:]
            raise SystemExit("pdflatex failed:\n  " + "\n  ".join(tail))
    log = (work / "paper.log").read_text(encoding="utf-8", errors="replace")
    found = COUNT.findall(log)
    if not found:
        raise SystemExit(
            "paper.log has no 'RECOMB main-text pages:' line, so the main "
            "text did not report its own length and there is nothing to "
            "measure against.")
    return int(found[-1])


def probe(work: Path, source: str, lines: int) -> int:
    (work / "paper.tex").write_text(
        source.replace(ANCHOR, filler(lines) + ANCHOR, 1), encoding="utf-8")
    return main_pages(work)


def measure(limit: int = PAGE_LIMIT, cap: int = 512,
            verbose: bool = False) -> dict:
    guard_live_tree()
    for tool in ("pdflatex", "bibtex"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is not on PATH; a LaTeX distribution is "
                             "needed to measure the page budget")

    tmp = Path(tempfile.mkdtemp(prefix="page-slack-"))
    try:
        work = tmp / "report"
        shutil.copytree(REPORT, work)
        source = (work / "paper.tex").read_text(encoding="utf-8")

        # One full sequence first, so the bibliography and every page
        # reference are settled before anything is appended. Measuring
        # against a half-resolved document reports the aux file's age.
        latex("pdflatex", work)
        latex("bibtex", work)
        base = probe(work, source, 0)
        if verbose:
            print(f"  baseline: {base} pages", flush=True)

        if base > limit:
            return {"pages": base, "limit": limit, "slack_lines": None,
                    "over_by_pages": base - limit, "within_limit": False}

        # Grow until it breaks, so the search has a measured upper bound
        # rather than an assumed one, then bisect between the two.
        lo, hi = 0, 1
        while hi <= cap and probe(work, source, hi) <= limit:
            if verbose:
                print(f"  {hi} lines still fits", flush=True)
            lo, hi = hi, hi * 2
        if hi > cap:
            return {"pages": base, "limit": limit, "slack_lines": lo,
                    "at_least": True, "within_limit": True}
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if probe(work, source, mid) <= limit:
                lo = mid
            else:
                hi = mid
            if verbose:
                print(f"  bracket: {lo} fits, {hi} does not", flush=True)
        return {"pages": base, "limit": limit, "slack_lines": lo,
                "at_least": False, "within_limit": True}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def describe(r: dict) -> str:
    """The one line the rehearsal prints, in the shape build.sh already uses."""
    if not r["within_limit"]:
        return (f"main text {r['pages']} pages (limit {r['limit']}, "
                f"OVER by {r['over_by_pages']})")
    state = "within limit" if r["slack_lines"] else "at limit"
    about = ">=" if r.get("at_least") else ""
    return (f"main text {r['pages']} pages (limit {r['limit']}, {state}), "
            f"slack {about}{r['slack_lines']} lines")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=PAGE_LIMIT,
                   help="main-text page limit (default: %(default)s)")
    p.add_argument("--cap", type=int, default=512,
                   help="stop growing the probe here (default: %(default)s)")
    p.add_argument("--json", action="store_true",
                   help="machine-readable result on stdout")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show each probe as the search narrows")
    args = p.parse_args(argv)

    r = measure(args.limit, args.cap, args.verbose)
    print(json.dumps(r, indent=2) if args.json else describe(r))
    return 0 if r["within_limit"] else 1


if __name__ == "__main__":
    sys.exit(main())
