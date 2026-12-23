"""Turn the hand-typed ``Supplement~SX.Y`` numbers into ``\\ref`` commands.

The main text cites supplement sections by typing their numbers as plain
text. LaTeX never resolves those, so ``report/build.sh``'s undefined-reference
grep cannot see them: reorder a supplement section and every literal silently
denotes something else while still typesetting perfectly.

This converts them once. Afterwards the numbers are produced by LaTeX from
labels, a moved section updates every citation, and a deleted label fails the
build loudly instead of printing a wrong number.

NOT APPLIED, AND NOT SAFE TO APPLY ON ITS OWN
---------------------------------------------
As of 2026-12-22 this has never been run with ``--apply``, and running it
alone breaks the build. The following was measured on a throwaway copy of the
tree, not reasoned about.

``paper.tex`` and ``supplement.tex`` are separate documents, each with its own
``\\documentclass``, compiled independently by ``report/build.sh``. A
``\\ref`` does not cross between two separately compiled documents.
Converting on its own turns 28 working literals into 28 undefined references,
and ``build.sh`` exits 1.

Two further changes are required, both in files this script does not own:

  1. ``paper.tex`` must load ``xr-hyper`` and declare
     ``\\externaldocument{supplement}``. That resolves 23 of the 28.

  2. ``report/build.sh`` must compile the supplement before it checks the
     paper's references. Today it compiles a document and checks that same
     document's references inside one loop iteration, then exits on the
     paper's failure, so the supplement is never built and
     ``supplement.aux`` never learns the two labels this script adds to
     ``revision_controls.tex``. The remaining 5 references cannot clear on
     any number of reruns. The build does not converge on its own.

With both in place, and the supplement compiled once before the first full
run, the result is clean: 0 undefined references, 0 overfull boxes, main text
10 of 10 pages.

Retired rather than applied on 2026-12-22. The hazard described above is
already covered by the cross-reference audit over these same 28 sites, which
reports 0 mismatches and survives a supplement reorder with a rebuilt table
of contents. Converting would swap one working check for another at the cost
of three coupled changes to the build path a reviewer runs. Do not run
``--apply`` unless changes 1 and 2 land together with it.

Nothing is written without ``--apply``. The default reports what would change.

    python scripts/convert_supplement_refs.py             # dry run
    python scripts/convert_supplement_refs.py --apply
    bash report/build.sh                                  # rebuild once
    python scripts/convert_supplement_refs.py --snapshot after.json

Rendering must not change. ``--snapshot`` records what the built PDF actually
prints at every citation, so a snapshot taken before the conversion and one
taken after can be compared character by character rather than argued about.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
PAPER = REPORT / "paper.tex"
BUILD = REPORT / "build.sh"
AUX = REPORT / "supplement.aux"
TOC = REPORT / "supplement.toc"

#: ``%`` begins a comment unless it is escaped. Used so a requirement that
#: somebody commented out does not read as satisfied.
_TEX_COMMENT = re.compile(r"(?<!\\)%.*")

#: the citation as it is typed today. The number is matched as a whole token:
#: ``Supplement~S2`` is a prefix of ``Supplement~S2.1``, so replacing the
#: shorter one first would turn the longer into ``\ref{...}.1``.
#: ``(?!\.?\d)`` rejects a longer number, not a full stop: written
#: ``(?![\d.])`` it also refused a citation that ends a sentence, and
#: "Supplement~S1.3." was silently left unconverted.
CITE = re.compile(r"Supplement~(S\d+(?:\.\d+)?)(?!\.?\d)")

#: ``\newlabel`` as the supplement's .aux records it, restricted to anchors on
#: a section or subsection so that a label on a figure or table is not mistaken
#: for one on the section that contains it.
NEWLABEL = re.compile(r"\\newlabel\{([^}]+)\}\{\{(S[\d.]+)\}\{(\d+)\}"
                      r"\{([^}]*)\}\{([^}]*)\}")

TOCLINE = re.compile(r"\\contentsline \{(section|subsection)\}"
                     r"\{\\numberline \{(S[\d.]+)\}(.*?)\}\{(\d+)\}")

#: sections that are cited but carry no label yet. The label is added beside
#: the sectioning command, which is found by its current title rather than by
#: line number so that the two documents may be edited in the meantime.
NEW_LABELS = {
    "S8": "app:controls",
    "S8.5": "app:slope-limits",
}

SECTION_CMD = {"section": "section", "subsection": "subsection"}


def toc_titles() -> dict:
    """number -> (kind, title), from the built table of contents."""
    if not TOC.is_file():
        return {}
    return {n: (k, t) for k, n, t, _ in
            TOCLINE.findall(TOC.read_text(encoding="utf-8"))}


def existing_labels() -> dict:
    """number -> label, for sections the supplement already labels."""
    out: dict = {}
    if not AUX.is_file():
        return out
    for name, num, _page, _title, anchor in NEWLABEL.findall(
            AUX.read_text(encoding="utf-8")):
        if anchor.startswith(("section.", "subsection.")):
            out.setdefault(num, name)
    return out


def find_section(title: str, kind: str):
    """The file and sectioning command declaring ``title``, or None."""
    needle = "\\" + SECTION_CMD[kind] + "{" + title + "}"
    for tex in sorted(REPORT.glob("*.tex")):
        text = tex.read_text(encoding="utf-8")
        if needle in text:
            return tex, needle
    return None, None


def plan() -> dict:
    """Everything the conversion would do, without doing any of it."""
    titles = toc_titles()
    labels = existing_labels()
    text = PAPER.read_text(encoding="utf-8")
    cited = {}
    for m in CITE.finditer(text):
        cited.setdefault(m.group(1), 0)
        cited[m.group(1)] += 1

    out = {"sites": sum(cited.values()), "numbers": {}, "add_labels": [],
           "problems": []}
    if not titles:
        out["problems"].append(
            "no supplement.toc: rebuild the supplement before converting, so "
            "the section each number denotes can be read from the build")
    for num in sorted(cited, key=lambda x: [int(p) for p in x[1:].split(".")]):
        label = labels.get(num) or NEW_LABELS.get(num)
        kind, title = titles.get(num, (None, None))
        entry = {"times": cited[num], "label": label, "title": title,
                 "new": num in NEW_LABELS and num not in labels}
        out["numbers"][num] = entry
        if label is None:
            out["problems"].append(
                f"Supplement~{num} is cited {cited[num]}x but no label exists "
                "for it and none is listed in NEW_LABELS")
            continue
        if entry["new"]:
            if title is None:
                out["problems"].append(
                    f"Supplement~{num} needs a new label but the table of "
                    "contents does not say what section it is")
                continue
            tex, needle = find_section(title, kind)
            if tex is None:
                out["problems"].append(
                    f"cannot find \\{kind}{{{title}}} in report/*.tex to "
                    f"attach \\label{{{label}}} to")
                continue
            entry["file"] = tex.name
            out["add_labels"].append((tex, needle, label, num))
    return out


def unmet_requirements() -> list[str]:
    """The two conditions without which ``--apply`` breaks the build.

    The docstring above describes them, and a docstring does not stop the
    person this guards against: somebody running ``--apply`` in six months
    because its tests pass has read the usage block at most. The hazard is
    made unreachable here rather than described there.

    Each check fails closed. A file that cannot be read or parsed counts as
    unmet, because "I could not tell" and "it is safe" must not produce the
    same answer in a guard.
    """
    unmet = []

    try:
        tex = "\n".join(_TEX_COMMENT.sub("", l)
                        for l in PAPER.read_text(encoding="utf-8").split("\n"))
    except OSError as e:
        return [f"paper.tex could not be read ({e}), so neither requirement "
                "could be confirmed"]

    # \ref does not cross between two separately compiled documents. Without
    # the package the conversion turns 28 working literals into 28 undefined
    # references; with the package but no declaration it resolves nothing,
    # so both halves are required and are reported separately.
    if not re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bxr-hyper\b[^}]*\}",
                     tex):
        unmet.append("paper.tex does not load xr-hyper. Without it a \\ref "
                     "into supplement.tex cannot resolve at all")
    if not re.search(r"\\externaldocument(?:\[[^\]]*\])?\{\s*supplement\s*\}",
                     tex):
        unmet.append("paper.tex does not declare "
                     "\\externaldocument{supplement}. Loading xr-hyper "
                     "without it leaves the supplement's labels unknown")

    # The condition the preamble line alone does not fix: build.sh checks a
    # document's references in the same loop iteration that compiles it, so
    # it exits on the paper before the supplement is built and
    # supplement.aux never learns the labels this script adds. Those
    # references cannot clear on any rerun.
    try:
        lines = BUILD.read_text(encoding="utf-8").split("\n")
    except OSError as e:
        unmet.append(f"report/build.sh could not be read ({e}), so its "
                     "reference-check ordering could not be confirmed")
        return unmet

    start = next((i for i, l in enumerate(lines)
                  if re.search(r"^\s*for\s+\w+\s+in\b.*\bdo\s*$", l)), None)
    check = next((i for i, l in enumerate(lines)
                  if "grep" in l and "undefined" in l), None)
    if check is None:
        # Not merely unreadable. The conversion's whole purpose is that
        # LaTeX, and then build.sh, can see a reference the typed literals
        # hid. Converting into a build that checks nothing would replace
        # literals nobody checks with references nobody checks.
        unmet.append("report/build.sh has no undefined-reference check. "
                     "Converting would trade literals LaTeX cannot verify "
                     "for references nothing verifies, which is strictly "
                     "worse than leaving them typed")
        return unmet
    if start is None:
        unmet.append("report/build.sh no longer has the compile loop this "
                     "guard knows how to read, so the ordering of its "
                     "reference check could not be confirmed; check it by "
                     "hand before applying")
        return unmet

    depth, end = 1, None
    for i in range(start + 1, len(lines)):
        body = lines[i].split("#", 1)[0]
        if re.search(r"(^|;)\s*do\s*$", body):
            depth += 1
        if re.match(r"^\s*done\b", body):
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        unmet.append("report/build.sh has an unterminated compile loop as "
                     "this guard reads it, so its ordering could not be "
                     "confirmed")
    elif start < check < end:
        unmet.append(
            f"report/build.sh checks references inside its compile loop "
            f"(loop opens line {start + 1}, check at line {check + 1}, loop "
            f"closes line {end + 1}). It exits on the paper's failure before "
            "the supplement is compiled, so supplement.aux never learns the "
            "labels this script adds and those references can never clear")
    return unmet


def refuse(unmet: list[str]) -> int:
    print("REFUSING TO APPLY. Converting alone breaks report/build.sh, and "
          "these requirements are not met:\n")
    for u in unmet:
        print(f"  ! {u}")
    print("\nBoth of the following must land together with the conversion:")
    print("  1. paper.tex loads xr-hyper and declares "
          "\\externaldocument{supplement}")
    print("  2. report/build.sh compiles the supplement before it checks the "
          "paper's references")
    print("\nThe measured consequences of applying without them are in this "
          "script's module docstring. The conversion was retired on "
          "2026-12-22 because the cross-reference audit in "
          "scripts/family_inference_audit.py already covers these sites; "
          "re-read that before deciding to revive it.")
    return 2


def apply(p: dict) -> int:
    """Add the missing labels, then rewrite every citation in paper.tex."""
    if p["problems"]:
        print("refusing to apply:")
        for q in p["problems"]:
            print(f"  ! {q}")
        return 1

    for tex, needle, label, num in p["add_labels"]:
        text = tex.read_text(encoding="utf-8")
        if f"\\label{{{label}}}" in text:
            print(f"  {tex.name}: \\label{{{label}}} already present")
            continue
        assert text.count(needle) == 1, f"{tex.name}: {needle} is not unique"
        tex.write_text(text.replace(needle, needle + "\n\\label{" + label + "}",
                                    1), encoding="utf-8")
        print(f"  {tex.name}: added \\label{{{label}}} for {num}")

    table = {n: e["label"] for n, e in p["numbers"].items()}
    text = PAPER.read_text(encoding="utf-8")
    changed = [0]

    def swap(m):
        changed[0] += 1
        return "Supplement~\\ref{" + table[m.group(1)] + "}"

    PAPER.write_text(CITE.sub(swap, text), encoding="utf-8")
    print(f"  paper.tex: {changed[0]} citations now resolve through \\ref")
    print("\nrebuild the documents, then compare a --snapshot taken now with "
          "the one taken before this ran")
    return 0


def snapshot(path: Path) -> int:
    """What the built PDF actually prints at every citation."""
    pdf = REPORT / "paper.pdf"
    if not pdf.is_file():
        print(f"no {pdf}; build the paper first")
        return 1
    try:
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"pdftotext failed ({exc}); cannot read the rendered page")
        return 1
    found = re.findall(r"Supplement\s+(S\d+(?:\.\d+)?)", txt)
    tally: dict = {}
    for n in found:
        tally[n] = tally.get(n, 0) + 1
    path.write_text(json.dumps(
        {"pdf": pdf.name, "rendered": len(found), "by_number": tally,
         "sequence": found}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(found)} rendered citations over {len(tally)} numbers "
          f"-> {path}")
    return 0


def compare(before: Path, after: Path) -> int:
    a = json.loads(before.read_text(encoding="utf-8"))
    b = json.loads(after.read_text(encoding="utf-8"))
    if a["sequence"] == b["sequence"]:
        print(f"IDENTICAL: {a['rendered']} citations render the same numbers "
              "in the same order, before and after")
        return 0
    print("RENDERING CHANGED:")
    for i, (x, y) in enumerate(zip(a["sequence"], b["sequence"])):
        if x != y:
            print(f"  site {i + 1}: was {x}, now {y}")
    if len(a["sequence"]) != len(b["sequence"]):
        print(f"  count: was {len(a['sequence'])}, now {len(b['sequence'])}")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="write the changes (default: report only)")
    ap.add_argument("--snapshot", type=Path,
                    help="record what report/paper.pdf renders at every "
                         "citation, for a before/after comparison")
    ap.add_argument("--compare", type=Path, nargs=2,
                    metavar=("BEFORE", "AFTER"),
                    help="compare two snapshots character by character")
    args = ap.parse_args(argv)

    if args.compare:
        return compare(*args.compare)
    if args.snapshot:
        return snapshot(args.snapshot)

    p = plan()
    print(f"{p['sites']} citation sites in paper.tex, "
          f"{len(p['numbers'])} distinct numbers\n")
    print("number  times  label                      section")
    for num, e in p["numbers"].items():
        mark = "+" if e["new"] else " "
        print(f" {mark}{num:6s} {e['times']:>4}   "
              f"{(e['label'] or '*** NONE ***'):26s} {(e['title'] or '?')[:44]}")
    if p["add_labels"]:
        print("\nlabels to add:")
        for tex, needle, label, num in p["add_labels"]:
            print(f"  {tex.name}: \\label{{{label}}} beside {needle[:60]}")
    if p["problems"]:
        print("\nproblems:")
        for q in p["problems"]:
            print(f"  ! {q}")
    unmet = unmet_requirements()
    if args.apply:
        print()
        # Checked here rather than inside apply() so that no future caller of
        # apply() can reach the rewrite without passing the guard first.
        if unmet:
            return refuse(unmet)
        return apply(p)
    print("\n(dry run; nothing written. --apply to convert)")
    if unmet:
        print(f"--apply would refuse: {len(unmet)} unmet requirement(s)")
        for u in unmet:
            print(f"  ! {u}")
    return 1 if p["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
