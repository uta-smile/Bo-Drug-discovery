"""Regenerate every number in the paper's main tables, from stored artefacts.

    python scripts/regenerate_tables.py
    python scripts/regenerate_tables.py --json results/tables.json
    python scripts/regenerate_tables.py --check report/paper.tex

Nothing is re-run: this reads ``results/`` and recomputes. Its purpose is that
the manuscript's numbers stop being transcribed by hand. Two rounds of review
found three defects that a transcription check would have caught --- a campaign
count that disagreed between the Methods and a caption, a probability quoted
from a test that had discarded fifteen of its eighteen pairs, and a mean
reported as if it were a maximum.

With ``--check`` it reads the manuscript, pulls out the numbers it knows how to
compute, and reports any that do not match what the artefacts say. That check is
deliberately crude --- it looks for the computed value as a formatted string ---
but it fails loudly, which is the property that was missing.

Two things about ``--check`` are easy to get wrong, and both were wrong here:

* ``paper.tex`` holds macro *names*; the numbers live in the files it
  ``\\input``s, under ``report/generated/``. The check follows those includes,
  or it can never find a number however right the manuscript is.
* the submission is ``paper.tex`` *and* ``supplement.tex``, and the decision
  rule is tabulated in the supplement. Naming either reads both.

Every checked value is derived from ``results/``. None is written here as a
literal: a literal is right until the data changes under it, and then it is a
checker that reports the data is wrong because the checker is.

The three tables:

* **null controls** --- real against randomized auxiliary values on two blocks,
  plus the matched-uncertainty baseline that uses no auxiliary data.
* **history design** --- the window grid under both history designs, with the
  between-design contrast tested over families, not over budget cells.
* **decision rule** --- three uses of a free history on the cross-family blocks,
  leave-one-block-out, with the rule-versus-fixed comparison tested on the
  blocks where the two actually differ.
"""

from __future__ import annotations

import argparse
import collections
import glob as globmod
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------
# shared helpers

def load(pattern: str) -> list[dict]:
    return [json.loads(Path(f).read_text(encoding="utf-8"))
            for f in sorted(globmod.glob(str(RESULTS / pattern)))]


def contrast(d: dict, arm: str, baseline: str = "stl") -> np.ndarray | None:
    arms = d.get("arms") or {}
    if arm not in arms or baseline not in arms:
        return None
    a, b = arms[arm].get("recall"), arms[baseline].get("recall")
    if a is None or b is None:
        return None
    return (np.asarray(a, float) - np.asarray(b, float)) * 100.0


def signed_rank(x: np.ndarray) -> dict:
    """With the two facts that decide how the probability may be read."""
    x = np.asarray(x, float)
    zeros = int((x == 0.0).sum())
    nz = np.abs(x[x != 0.0])
    ties = int(len(nz) - len(np.unique(nz)))
    exact = bool(zeros == 0 and ties == 0 and 0 < len(x) <= 50)
    p = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
    n = len(x)
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 else 0.0
    return {"n": n, "mean": float(x.mean()), "sem": sem,
            "ci": (float(x.mean() - half), float(x.mean() + half)),
            "positive": int((x > 0).sum()), "p": p, "zeros": zeros,
            "ties": ties, "exact": exact,
            "floor": min(1.0, 2.0 ** (1 - n))}


def by_family(rows: list[dict], arm: str) -> dict[str, float]:
    agg = collections.defaultdict(list)
    for d in rows:
        c = contrast(d, arm)
        if c is not None:
            agg[d["family"]].append(float(c.mean()))
    return {k: float(np.mean(v)) for k, v in agg.items()}


def fmt_p(s: dict) -> str:
    tag = "" if s["exact"] else "  [approx"
    if not s["exact"]:
        tag += f": {s['zeros']} zero, {s['ties']} tied]"
    at = "  = the floor" if s["exact"] and s["p"] <= s["floor"] * 1.0001 else ""
    return f"p = {s['p']:.4f}{at}{tag}"


# ---------------------------------------------------------------------------
# table 1: the null controls

def table_null() -> list[str]:
    # `sdref_*`, not `auxq_*`. The two groups differ in seeds per target (32
    # against 8) and the manuscript's table is built from the first; an earlier
    # version of this script read the second and "confirmed" the wrong counts.
    out = ["NULL CONTROLS (recall points vs stl) -- source: results/sdref_*",
           ""]
    claims = []
    for block, budget in (("jak", 300), ("cyp", 111)):
        for arm in ("mt", "pooled"):
            for q, label in ((0.0, "q=0 (randomized)"), (1.0, "q=1 (measured)")):
                f = RESULTS / f"sdref_{block}_{q:.1f}.json"
                if not f.exists():
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                c = contrast(d, arm)
                if c is None:
                    continue
                m, sem = c.mean(), c.std(ddof=1) / np.sqrt(len(c))
                out.append(f"  {block.upper():<4}{arm:<8}{label:<20}"
                           f"{m:>+8.2f} +- {sem:<6.2f}  n = {len(c)} campaigns"
                           f"   achieved rho = "
                           f"{d.get('aux_quality_achieved', float('nan')):+.4f}")
                claims.append((f"{block}/{arm}/q={q}", m, sem))
    out.append("")
    for block, scale in (("jak", "0.80"), ("cyp", "0.80")):
        base = RESULTS / f"sdscale_{block}_1.00.json"
        test = RESULTS / f"sdscale_{block}_{scale}.json"
        if not (base.exists() and test.exists()):
            continue
        b = json.loads(base.read_text(encoding="utf-8"))
        t = json.loads(test.read_text(encoding="utf-8"))
        x = (np.asarray(t["arms"]["stl"]["recall"], float)
             - np.asarray(b["arms"]["stl"]["recall"], float)) * 100.0
        out.append(f"  {block.upper():<4}{'stl':<8}{'sd x ' + scale:<20}"
                   f"{x.mean():>+8.2f} +- "
                   f"{x.std(ddof=1) / np.sqrt(len(x)):<6.2f}  n = {len(x)} "
                   f"campaigns   no auxiliary data")
    out.append("")
    out.append("  All rows are 32 seeds on each of 4 held-out targets. The "
               "standard errors still")
    out.append("  differ between the groups, and not because of sample size: "
               "they are different")
    out.append("  contrasts, on different arms, with different between-target "
               "spread.")
    return out


# ---------------------------------------------------------------------------
# table 2: the history designs

def design_stats() -> dict[str, dict[str, dict]]:
    """The history-design statistics, computed once, for both consumers.

    ``table_design`` prints these and ``check_manuscript`` checks them. They are
    computed here rather than twice so that a printed number and a checked
    number cannot drift apart --- which is the whole point of the script.

    Nothing here counts families: the unit of analysis is whatever families the
    artefacts contain, so adding a seventh changes the numbers and not the code.
    """
    uni, wit = load("winleak_*.json"), load("win32_*.json")
    if not (uni and wit):
        return {}
    stats: dict[str, dict[str, dict]] = {}
    for arm in ("mt", "pooled"):
        fu, fw = by_family(uni, arm), by_family(wit, arm)
        if not fu or not all(k in fw for k in fu):
            continue
        # The cell-level figure, for completeness and clearly labelled.
        cu = np.array([float(contrast(d, arm).mean()) for d in uni
                       if contrast(d, arm) is not None])
        cw = np.array([float(contrast(d, arm).mean()) for d in wit
                       if contrast(d, arm) is not None])
        stats[arm] = {
            "withheld": signed_rank(np.array([fw[k] for k in fu])),
            "uniform": signed_rank(np.array(list(fu.values()))),
            "change": signed_rank(np.array([fu[k] - fw[k] for k in fu])),
            "cells": signed_rank(cu - cw),
        }
    return stats


def table_design() -> list[str]:
    stats = design_stats()
    if not stats:
        return ["HISTORY DESIGN: artefacts missing"]
    out = ["", "HISTORY DESIGN (recall points vs stl, family as the unit)", ""]
    for arm in ("mt", "pooled"):
        if arm not in stats:
            continue
        for label, key in (("withheld", "withheld"), ("uniform", "uniform"),
                           ("change (uniform - withheld)", "change")):
            s = stats[arm][key]
            out.append(f"  {arm:<8}{label:<30}{s['mean']:>+8.2f} +- "
                       f"{s['sem']:<5.2f} 95% CI "
                       f"[{s['ci'][0]:+7.2f},{s['ci'][1]:+7.2f}]  "
                       f"{s['positive']}/{s['n']}  {fmt_p(s)}")
        sc = stats[arm]["cells"]
        # The cell count is families x budgets, so it follows the artefacts.
        # Written as a literal it said 12 while the same line printed 11/14.
        cells = f"  (same change over {sc['n']} cells)"
        out.append(f"  {'':<8}{cells:<30}"
                   f"{sc['mean']:>+8.2f} +- {sc['sem']:<5.2f}"
                   f"{'':<24}  {sc['positive']}/{sc['n']}  {fmt_p(sc)}")
        out.append("")
    return out


# ---------------------------------------------------------------------------
# table 3: the decision rule

def rule_artefacts() -> dict[str, dict]:
    """The decision-rule artefacts, keyed by history design.

    These blocks are the KIBA panel (k01..k18), not the BindingDB families, so
    the seventh family does not touch them. That is a reason to read the count
    from the file rather than to trust that it stays 18.
    """
    out: dict[str, dict] = {}
    for name in ("uniform", "withheld"):
        f = RESULTS / f"transfer_rule_{name}.json"
        if f.exists():
            out[name] = json.loads(f.read_text(encoding="utf-8"))
    return out


def table_rule() -> list[str]:
    rules = rule_artefacts()
    n_blocks = max((len(d["per_block"]) for d in rules.values()), default=0)
    out = [f"DECISION RULE (AUC gain over abstaining, {n_blocks} cross-family "
           f"blocks)", ""]
    for name in ("uniform", "withheld"):
        d = rules.get(name)
        if d is None:
            continue
        out.append(f"  {name}:")
        for o in d["options"]:
            vals = np.array([b[o] for b in d["per_block"]])
            out.append(f"    always {o:<12}{vals.mean():>+9.4f}   "
                       f"{int((vals > 0).sum())}/{len(vals)} blocks positive")
        out.append(f"    rule (LOBO) {'':<4}{d['rule']:>+9.4f}")
        out.append(f"    best per block (hindsight){d['oracle']:>+9.4f}   "
                   f"biased upward; a reference, not a method")
        t = d.get("rule_vs_best_fixed")
        if t:
            out.append(
                f"    rule - always {t['best_fixed']}: "
                f"{t['mean_difference']:+.4f} +- {t['sem_difference']:.4f} "
                f"over {t['n_blocks']} blocks, but {t['n_zero']} are exact "
                f"zeros")
            out.append(
                f"      (the rule picks that policy there), so the test sees "
                f"{t['n_discordant']} blocks:")
            out.append(
                f"      exact signed-rank p = {t['signed_rank_p_exact']:.4f}  "
                f"[scipy default over all {t['n_blocks']}: "
                f"{t['scipy_default_p']:.4f} -- a normal approximation, do not "
                f"quote]")
        out.append("")
    return out


# ---------------------------------------------------------------------------

#: the submission is both documents; the decision rule is in the supplement.
COMPANION_DOCS = ("paper.tex", "supplement.tex")

#: ``\input{generated/macros}`` --- the extension is optional in LaTeX.
_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


#: the macro each history-design mean is rendered through, from
#: ``scripts/summaries.py``. These are *names*, not values: they say where a
#: number must appear, so the data can change without touching this map, and a
#: renamed macro fails the check rather than silently skipping it.
DESIGN_MACROS = {
    "uniform": "val{Arm}Uniform",
    "withheld": "val{Arm}Withheld",
    "change": "val{Arm}DesignChange",
}


def headline_numbers() -> dict[str, dict]:
    """The numbers ``--check`` looks for, derived from ``results/``.

    These were eight literals, copied from a six-family run of this very
    script. A literal is a snapshot of the data that the data cannot update: at
    seven families six of the eight went stale, and the check then reported the
    manuscript was wrong when it was the check that was out of date. Deriving
    them is not a loosening --- on six-family artefacts this returns exactly
    the eight strings it replaced.

    Each entry also says *where* the number has to be, because a bare substring
    search over the whole submission passes on coincidence: ``8.45`` matched a
    TikZ coordinate, ``0.44`` a correlation, ``0.25`` the bound ``-10.25``.
    """
    wanted: dict[str, dict] = {}
    stats = design_stats()
    for arm in ("mt", "pooled"):
        if arm not in stats:
            continue
        for key, macro in DESIGN_MACROS.items():
            label = {"uniform": "uniform mean", "withheld": "withheld mean",
                     "change": "change"}[key]
            # Signed, because the macro body is signed ($-6.02$) and the sign
            # is the claim: the pooled design change is a loss, and a magnitude
            # match would accept it rendered as a gain.
            wanted[f"{arm} {label}"] = {
                "value": f"{stats[arm][key]['mean']:+.2f}",
                "macro": macro.format(Arm=arm.capitalize()),
            }
    for name, d in rule_artefacts().items():
        t = d.get("rule_vs_best_fixed")
        if t:
            # No macro: the supplement tabulates this by hand. Anchor it to the
            # rule's own held-out gain, so the probability has to sit on the
            # row it belongs to and not merely somewhere in the document.
            wanted[f"rule {name} exact p"] = {
                "value": f"{t['signed_rank_p_exact']:.2f}",
                "beside": f"{d['rule']:+.4f}",
            }
    return wanted


def read_documents(tex: Path, seen: set[Path] | None = None) -> list[Path]:
    """``tex`` and every ``.tex`` it pulls in, depth first, each once."""
    seen = set() if seen is None else seen
    tex = tex.resolve()
    if tex in seen or not tex.is_file():
        return []
    seen.add(tex)
    found = [tex]
    for m in _INPUT.finditer(tex.read_text(encoding="utf-8")):
        child = tex.parent / m.group(1)
        if child.suffix != ".tex":
            child = child.with_suffix(".tex")
        found.extend(read_documents(child, seen))
    return found


def manuscript_documents(tex: Path) -> list[Path]:
    """The whole submission reachable from ``tex``.

    ``paper.tex`` carries macro *names*; the numbers are defined in the
    ``report/generated/*.tex`` files it ``\\input``s. Reading the named file on
    its own can therefore never find them, which is why this check reported
    every number missing even against a manuscript that was correct.
    """
    seen: set[Path] = set()
    docs = read_documents(tex, seen)
    if docs and tex.name in COMPANION_DOCS:
        for other in COMPANION_DOCS:
            docs.extend(read_documents(tex.with_name(other), seen))
    return docs


def appears(value: str, body: str) -> bool:
    """``value`` as a number in ``body``, not as a digit of a longer one.

    Still deliberately crude --- a formatted string, not a parse --- but a bare
    substring test let ``0.25`` "match" inside the bound ``-10.25`` and ``0.22``
    inside the weight ``0.2274``: the check passed on numbers never published.
    """
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", body) is not None


def macro_body(name: str, body: str) -> str | None:
    """What ``\\newcommand{\\name}{...}`` defines, or None if it is not defined."""
    m = re.search(rf"\\(?:new|renew|provide)command\*?\s*\{{\\{re.escape(name)}\}}"
                  r"\s*(?:\[\d+\])?\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body)
    return m.group(1) if m else None


def locate(spec: dict, body: str) -> str | None:
    """Why ``spec`` is not in ``body``, or None when it is."""
    value = spec["value"]
    if "macro" in spec:
        defined = macro_body(spec["macro"], body)
        if defined is None:
            return f"\\{spec['macro']} is not defined"
        if not appears(value, defined):
            return f"\\{spec['macro']} renders {defined.strip()}"
        return None
    if "beside" in spec:
        rows = [ln for ln in body.splitlines() if appears(spec["beside"], ln)]
        if not rows:
            return f"no row carries {spec['beside']}"
        if not any(appears(value, ln) for ln in rows):
            return f"the row for {spec['beside']} does not carry it"
        return None
    return None if appears(value, body) else "not in the manuscript"


def check_manuscript(tex: Path) -> int:
    """Crude but loud: every number we compute must appear in the manuscript."""
    print("\nMANUSCRIPT CHECK")
    docs = manuscript_documents(tex)
    if not docs:
        print(f"  cannot read {tex}")
        return 1
    tops = [p.name for p in docs if p.name in COMPANION_DOCS]
    print(f"  read {', '.join(tops) or tex.name} "
          f"and {len(docs) - len(tops)} included files")
    wanted = headline_numbers()
    if not wanted:
        print("  nothing to check: the artefacts are missing")
        return 1
    body = "\n".join(p.read_text(encoding="utf-8") for p in docs)
    bad = [(k, locate(v, body)) for k, v in wanted.items()]
    bad = [(k, why) for k, why in bad if why]
    if bad:
        for k, why in bad:
            print(f"  MISMATCH in {tex.name}: {k} "
                  f"(artefacts say {wanted[k]['value']}) -- {why}")
        return 1
    print(f"  all {len(wanted)} regenerated headline numbers appear "
          f"in {tex.name}.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", type=Path, nargs="*", default=None,
                   metavar="TEX",
                   help="check the numbers against these .tex files and the "
                        "files they \\input; defaults to report/paper.tex")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    lines = table_null() + table_design() + table_rule()
    print("\n".join(lines))

    rc = 0
    if args.check is not None:
        # Bare --check used to be an argparse error rather than a check.
        for tex in args.check or [ROOT / "report" / "paper.tex"]:
            rc |= check_manuscript(tex)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"lines": lines}, indent=2),
                             encoding="utf-8")
        print(f"\nwrote {args.json}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
