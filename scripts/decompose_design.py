"""Decompose the history-design effect into artefact and information parts.

The design effect is (preferential history) minus (uniform history), measured in
Recall@10 points relative to ``stl`` and averaged over targets and repeats
inside a family.  Under randomized auxiliary responses (``q0``) no auxiliary
*value* carries information, so whatever design effect survives there is pure
artefact -- the paper's C1 logic applied to the design axis instead of to the
level.  The information component is then the q1 effect minus the q0 effect.

Additivity is an approximation, and it is the same approximation C1 already
makes elsewhere in the manuscript.

Writes ``report/generated/macros_decomp.tex``.  Run from the repository root:

    python scripts/decompose_design.py
"""
from __future__ import annotations

import json
from pathlib import Path

from decimal import Decimal
import numpy as np
from scipy.stats import t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "family_sweep"
OUT = ROOT / "report" / "generated" / "macros_decomp.tex"
# Per-family breakdown behind the main-text table, for the supplement only.
OUT_TABLE = ROOT / "report" / "generated" / "table_decomp_families.tex"

# Report order, never the list of families.  Which families the sweep holds is
# a property of results/family_sweep, and ``sweep_families`` reads it from
# there.  Taking the list from this tuple instead would drop a family whose
# cells are on disk out of every macro and column below, and each one would
# still render, so nothing would say so.
FAMILY_ORDER = ("mmp", "dpp", "cyp", "hdac", "pi3k", "jak")
# Every cell the decomposition pairs: both history designs under both response
# qualities.  A family missing any of the four cannot enter it.
REQUIRED = frozenset((d, q) for d in ("uniform", "pref1") for q in ("q0", "q1"))
# Arms reported in the decomposition table, in the order they appear there.
ARMS = ("stl_avoid", "pooled", "mt", "basis")
# Arms that read no auxiliary *value*; randomizing those values must leave them
# untouched.  If that ever fails, the q0 column is not measuring an artefact.
VALUE_FREE = ("stl", "stl_avoid", "basis_chem")


def sweep_families(root: Path = SWEEP) -> tuple[str, ...]:
    """Families under ``root`` with a complete set of the cells this pairs.

    ``FAMILY_ORDER`` fixes the order of the ones it names, so adding a family
    neither reorders the existing columns nor renames any macro; anything it
    does not name follows, sorted.  A family with only some of its four cells
    is an error rather than a silent omission: the decomposition would
    otherwise report a mean over fewer families than its own n claims.
    """
    seen: dict[str, set[tuple[str, str]]] = {}
    for path in sorted(root.glob("fam_*_*_q*.json")):
        parts = path.stem.split("_")
        if len(parts) != 4:
            continue
        _, fam, design, q = parts
        seen.setdefault(fam, set()).add((design, q))
    complete = {f for f, got in seen.items() if REQUIRED <= got}
    partial = sorted(set(seen) - complete)
    if partial:
        raise SystemExit(
            f"{root} holds an incomplete cell set for {', '.join(partial)}; "
            "the decomposition pairs pref1 against uniform under both q0 and "
            "q1, so a family missing any of the four cannot enter it")
    if not complete:
        raise SystemExit(f"{root} holds no complete family cell set")
    ordered = [f for f in FAMILY_ORDER if f in complete]
    return tuple(ordered + sorted(complete.difference(ordered)))


def recalls(fam: str, design: str, q: str, arm: str) -> np.ndarray:
    """Per-campaign Recall@10 in percentage points."""
    path = SWEEP / f"fam_{fam}_{design}_{q}.json"
    with path.open() as fh:
        return np.asarray(json.load(fh)["arms"][arm]["recall"], float) * 100.0


def gain(fam: str, design: str, q: str, arm: str) -> float:
    """Mean Recall@10 gain over ``stl`` within one family-design-q cell."""
    return float((recalls(fam, design, q, arm)
                  - recalls(fam, design, q, "stl")).mean())


# A floor of 2/2**n has n-1 decimals, so twenty covers every unit in this
# study. The guard keeps a non-dyadic value that reaches exact() by accident
# from printing fifty digits of a double's binary expansion. Choosing a fixed
# width instead would truncate anything deeper without saying so, which is the
# same defect one unit further down. Shared with
# scripts/revision_controls_tables.py and scripts/family_inference_audit.py.
EXACT_MAX_DECIMALS = 20


def exact(p: float) -> str:
    """A probability at full precision, trailing zeros removed.

    A p that equals its floor has to set at the floor's own precision.
    Rounded to three decimals the exact two-sided floor 2/2**7 reads 0.016
    beside a floor of 0.015625, and a reader concludes the result is near
    the floor rather than on it, which inverts what the number means: a p
    on its floor is the smallest value the test can return, so it says the
    families were unanimous and says nothing about effect size.

    Convention shared with scripts/revision_controls_tables.py and
    scripts/history_design_contrasts.py.
    """
    text = format(Decimal(p).normalize(), "f")
    frac = text.split(".")[1] if "." in text else ""
    return text if len(frac) <= EXACT_MAX_DECIMALS else f"{p:.3f}"


def render_p(p: float, floor: float | None) -> str:
    """Three decimals, unless p sits on the floor it could equal."""
    if floor is not None and p <= floor * (1.0 + 1e-9):
        return exact(p)
    return f"{p:.3f}"


def summarise(values: np.ndarray) -> dict[str, str]:
    """Family-level mean, t interval, Wilcoxon p, and sign count.

    Signed quantities are wrapped in math mode so that a negative sign sets as
    a proper minus rather than a hyphen, matching the hand-written figures
    elsewhere in the manuscript.  The p-value and the count are left bare,
    because they are already quoted inside math mode at their use sites.
    """
    n = len(values)
    mean = values.mean()
    if np.allclose(values, 0.0):
        return {"": f"${mean:+.2f}$", "Ci": "$[+0.00,+0.00]$",
                "P": "1.000", "Positive": "0"}
    half = t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    p = wilcoxon(values, alternative="two-sided", method="auto").pvalue
    return {"": f"${mean:+.2f}$",
            "Ci": f"$[{mean - half:+.2f},{mean + half:+.2f}]$",
            "P": render_p(p, 2.0 ** (1 - n)),
            "Positive": str(int((values > 0).sum()))}


def camel(arm: str) -> str:
    """``stl_avoid`` -> ``StlAvoid``; LaTeX macro names take no digits either."""
    return "".join(part.capitalize() for part in arm.split("_"))


def main() -> None:
    FAMILIES = sweep_families()
    lines = ["% Generated by scripts/decompose_design.py; do not edit."]

    # Internal validity: value-free arms must be bit-identical across q.
    worst = 0.0
    for arm in VALUE_FREE:
        for fam in FAMILIES:
            for design in ("uniform", "pref1"):
                a = recalls(fam, design, "q1", arm)
                b = recalls(fam, design, "q0", arm)
                worst = max(worst, float(np.abs(a - b).max()))
    if worst != 0.0:
        raise SystemExit(
            f"internal validity FAILED: value-free arms differ by {worst:.4g} "
            "between measured and randomized auxiliary responses, so the q0 "
            "column cannot be read as a pure artefact")
    lines.append("\\newcommand{\\decompValidityArms}{%d}" % len(VALUE_FREE))

    for arm in ARMS:
        total, artefact = [], []
        for fam in FAMILIES:
            total.append(gain(fam, "pref1", "q1", arm) - gain(fam, "uniform", "q1", arm))
            artefact.append(gain(fam, "pref1", "q0", arm) - gain(fam, "uniform", "q0", arm))
        total = np.asarray(total)
        artefact = np.asarray(artefact)
        parts = {"Total": total, "Artefact": artefact,
                 "Information": total - artefact}
        for name, values in parts.items():
            for suffix, text in summarise(values).items():
                lines.append(
                    f"\\newcommand{{\\decomp{camel(arm)}{name}{suffix}}}{{{text}}}")

    # Head-to-head, so no arm is claimed better than it is.  LaTeX macro names
    # take letters only, so "pref1" cannot go into one verbatim.
    for design, label in (("uniform", "Uniform"), ("pref1", "Preferential")):
        values = np.asarray([gain(f, design, "q1", "basis") - gain(f, design, "q1", "mt")
                             for f in FAMILIES])
        for suffix, text in summarise(values).items():
            lines.append(
                f"\\newcommand{{\\decompBasisMinusMt{label}{suffix}}}{{{text}}}")

    lines.append("\\newcommand{\\decompFamilies}{%d}" % len(FAMILIES))
    # The floor the p-values above are rendered against. Without it the file
    # prints fourteen p-values against a bound it never states, and a reader
    # cannot tell which of them sit on it; macros_gaindecomp.tex emits a floor
    # beside every p for the same reason.
    lines.append("\\newcommand{\\decompFloor}{%s}"
                 % exact(2.0 ** (1 - len(FAMILIES))))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(lines) - 1} macros)")

    # Per-family breakdown, three rows per arm, one column per family.
    pretty = {"stl_avoid": "Avoidance only", "pooled": "\\pooled{}",
              "mt": "\\mt{}", "basis": "\\basis{}"}
    # Two label columns, one column per family, and the mean.  Counting the
    # column letters by hand instead hands LaTeX an alignment it cannot set the
    # moment a family is added.  At six families this is ``llrrrrrrr``.
    spec = "ll" + "r" * (len(FAMILIES) + 1)
    rows = ["% Generated by scripts/decompose_design.py; do not edit.",
            "\\begin{tabular}{" + spec + "}", "\\toprule",
            "Arm & Contrast & " + " & ".join(f.upper() for f in FAMILIES)
            + " & Mean \\\\", "\\midrule"]
    for k, arm in enumerate(ARMS):
        total = np.asarray([gain(f, "pref1", "q1", arm) - gain(f, "uniform", "q1", arm)
                            for f in FAMILIES])
        artefact = np.asarray([gain(f, "pref1", "q0", arm) - gain(f, "uniform", "q0", arm)
                               for f in FAMILIES])
        for j, (name, values) in enumerate((("$D(1)$", total),
                                            ("$D(0)$", artefact),
                                            ("$D(1)-D(0)$", total - artefact))):
            label = pretty[arm] if j == 0 else ""
            cells = " & ".join(f"${v:+.2f}$" for v in values)
            rows.append(f"{label} & {name} & {cells} & ${values.mean():+.2f}$ \\\\")
        if k < len(ARMS) - 1:
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}"]
    OUT_TABLE.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {OUT_TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
