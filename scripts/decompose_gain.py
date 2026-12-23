"""Decompose the observed multitask gain by what the auxiliary values carry.

The manuscript reports its controls as pass/fail tests: randomizing the
auxiliary responses removes most of the gain, shuffling them removes some, and
a value-free avoidance arm reproduces part of the design reversal.  Read that
way the controls answer "is the gain real?" but not "how much of it is what",
and the paper ends by conceding that the fraction attributable to cross-target
biological transfer remains unknown.  This script replaces the pass/fail
reading with a sum.

Everything is in Recall@10 percentage points relative to the single-task arm
``stl`` within one (family, budget) cell.  For an arm and a condition,

    D(arm, cond) = mean over targets and repeats of (arm recall - stl recall).

WHICH RUN CLASS THE PRIMARY LADDER READS, AND WHY IT CHANGED.  This script
used to build every rung from the campaign artefacts written by
experiments/01 and 03 -- ``winleak_<fam>_b<bud>.json`` for measured responses
and ``sdrefu_<fam>_b<bud>_{shuf,q0}.json`` for the two nulls.  The permuted
member of that set is the run class report/supplement.tex disavows: its
records do not document whether the permutation preceded history selection, so
they must not be read as preserving each observed history's response multiset.
Concretely, ``sdrefu_*_shuf`` was written at the default permutation scope
``library`` (scripts/dense_block_campaign.py, ``shuffle_auxiliary_responses``),
which permutes the whole auxiliary column and then reads the history
locations, so the values the history shows are a fresh draw from the library
marginal rather than a reassignment of what was actually observed.

The primary ladder therefore now reads results/crossed_auxiliary_v1/, whose
permutation scope is ``history``: the observed responses are permuted among
the observed locations only, with multiset equality asserted per campaign.
Its arms are ``stl``, and ``MM``/``PP`` for measured/permuted responses used
for both GP fitting and posterior conditioning.

    UNPAIRED = D(PP)            the auxiliary observations, carrying the
                                responses actually measured at those
                                locations, assigned to the wrong compounds
    PAIRING  = D(MM) - D(PP)    + those responses on the correct compounds
    ----------------------------------------------------------------------
    TOTAL    = D(MM)

The two terms telescope, so the sum is exact by construction and is asserted
numerically here.  PAIRING is the same contrast the manuscript already reports
as the crossed control's primary comparison (MM - PP), so the decomposition
and Section 3.1 now quote one number for one quantity instead of two.

WHAT THE LEGACY SET IS STILL USED FOR.  The crossed control has no arm whose
auxiliary values carry no information at all, so the split of UNPAIRED into

    UNINFORMATIVE = D(mt, q0)                 values carry nothing
    DISTRIBUTION  = D(mt, shuf) - D(mt, q0)   + the marginal, wrongly paired

has no verified counterpart and is computed from the legacy artefacts, marked
as such in every table and macro that carries it.  The legacy and verified
ladders are printed side by side so the cost of the migration is visible
rather than asserted.

SUPPLEMENTARY SUB-SPLIT, AND WHY IT IS ONLY SUPPLEMENTARY.  UNINFORMATIVE can
be split further with the value-free arm ``stl_avoid``, which reads no
auxiliary value at all and demotes the historically assayed compounds by
identity alone (dense_block_campaign.py around lines 600, 682 and 784):

    COVERAGE    = D(stl_avoid)                  knowing which compounds were
                                                assayed, under ONE policy
    ACQUISITION = D(mt, q0) - D(stl_avoid)      the remainder
    ----------------------------------------------------------------------
                  COVERAGE + ACQUISITION = UNINFORMATIVE, identically

That boundary is a modelling choice, not a measurement.  ``stl_avoid``'s
strength is set by ``--avoid-weight``; unset, it is the strict endpoint, which
ranks every assayed compound last.  Where the history happens to contain much
of the primary top-10 that throws the answer away, so COVERAGE is large and
negative for a mechanical reason and ACQUISITION absorbs the mirror image.
experiments/14_avoid_weight.sh measures exactly this: across avoidance weights
COVERAGE moves by tens of recall points and can change sign, while their sum
does not move at all, because the sum never mentions ``stl_avoid``.  The
sub-split is therefore reported in the supplement with that caveat attached,
and the caveat is available as a macro so it cannot be dropped from a caption.

The component formerly called "Structure" is named UNINFORMATIVE here.  In a
cheminformatics paper "structure" reads as chemical structure -- this package
even has a ``basis_chem`` arm built from library chemistry alone -- and a
reader who makes that association would take the rung to mean the opposite of
what it measures.

TWO UNITS OF INFERENCE.  The family-level statistic over 7 protein families is
the primary figure; the cell-level statistic over 14 configurations is
reported beside it as a secondary one, because two budgets on one family share
a library and a pool and are not independent.  That is the convention the
manuscript already uses for the design contrast (``MtDesignChange`` against
``MtDesignChangeCell`` in results/family_inference_audit.json), and the
statistics here come from that audit's own ``summarize`` so the conventions
cannot drift apart.  At n=7 the two-sided signed-rank floor is 0.015625, so a
p at that value says only that all seven families agree in sign; the floor is
printed beside every p.

Unlike scripts/decompose_design.py, which splits the history-design effect two
ways over a hard-coded family list, this script discovers its cells from the
artefacts on disk and keys every quantity by family NAME, never by position in
a sorted array.

Writes report/generated/macros_gaindecomp.tex,
       report/generated/table_gaindecomp.tex             (primary, verified)
       report/generated/table_gaindecomp_main.tex        (compact, main text)
       report/generated/table_gaindecomp_families.tex    (per family)
       report/generated/table_gaindecomp_provenance.tex  (legacy vs verified)
       report/generated/table_gaindecomp_subsplit.tex    (supplement, legacy)
       report/generated/table_gaindecomp_avoidweight.tex (supplement, legacy)
       results/gain_decomposition.json

Run from the repository root:

    python scripts/decompose_gain.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from decimal import Decimal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SWEEP = RESULTS / "family_sweep"
CROSSED = RESULTS / "crossed_auxiliary_v1" / "full"
GEN = ROOT / "report" / "generated"

# The audit's own statistic, imported rather than reimplemented: it fixes the
# exact-vs-approximate rule, the zero and tie handling and the p floor, and a
# second copy of those conventions would be free to drift away from it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from family_inference_audit import summarize
except ImportError as exc:  # pragma: no cover - a missing sibling is fatal
    raise SystemExit(
        f"cannot import summarize from scripts/family_inference_audit.py: {exc}")

OUT_MACROS = GEN / "macros_gaindecomp.tex"
OUT_TABLE = GEN / "table_gaindecomp.tex"
OUT_TABLE_MAIN = GEN / "table_gaindecomp_main.tex"
OUT_FAMILIES = GEN / "table_gaindecomp_families.tex"
OUT_PROVENANCE = GEN / "table_gaindecomp_provenance.tex"
OUT_SUBSPLIT = GEN / "table_gaindecomp_subsplit.tex"
OUT_AVOIDW = GEN / "table_gaindecomp_avoidweight.tex"
OUT_JSON = RESULTS / "gain_decomposition.json"

# The primary ladder, in rung order.  Keys name the components everywhere
# downstream -- JSON, macros, tables -- so a component is never identified by
# its index in a list.  These rungs come from results/crossed_auxiliary_v1/.
#
# Which rungs the verified ladder can carry depends on whether the crossed
# artefacts hold the uninformative arm.  Without it the control cannot tell
# a value-free auxiliary from a wrongly-paired one and UNPAIRED is as fine a
# split as the data support; with it the ladder is the full three.  The
# choice is made in set_ladder() from what is on disk, never from a flag, so
# a half-finished recompute cannot quietly produce three-rung macros.
PRIMARY_TWO = ("unpaired", "pairing")
PRIMARY_THREE = ("uninformative", "distribution", "pairing")
# Reported alongside the ladder but not part of it: a combination of rungs
# above, carried so the two-rung reading stays available once the ladder is
# three rungs long.
EXTRA_THREE = ("unpaired",)
PRIMARY = PRIMARY_TWO
EXTRA: tuple[str, ...] = ()
ALL_ROWS = PRIMARY + EXTRA + ("total",)
# The legacy three-way ladder.  Every number derived from these keys is
# marked legacy wherever it is printed.
LEGACY_SPLIT = ("uninformative", "distribution")
LEGACY_PRIMARY = LEGACY_SPLIT + ("pairing",)
# The supplementary sub-split of UNINFORMATIVE, under one avoidance policy.
# It splits a legacy rung, so it is legacy too.
SUB = ("coverage", "acquisition")
LEGACY_ROWS = LEGACY_PRIMARY + ("total",)
# Everything the legacy artefacts are still asked for.
LEGACY_ALL = LEGACY_ROWS + SUB


def set_ladder(has_uninformative: bool) -> None:
    """Fix the verified ladder's rungs from the arms actually on disk."""
    global PRIMARY, EXTRA, ALL_ROWS
    PRIMARY = PRIMARY_THREE if has_uninformative else PRIMARY_TWO
    EXTRA = EXTRA_THREE if has_uninformative else ()
    ALL_ROWS = PRIMARY + EXTRA + ("total",)
    if has_uninformative:
        # Once it is no longer a rung, say so at every point of use, so that
        # a reader adding the column down the page cannot reach twice the
        # total without noticing.
        GLOSS["unpaired"] = "the two rungs above it, combined"

# The crossed control's arms, as results/crossed_auxiliary_v1/README.md names
# them.  The first letter is the parameter donor, the second the conditioning
# responses; M is measured and P is permuted within the observed history.
# QQ is the uninformative arm, fitted and conditioned on auxiliary values that
# carry no information; it is what makes the three-way split verifiable.
VERIFIED_ARMS = ("stl", "MM", "PP")
UNINFORMATIVE_ARM = "QQ"

PRETTY = {"unpaired": "Unpaired auxiliary",
          "uninformative": "Uninformative auxiliary",
          "distribution": "Distribution",
          "pairing": "Pairing",
          "coverage": "Coverage",
          "acquisition": "Acquisition",
          "total": "Total"}
GLOSS = {
    "unpaired": "the measured responses, assigned to the wrong compounds",
    "uninformative": "auxiliary observations exist, values carry nothing",
    "distribution": "+ real marginal of the values, wrongly paired",
    "pairing": "+ values on the correct compounds",
    "coverage": "which compounds were assayed, under one policy",
    "acquisition": "the remainder of the uninformative rung",
    "total": "observed multitask gain",
}
# Arms that read no auxiliary *value*.  Same role as decompose_design.py's
# tuple of the same name: if one of these ever moved with the auxiliary
# responses, the three conditions would not share a baseline.
VALUE_FREE = ("stl", "stl_avoid")
# How close the new coverage runs must come to the family sweep's, in recall
# points, for the two artefact sets to be treated as interchangeable.
CROSS_CHECK_BAR = 1.0
# Printed whenever the aggregate share and the family-wise median share of one
# component disagree by more than this many percentage points.
PCT_DISAGREEMENT_FLAG = 15.0

# How many bootstrap resamples back the interval on the pairing share.  The
# families are the resampling unit, matching the unit of inference everywhere
# else here; numerator and denominator are resampled together, because a
# family with a large total tends to have a large pairing term and an interval
# that ignored that correlation would be the wrong width.
SHARE_BOOTSTRAP = 200_000
SHARE_BOOTSTRAP_SEED = 0


def pairing_share_note(share: float | None, lo: float | None,
                       hi: float | None, others: dict[str, dict]) -> str:
    """The share caveat, derived from the computed numbers rather than typed.

    The sentence this replaces asserted unconditionally that pairing exceeds
    100% because the other rungs are jointly negative.  That was true of the
    artefacts it was written against and is not a property of the method: the
    signs are an outcome, and a change of run class can move them.  Two things
    are therefore read off the numbers here rather than assumed.  Whether the
    share exceeds 100% at all, and -- separately -- whether the rung sign that
    would explain it is established or is only where the point estimate fell.
    A rung whose interval covers zero does not support "is negative", and the
    sentence says so instead of borrowing the point estimate's confidence.

    ``share`` is pairing as a percentage of the total, ``lo``/``hi`` its
    bootstrap interval, and ``others`` maps each remaining rung's name to its
    inference record, which carries the estimate and the interval.
    """
    opening = "Shares are signed and unclipped; no rung has been rescaled."
    if share is None:
        return (opening + " The total is not clearly positive, so shares of "
                "it are not reported.")
    names = sorted(others)
    rest = sum(others[n]["estimate"] for n in names)
    plural = len(names) > 1
    joined = ", ".join(PRETTY[n].lower() for n in names[:-1])
    subject = (f"the {PRETTY[names[0]].lower()} rung" if not plural
               else f"the {joined} and {PRETTY[names[-1]].lower()} rungs")
    # A rung's sign counts as established only when its own interval is on
    # one side of zero; several rungs count only when all of them are.
    established = all(others[n]["ci95"][1] < 0.0 for n in names) if rest < 0 \
        else all(others[n]["ci95"][0] > 0.0 for n in names)
    intervals = "their intervals" if plural else "its interval"
    exclude = "exclude" if plural else "excludes"
    include = "include" if plural else "includes"
    estimates = "the point estimates fell" if plural else "the point estimate fell"
    verb = "summing" if plural else "sitting"
    if share > 100.0:
        why = (f"Pairing's point estimate exceeds 100\\% of the total, which "
               f"is the same statement as {subject} {verb} below zero")
        why += (f", and {intervals} {exclude} zero."
                if established and rest < 0 else
                f"; {intervals} {include} zero, so that is where "
                f"{estimates} rather than an established sign.")
    elif share < 0.0:
        why = "Pairing's point estimate is negative, and its share with it."
    else:
        why = (f"Pairing accounts for part of the total, with the remainder "
               f"in {subject}.")
    if lo is None or hi is None:
        return f"{opening} {why}"
    interval_text = (f" The share's bootstrap 95\\% interval over families is "
                     f"[{lo:+.1f}\\%, {hi:+.1f}\\%]")
    interval_text += (
        ", which includes 100\\%, so the share does not separate pairing from "
        "the whole of the gain." if lo <= 100.0 <= hi else
        ", resampling numerator and denominator together.")
    return f"{opening} {why}{interval_text}"

SUBSPLIT_CAVEAT = (
    "The split of the uninformative rung into coverage and acquisition "
    "depends on how strictly the value-free arm avoids the assayed compounds, "
    "which is a tuning choice and not a property of the data; their sum is "
    "invariant to it. See the avoidance-weight table.")

# Attached to every quantity that still comes from the disavowed run class, so
# a reader meets the provenance beside the number rather than in a methods
# section they may not reach.
LEGACY_NOTE = (
    "Computed from the legacy campaign artefacts, whose permutation was taken "
    "over the full auxiliary column rather than within the observed history. "
    "The crossed control has no arm whose auxiliary values carry no "
    "information, so this split has no counterpart there; the rung it splits "
    "is reported from the verified runs.")


def load(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def recalls(doc: dict, arm: str) -> np.ndarray:
    """Per-campaign Recall@10 in percentage points, in (target, repeat) order."""
    return np.asarray(doc["arms"][arm]["recall"], float) * 100.0


def discover() -> dict[tuple[str, int], dict[str, Path]]:
    """Find the cells for which all four condition files exist.

    The family and the budget are read from *inside* each artefact and checked
    against the filename, so a mislabelled file is caught rather than silently
    filed under the wrong family.
    """
    cells: dict[tuple[str, int], dict[str, Path]] = {}
    for cover in sorted(RESULTS.glob("coverage_*_b*.json")):
        doc = load(cover)
        fam, budget = str(doc["family"]), int(doc["budget"])
        if cover.name != f"coverage_{fam}_b{budget}.json":
            raise SystemExit(
                f"{cover.name} declares family={fam} budget={budget} inside; "
                "the artefact and its filename disagree")
        paths = {
            "cover": cover,
            "real": RESULTS / f"winleak_{fam}_b{budget}.json",
            "shuf": RESULTS / f"sdrefu_{fam}_b{budget}_shuf.json",
            "q0": RESULTS / f"sdrefu_{fam}_b{budget}_q0.json",
        }
        missing = [p.name for p in paths.values() if not p.exists()]
        if missing:
            print(f"  skipping {fam} b{budget}: missing {', '.join(missing)}")
            continue
        cells[(fam, budget)] = paths
    return cells


def verified_recalls() -> tuple[dict[tuple[str, int], dict[str, np.ndarray]],
                                dict]:
    """Per-campaign Recall@10 from the crossed control, by (family, budget).

    One checkpoint holds one (target, repeat) at both of its family's budgets,
    so the cells are assembled here rather than read off a filename.  The
    campaign index is ``target_index * repeats + repeat``, which is the order
    the legacy campaign files store their own recall vectors in; building it
    that way is what lets the two run classes be compared campaign by campaign
    further down instead of only in the mean.

    The integrity assertions are the ones scripts/summarize_crossed_auxiliary.py
    makes, kept here because this script now quotes these artefacts in the
    manuscript and must not be able to quote a mixed-provenance set: one code
    hash across every checkpoint, the audit verdict clean, and the permutation
    scope ``history`` on each.
    """
    if not CROSSED.is_dir():
        raise SystemExit(f"{CROSSED.relative_to(ROOT)} is missing; "
                         "run experiments/02_crossed_c1_c2.sh first")
    cells: dict[tuple[str, int], dict[str, dict[int, float]]] = {}
    hashes: set[str] = set()
    scopes: set[str] = set()
    histories: dict[str, set[int]] = {}
    has_q: set[bool] = set()
    rho: list[float] = []
    n_files = 0
    for fam_dir in sorted(d for d in CROSSED.iterdir() if d.is_dir()):
        fam = fam_dir.name
        files = sorted(fam_dir.glob("*.json"))
        if not files:
            continue
        for path in files:
            doc = load(path)
            n_files += 1
            hashes.add(doc["signature"]["code_hash"])
            scopes.add(doc["permutation_scope"])
            histories.setdefault(fam, set()).add(int(doc["history_per_target"]))
            if not doc["audit"]["clean"]:
                raise SystemExit(f"{path.relative_to(ROOT)}: audit not clean")
            index = int(doc["target_index"]) * 32 + int(doc["repeat"])
            q = UNINFORMATIVE_ARM in doc["sequential"]
            has_q.add(q)
            if q:
                rho.append(float(doc["audit"]["max_uninformative_correlation"]))
            arms = VERIFIED_ARMS + ((UNINFORMATIVE_ARM,) if q else ())
            for budget in doc["budgets"]:
                key = (fam, int(budget))
                cell = cells.setdefault(key, {a: {} for a in arms})
                for arm in arms:
                    value = doc["sequential"][arm]["recall"][str(budget)]
                    cell[arm][index] = float(value) * 100.0
    if len(hashes) != 1:
        raise SystemExit(
            f"the crossed artefacts carry {len(hashes)} distinct code hashes; "
            "they are not one run class and must not be quoted as one")
    if scopes != {"history"}:
        raise SystemExit(
            "the crossed artefacts are not all history-scope permutations: "
            f"found {sorted(scopes)}")
    if len(has_q) != 1:
        raise SystemExit(
            "some crossed checkpoints carry the uninformative arm and some "
            "do not; the recompute is half-finished and the ladder it would "
            "support is not the one any one run class measured")
    for fam, hs in histories.items():
        if len(hs) != 1:
            raise SystemExit(f"{fam}: mixed history per target {sorted(hs)}")
    dense: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for key, arms in cells.items():
        n = len(arms["stl"])
        for arm, by_index in arms.items():
            if sorted(by_index) != list(range(n)):
                raise SystemExit(f"{key}: campaign indices are not contiguous "
                                 f"for arm {arm}")
        dense[key] = {arm: np.asarray([by_index[i] for i in range(n)], float)
                      for arm, by_index in arms.items()}
    audit = {"code_hash": next(iter(hashes)), "checkpoints": n_files,
             "permutation_scope": "history",
             "has_uninformative_arm": next(iter(has_q)),
             "max_uninformative_correlation": max(rho) if rho else None,
             "history_per_target": {f: sorted(h)[0]
                                    for f, h in sorted(histories.items())}}
    return dense, audit


def verified_components(cell: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The ladder for one cell, in Recall@10 points.

    Every arm in a crossed checkpoint shares one history, one initial design
    and one seed, so the campaigns are already paired and ``stl`` is the same
    series for every arm by construction rather than by check.

    With the uninformative arm present the ladder is three rungs, each one
    the cost of restoring a single property of the auxiliary column: that
    observations exist at all (QQ over stl), that their values have the real
    marginal (PP over QQ), and that those values sit on the compounds they
    were measured on (MM over PP).  Without it only the pair of rungs either
    side of PP can be told apart, and UNPAIRED carries the first two
    together.  Both forms are emitted so the combined reading survives the
    ladder getting longer.
    """
    base = cell["stl"]
    out = {"unpaired": cell["PP"] - base,
           "pairing": cell["MM"] - cell["PP"],
           "total": cell["MM"] - base}
    if UNINFORMATIVE_ARM in cell:
        out["uninformative"] = cell[UNINFORMATIVE_ARM] - base
        out["distribution"] = cell["PP"] - cell[UNINFORMATIVE_ARM]
    return out


def components(paths: dict[str, Path]) -> dict[str, np.ndarray]:
    """Per-campaign component arrays for one cell, in Recall@10 points.

    Every condition shares the same initial designs, histories and seeds, so
    ``stl`` is identical across the four files and the campaigns can be paired
    across them.  That identity is verified here rather than assumed: without
    it the cross-condition differences would carry a baseline shift into the
    rungs.
    """
    docs = {name: load(p) for name, p in paths.items()}
    fam = docs["cover"]["family"]
    budget = int(docs["cover"]["budget"])
    for name in ("real", "shuf", "q0"):
        if docs[name]["family"] != fam or int(docs[name]["budget"]) != budget:
            raise SystemExit(
                f"{paths[name].name} holds family={docs[name]['family']} "
                f"budget={docs[name]['budget']}, not {fam} b{budget}")
    base = recalls(docs["cover"], "stl")
    for name in ("real", "shuf", "q0"):
        other = recalls(docs[name], "stl")
        if not np.array_equal(base, other):
            raise SystemExit(
                f"stl differs between coverage and {name} for {fam} b{budget} "
                f"(max |diff| = {np.abs(base - other).max():.4g}); the "
                "conditions do not share a baseline and the decomposition "
                "would not be clean")
    avoid = recalls(docs["cover"], "stl_avoid") - base
    mt_q0 = recalls(docs["q0"], "mt") - base
    mt_shuf = recalls(docs["shuf"], "mt") - base
    mt_real = recalls(docs["real"], "mt") - base
    return {"uninformative": mt_q0,
            "distribution": mt_shuf - mt_q0,
            "pairing": mt_real - mt_shuf,
            # Supplementary: these two sum to the uninformative rung, but
            # where the boundary falls is set by --avoid-weight.
            "coverage": avoid,
            "acquisition": mt_q0 - avoid,
            "total": mt_real}


def interval(values: np.ndarray) -> tuple[float, float]:
    """Two-sided 95% t interval for the mean of ``values``."""
    rec = summarize(values, unit="campaign", name="_", source="_")
    return tuple(rec["ci95"])


def clearly_positive(values: np.ndarray) -> bool:
    """True when the 95% interval for the mean lies entirely above zero."""
    return interval(values)[0] > 0.0


def stat(values, *, unit: str, name: str, source: str, note: str = "") -> dict:
    """One inference record, in the audit's conventions."""
    return summarize(values, unit=unit, name=name, source=source, note=note)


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


def fmt(rec: dict) -> dict[str, str]:
    """LaTeX fields for an inference record.

    Signed quantities are wrapped in math mode so a negative sign sets as a
    proper minus rather than a hyphen, matching decompose_design.py and the
    hand-written figures elsewhere in the manuscript.  The p-value and the
    sign count are left bare, because they are quoted inside math mode at
    their use sites.
    """
    lo, hi = rec["ci95"]
    return {"": f"${rec['estimate']:+.2f}$",
            "Ci": f"$[{lo:+.2f},{hi:+.2f}]$",
            "P": render_p(rec["p"], rec.get("p_floor")),
            "Positive": f"{rec['positive']}/{rec['n']}",
            "N": str(rec["n"]),
            "Floor": exact(rec["p_floor"])}


def camel(name: str) -> str:
    """``stl_avoid`` -> ``StlAvoid``; LaTeX macro names take no digits either."""
    return "".join(part.capitalize() for part in name.split("_"))


def pct(numerator: float, denominator: float, allowed: bool) -> str:
    """Signed percentage of the total, or ``--`` when the total is not usable.

    Components can be negative, so a percentage may be negative or exceed 100.
    Nothing is clipped or renormalised: a tidy-looking share would misstate
    what the arithmetic says.

    Signed, so it goes into math mode for the same reason fmt()'s figures do --
    a bare ``-`` would set as a hyphen.  The ``--`` placeholder is left outside
    math mode, where it is an en dash and reads as "not reported".
    """
    if not allowed or denominator == 0.0:
        return "--"
    return f"${100.0 * numerator / denominator:+.1f}$"


def share_interval(numerator: np.ndarray, denominator: np.ndarray
                   ) -> dict[str, float] | None:
    """Bootstrap 95% interval for mean(numerator) / mean(denominator), in %.

    The families are resampled as units and the two series are indexed by the
    same draw, so a family contributes its own pairing term and its own total
    together.  Treating the denominator as fixed -- which is what quoting the
    share with no interval amounts to -- would understate the width, because
    the denominator here is a mean over seven families whose own interval
    spans a factor of five.

    Returns ``None`` when a resample can put the denominator at or through
    zero, because the ratio is then unbounded and a percentile of it is not a
    summary of anything.  At n=7 the percentile method is crude and tends to
    be too narrow; the interval is reported as a floor on the uncertainty, not
    as a calibrated one.
    """
    num = np.asarray(numerator, float)
    den = np.asarray(denominator, float)
    if len(num) != len(den) or len(num) < 2:
        return None
    rng = np.random.default_rng(SHARE_BOOTSTRAP_SEED)
    draw = rng.integers(0, len(num), size=(SHARE_BOOTSTRAP, len(num)))
    den_means = den[draw].mean(axis=1)
    if np.any(np.abs(den_means) < 1e-9) or np.ptp(np.sign(den_means)) > 0:
        return None
    ratio = 100.0 * num[draw].mean(axis=1) / den_means
    lo, hi = (float(v) for v in np.percentile(ratio, [2.5, 97.5]))
    return {"lo": lo, "hi": hi,
            "point": float(100.0 * num.mean() / den.mean()),
            "min": float(ratio.min()), "max": float(ratio.max()),
            "resamples": SHARE_BOOTSTRAP,
            "fraction_above_100": float((ratio > 100.0).mean()),
            "includes_100": bool(lo <= 100.0 <= hi)}


def check_value_free() -> dict[str, float]:
    """The family sweep's q0/q1 pair must leave the value-free arms untouched.

    Only the six original families have a sweep, and only at their larger
    budget, so this is a check on the apparatus rather than on every cell of
    the decomposition.  Same spirit as decompose_design.py's VALUE_FREE check.
    """
    worst: dict[str, float] = {}
    fams = sorted({p.name.split("_")[1]
                   for p in SWEEP.glob("fam_*_uniform_q1.json")})
    for arm in VALUE_FREE:
        w = 0.0
        for fam in fams:
            q1 = load(SWEEP / f"fam_{fam}_uniform_q1.json")
            q0 = load(SWEEP / f"fam_{fam}_uniform_q0.json")
            if arm not in q1["arms"] or arm not in q0["arms"]:
                continue
            w = max(w, float(np.abs(recalls(q1, arm) - recalls(q0, arm)).max()))
        worst[arm] = w
    return worst


def cross_check(cells: dict[tuple[str, int], dict[str, Path]]) -> list[dict]:
    """Compare the new D_avoid against the family sweep's, where both exist.

    The sweep ran the same uniform design at the same history and budget, so
    agreement says the two artefact sets are interchangeable.  Keyed by family
    name on both sides, and only for cells whose history also matches.
    """
    rows = []
    for (fam, budget), paths in sorted(cells.items()):
        sweep = SWEEP / f"fam_{fam}_uniform_q1.json"
        if not sweep.exists():
            continue
        doc = load(sweep)
        cover = load(paths["cover"])
        if "stl_avoid" not in doc["arms"] or int(doc["budget"]) != budget:
            continue
        if int(doc["history"]) != int(cover["history"]):
            continue
        new = float((recalls(cover, "stl_avoid") - recalls(cover, "stl")).mean())
        old = float((recalls(doc, "stl_avoid") - recalls(doc, "stl")).mean())
        rows.append({"family": fam, "budget": budget, "new": new,
                     "sweep": old, "diff": new - old})
    return rows


def avoid_weight_sweep() -> list[dict]:
    """The avoidance-weight demonstration, if experiments/10 has been run.

    Reads only the artefacts this package writes -- ``avoidw_<fam>_b<bud>_
    w<WWW>.json`` -- and takes the weight from *inside* each file rather than
    from its name.  The glob is deliberately narrow: ``results/`` also holds
    avoidance artefacts from other campaigns under a different naming scheme,
    and those are not this experiment.

    Each row carries COVERAGE at one policy and the UNINFORMATIVE rung of the
    same cell, which is computed from the ``mt``/``q0`` pair and so cannot
    depend on the policy at all.
    """
    rows = []
    strict: dict[tuple[str, int], float] = {}
    for cover in sorted(RESULTS.glob("coverage_*_b*.json")):
        doc = load(cover)
        key = (str(doc["family"]), int(doc["budget"]))
        strict[key] = float((recalls(doc, "stl_avoid")
                             - recalls(doc, "stl")).mean())
    seen: set[tuple[str, int]] = set()
    for path in sorted(RESULTS.glob("avoidw_*_b*_w[0-9][0-9][0-9].json")):
        doc = load(path)
        fam, budget = str(doc["family"]), int(doc["budget"])
        weight = doc["avoid_weight"]
        if weight is None:
            continue
        q0 = RESULTS / f"sdrefu_{fam}_b{budget}_q0.json"
        if not q0.exists() or (fam, budget) not in strict:
            print(f"  skipping {path.name}: no matching q0 or coverage cell")
            continue
        q0doc = load(q0)
        unin = float((recalls(q0doc, "mt") - recalls(q0doc, "stl")).mean())
        if (fam, budget) not in seen:
            seen.add((fam, budget))
            rows.append({"family": fam, "budget": budget, "policy": "strict",
                         "avoid_weight": None, "coverage": strict[(fam, budget)],
                         "acquisition": unin - strict[(fam, budget)],
                         "uninformative": unin})
        cov = float((recalls(doc, "stl_avoid") - recalls(doc, "stl")).mean())
        rows.append({"family": fam, "budget": budget,
                     "policy": f"W={float(weight):.2f}",
                     "avoid_weight": float(weight), "coverage": cov,
                     "acquisition": unin - cov, "uninformative": unin})
    rows.sort(key=lambda r: (r["family"], r["budget"],
                             -1.0 if r["avoid_weight"] is None
                             else r["avoid_weight"]))
    return rows


def main() -> None:
    cells = discover()
    if not cells:
        raise SystemExit("no complete cells found; "
                         "run experiments/09_coverage_arm.sh first")
    families = sorted({fam for fam, _ in cells})

    # --- the verified run class, and the two classes checked against each
    #     other campaign by campaign ------------------------------------------
    verified, cross_audit = verified_recalls()
    set_ladder(bool(cross_audit["has_uninformative_arm"]))
    if cross_audit["has_uninformative_arm"]:
        print(f"verified ladder: {len(PRIMARY)} rungs, uninformative arm "
              "present (rank correlation with the measured column at most "
              f"{cross_audit['max_uninformative_correlation']:.4f})")
    else:
        print(f"verified ladder: {len(PRIMARY)} rungs; the crossed artefacts "
              "carry no uninformative arm, so the lower two rungs stay "
              "combined and their split stays legacy")
    missing = [k for k in cells if k not in verified]
    if missing:
        raise SystemExit(
            "the crossed control is missing cells the legacy set has: "
            + ", ".join(f"{f} b{b}" for f, b in sorted(missing)))

    # --- sanity: value-free arms do not move with the auxiliary responses ---
    worst_vf = check_value_free()
    print("value-free arms across the family sweep's q1/q0 pair:")
    for arm, w in worst_vf.items():
        print(f"  {arm:<10s} max |q1 - q0| = {w:.4g} recall points")
    if max(worst_vf.values()) != 0.0:
        raise SystemExit(
            "internal validity FAILED: a value-free arm moved when the "
            "auxiliary responses were randomized, so stl_avoid cannot stand "
            "for all three conditions at once")

    # --- per-cell components ------------------------------------------------
    leg_cell = {key: components(paths) for key, paths in sorted(cells.items())}
    ver_cell = {key: verified_components(verified[key])
                for key in sorted(cells)}

    # The two run classes share their single-task baseline and their measured
    # multi-task arm exactly, which is what makes the migration a change of
    # null and not a change of experiment.  Asserted per campaign rather than
    # in the mean: a mean can agree while the series behind it does not.
    shared = {"stl": 0.0, "measured": 0.0}
    for key in sorted(cells):
        base = recalls(load(cells[key]["cover"]), "stl")
        real = recalls(load(cells[key]["real"]), "mt")
        shared["stl"] = max(shared["stl"],
                            float(np.abs(base - verified[key]["stl"]).max()))
        shared["measured"] = max(
            shared["measured"],
            float(np.abs(real - verified[key]["MM"]).max()))
    print("\nlegacy against verified, per campaign (arms the two classes "
          "share):")
    for label, w in shared.items():
        print(f"  {label:<9s} max |difference| = {w:.4g} recall points")
    if max(shared.values()) != 0.0:
        raise SystemExit(
            "the two run classes disagree on an arm they share; the "
            "decomposition cannot be migrated by swapping the null alone")

    # Additivity, asserted rather than trusted, at every level that is claimed.
    worst_add = {}
    for label, (parts, whole, source) in {
            "primary 2-way (verified)": (PRIMARY, "total", ver_cell),
            "legacy 3-way": (LEGACY_PRIMARY, "total", leg_cell),
            "sub-split of the uninformative rung": (SUB, "uninformative",
                                                    leg_cell),
    }.items():
        w = 0.0
        for comp in source.values():
            w = max(w, float(np.abs(sum(comp[c] for c in parts)
                                    - comp[whole]).max()))
        worst_add[label] = w
        if w > 1e-9:
            raise SystemExit(
                f"additivity FAILED for {label}: residual up to {w:.4g} points")
    print(f"\nadditivity over {len(ver_cell)} cells (tolerance 1e-9):")
    for label, w in worst_add.items():
        print(f"  {label:<38} max residual {w:.3g} points")

    # --- family level: average the two budgets within a family --------------
    def by_family(per_cell, keys):
        values, arrays = {}, {}
        for fam in families:
            ks = [k for k in per_cell if k[0] == fam]
            values[fam] = {c: float(np.mean([per_cell[k][c].mean()
                                             for k in ks])) for c in keys}
            # Pooled campaigns, for a per-family interval on the total.  The
            # repeats are independent draws; the targets within a family share
            # a library, so this interval assumes the same exchangeability the
            # campaign artefacts already assume for their own delta_sem.
            arrays[fam] = {c: np.concatenate([per_cell[k][c] for k in ks])
                           for c in keys}
        return values, arrays

    fam_values, fam_arrays = by_family(ver_cell, ALL_ROWS)
    leg_values, _ = by_family(leg_cell, LEGACY_ALL)

    cell_keys = sorted(ver_cell)
    across = {c: np.asarray([fam_values[f][c] for f in families])
              for c in ALL_ROWS}
    leg_across = {c: np.asarray([leg_values[f][c] for f in families])
                  for c in LEGACY_ALL}
    per_cell_means = {c: np.asarray([ver_cell[k][c].mean() for k in cell_keys])
                      for c in ALL_ROWS}
    leg_cell_means = {c: np.asarray([leg_cell[k][c].mean() for k in cell_keys])
                      for c in LEGACY_ALL}
    leg_total_mean = float(leg_across["total"].mean())

    # Primary and secondary inference, in the audit's conventions.
    SRC = ("results/crossed_auxiliary_v1/full "
           f"(code_hash {cross_audit['code_hash'][:12]})")
    LEG_SRC = "coverage_*, winleak_*, sdrefu_*_q0, sdrefu_*_shuf (legacy)"
    fam_stat = {c: stat(across[c], unit="protein family", name=camel(c),
                        source=SRC, note=GLOSS[c])
                for c in ALL_ROWS}
    cell_stat = {c: stat(per_cell_means[c], unit="configuration",
                         name=camel(c) + "Cell", source=SRC,
                         note="secondary figure: two budgets on one family "
                              "are not independent")
                 for c in ALL_ROWS}
    leg_stat = {c: stat(leg_across[c], unit="protein family", name=camel(c),
                        source=LEG_SRC, note=GLOSS[c] + "; " + LEGACY_NOTE)
                for c in LEGACY_ALL}
    leg_cell_stat = {c: stat(leg_cell_means[c], unit="configuration",
                             name=camel(c) + "Cell", source=LEG_SRC,
                             note="secondary figure; " + LEGACY_NOTE)
                     for c in LEGACY_ALL}

    total_mean = float(across["total"].mean())
    total_ok = clearly_positive(across["total"])

    # The three rungs are the crossed control's own contrasts, so they must
    # equal what its summarizer publishes.  Checked against that summary
    # rather than against the generated macros: this is the guarantee that
    # Section 3.1 and the decomposition cannot drift back into quoting two
    # numbers for one quantity, which is the defect this script was migrated
    # to fix, and a check against a .tex file would only compare two
    # renderings of the same mistake.
    summary_path = CROSSED / "summary.json"
    if summary_path.exists():
        published = load(summary_path)["estimates"]
        pairs = [("total", "measured_gain"), ("unpaired", "permuted_gain"),
                 ("pairing", "primary")]
        if cross_audit["has_uninformative_arm"]:
            pairs += [("uninformative", "uninformative_gain"),
                      ("distribution", "distribution_gain")]
        checked = []
        for rung, contrast in pairs:
            if contrast not in published:
                raise SystemExit(
                    f"the crossed control publishes no {contrast}, but its "
                    f"artefacts carry the arms {PRETTY[rung]} is built from; "
                    "re-run scripts/summarize_crossed_auxiliary.py")
            theirs = float(published[contrast]["mean"])
            ours = float(across[rung].mean())
            if abs(theirs - ours) > 5e-7:
                raise SystemExit(
                    f"{PRETTY[rung]} is {ours:+.6f} here but the crossed "
                    f"control publishes {contrast} as {theirs:+.6f}; the "
                    "decomposition and Section 3.1 would disagree")
            checked.append(contrast)
        print("\nrungs agree with the crossed control's published contrasts ("
              + ", ".join(checked) + ")")

    # --- percentages of the total, with an interval -------------------------
    fam_pct_ok = {f: clearly_positive(fam_arrays[f]["total"]) for f in families}
    n_pct_families = sum(fam_pct_ok.values())
    agg_pct: dict[str, float | None] = {}
    med_pct: dict[str, float | None] = {}
    pct_gap: dict[str, float | None] = {}
    pct_ci: dict[str, dict | None] = {}
    for c in PRIMARY + EXTRA:
        agg_pct[c] = (100.0 * across[c].mean() / total_mean
                      if total_ok else None)
        each = [100.0 * fam_values[f][c] / fam_values[f]["total"]
                for f in families if fam_pct_ok[f]]
        med_pct[c] = float(np.median(each)) if each else None
        pct_ci[c] = (share_interval(across[c], across["total"])
                     if total_ok else None)
    # Once the uninformative arm exists, LEGACY_SPLIT names two rungs the
    # verified ladder also carries. The shared share dicts follow the
    # verified ladder; the legacy values of those same rungs live in
    # leg_pct and leg_med below and are printed only in the legacy block.
    for c in LEGACY_SPLIT + SUB:
        if c in PRIMARY + EXTRA:
            continue
        agg_pct[c] = (100.0 * leg_across[c].mean() / leg_total_mean
                      if total_ok else None)
        each = [100.0 * leg_values[f][c] / leg_values[f]["total"]
                for f in families if fam_pct_ok[f]]
        med_pct[c] = float(np.median(each)) if each else None
        pct_ci[c] = None
    for c in dict.fromkeys(PRIMARY + EXTRA + LEGACY_SPLIT + SUB):
        pct_gap[c] = (None if agg_pct[c] is None or med_pct[c] is None
                      else abs(agg_pct[c] - med_pct[c]))

    # The legacy block's own shares.  Pairing and Total appear in both
    # ladders, and their shares are not the same number in each: taking the
    # verified share into a legacy row is exactly the mixing this migration
    # exists to remove, so the legacy rows are divided by the legacy total.
    leg_pct: dict[str, float | None] = {}
    leg_med: dict[str, float | None] = {}
    for c in LEGACY_ALL:
        leg_pct[c] = (100.0 * leg_across[c].mean() / leg_total_mean
                      if total_ok else None)
        each = [100.0 * leg_values[f][c] / leg_values[f]["total"]
                for f in families if fam_pct_ok[f]]
        leg_med[c] = float(np.median(each)) if each else None

    ci = pct_ci["pairing"]
    share_note = pairing_share_note(
        agg_pct["pairing"],
        None if ci is None else ci["lo"],
        None if ci is None else ci["hi"],
        {c: fam_stat[c] for c in PRIMARY if c != "pairing"})

    # --- stdout -------------------------------------------------------------
    print(f"\n{len(families)} families, {len(ver_cell)} cells: "
          + ", ".join(f"{f}({sum(1 for k in ver_cell if k[0] == f)})"
                      for f in families))
    print(f"verified source: {cross_audit['checkpoints']} checkpoints, one "
          f"code hash {cross_audit['code_hash'][:12]}, permutation scope "
          f"{cross_audit['permutation_scope']}")
    lo, hi = interval(across["total"])
    print(f"\ntotal multitask gain: {total_mean:+.2f} points, 95% CI "
          f"[{lo:+.2f},{hi:+.2f}] over {len(families)} families -- "
          f"{'clearly positive' if total_ok else 'NOT clearly positive'}")
    if not total_ok:
        print("  percentages suppressed at the aggregate level for that reason")

    head = (f"{'component':<24}{'points':>9}{'95% CI':>20}{'p':>8}"
            f"{'signs':>8}{'% tot':>9}{'med %':>8}")

    def block(title, rows, stats, shares, medians):
        print("\n" + "=" * 86)
        print(title)
        print("=" * 86)
        print(head)
        print("-" * len(head))
        for c in rows:
            f_ = fmt(stats[c])
            if c == "total":
                a = m = "100.0" if total_ok else "--"
            else:
                a = (f"{shares[c]:+.1f}" if shares.get(c) is not None
                     else "--")
                m = (f"{medians[c]:+.1f}" if medians.get(c) is not None
                     else "--")
            print(f"{PRETTY[c]:<24}{f_[''].strip('$'):>9}"
                  f"{f_['Ci'].replace('$', ''):>20}{f_['P']:>8}"
                  f"{f_['Positive']:>8}{a:>9}{m:>8}")

    block("PRIMARY LADDER (verified) -- unit: protein family (n = %d), "
          "signed-rank floor %.6f" % (fam_stat["total"]["n"],
                                      fam_stat["total"]["p_floor"]),
          ALL_ROWS, fam_stat, agg_pct, med_pct)

    print("\nSECONDARY -- unit: configuration (n = %d), floor %.6f; "
          "two budgets on one" % (cell_stat["total"]["n"],
                                  cell_stat["total"]["p_floor"]))
    print("family share a library and a pool, so these are not independent "
          "observations.")
    print(head)
    print("-" * len(head))
    for c in ALL_ROWS:
        f_ = fmt(cell_stat[c])
        print(f"{PRETTY[c]:<24}{f_[''].strip('$'):>9}"
              f"{f_['Ci'].replace('$', ''):>20}{f_['P']:>8}"
              f"{f_['Positive']:>8}{'':>9}{'':>8}")

    # Where the two units disagree about whether a rung excludes zero, the
    # primary one governs.  Pooling two budgets per family cannot create
    # evidence about a new protein family, so a rung that only clears zero at
    # n=14 has been helped by the non-independence, not by more information.
    disagree = []
    for c in ALL_ROWS:
        f_lo, f_hi = fam_stat[c]["ci95"]
        c_lo, c_hi = cell_stat[c]["ci95"]
        if (f_lo <= 0.0 <= f_hi) != (c_lo <= 0.0 <= c_hi):
            disagree.append(c)
    if disagree:
        print("\nPRIMARY/SECONDARY DISAGREEMENT on excluding zero: "
              + ", ".join(PRETTY[c] for c in disagree))
        print("  The family-level result governs.  Two budgets on one family "
              "are not two\n  observations of a new protein family, so an "
              "interval that only clears zero\n  at n=14 reflects the pooling, "
              "not added evidence.  Report these rungs as\n  indistinguishable "
              "from zero.")

    # --- what the migration cost, rung by rung ------------------------------
    print("\n" + "=" * 86)
    print("PROVENANCE MIGRATION -- legacy run class against verified")
    print("=" * 86)
    print(f"  {'rung':<22}{'legacy':>9}{'verified':>10}{'diff':>9}   "
          f"{'legacy CI':<19}{'verified CI':<19}")
    migration = {}
    legacy_unpaired_across = (leg_across["uninformative"]
                              + leg_across["distribution"])
    # Every rung both ladders carry. UNINFORMATIVE and DISTRIBUTION enter
    # only once the verified ladder has them, and then their legacy
    # counterpart is the rung of the same name rather than a combination.
    rungs = (("total", "pairing", "distribution", "uninformative", "unpaired")
             if "uninformative" in PRIMARY else ("total", "pairing", "unpaired"))
    for c in rungs:
        v = fam_stat[c]
        if c == "unpaired":
            # The legacy counterpart of UNPAIRED is its two lower rungs
            # together: D(shuf) = UNINFORMATIVE + DISTRIBUTION.
            l_ = stat(legacy_unpaired_across, unit="protein family",
                      name="LegacyUnpaired", source=LEG_SRC,
                      note="uninformative + distribution")
        else:
            l_ = leg_stat[c]
        migration[c] = {"legacy": l_, "verified": v,
                        "difference": v["estimate"] - l_["estimate"]}
        print(f"  {PRETTY[c]:<22}{l_['estimate']:>+9.4f}{v['estimate']:>+10.4f}"
              f"{v['estimate'] - l_['estimate']:>+9.4f}   "
              f"[{l_['ci95'][0]:+.2f},{l_['ci95'][1]:+.2f}]{'':<6}"
              f"[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]")
    print("\n  per family, verified minus legacy, in points:")
    print(f"  {'family':<11}" + "".join(
        f"{PRETTY[c][:9]:>11}" for c in ("pairing", "unpaired", "total")))
    fam_migration = {}
    for f in families:
        legacy_unpaired = (leg_values[f]["uninformative"]
                           + leg_values[f]["distribution"])
        diffs = {"pairing": fam_values[f]["pairing"] - leg_values[f]["pairing"],
                 "unpaired": fam_values[f]["unpaired"] - legacy_unpaired,
                 "total": fam_values[f]["total"] - leg_values[f]["total"]}
        for c in LEGACY_SPLIT:
            if c in PRIMARY:
                diffs[c] = fam_values[f][c] - leg_values[f][c]
        fam_migration[f] = {"legacy": {"pairing": leg_values[f]["pairing"],
                                       "unpaired": legacy_unpaired,
                                       "total": leg_values[f]["total"],
                                       **{c: leg_values[f][c]
                                          for c in LEGACY_SPLIT}},
                            "verified": {c: fam_values[f][c]
                                         for c in ALL_ROWS},
                            "difference": diffs}
        print(f"  {f:<11}" + "".join(f"{diffs[c]:>+11.4f}"
                                     for c in ("pairing", "unpaired", "total")))
    # The largest single family move, over every rung the two ladders share
    # rather than over the pairing rung alone: the claim the manuscript makes
    # is about the ladder, so the number behind it has to be too.
    shift_rungs = tuple(r for r in rungs if r != "total")
    worst_fam, worst_rung = max(
        ((f, r) for f in families for r in shift_rungs),
        key=lambda fr: abs(fam_migration[fr[0]]["difference"][fr[1]]))
    worst_shift = fam_migration[worst_fam]["difference"][worst_rung]
    # Families whose rung changes sign under the change of null. A rung that
    # cannot hold its sign per family is not one to promote, however steady
    # its mean looks.
    sign_flips = {r: sum(1 for f in families
                         if (fam_migration[f]["verified"][r] > 0)
                         != (fam_migration[f]["legacy"][r] > 0))
                  for r in shift_rungs}
    print(f"\n  largest per-family move over every shared rung: {worst_fam} "
          f"{PRETTY[worst_rung].lower()} {worst_shift:+.2f} points, against "
          f"an\n  aggregate move of "
          f"{migration[worst_rung]['difference']:+.2f}.  The family-level "
          "differences partly cancel,\n  so the aggregate agreement is not "
          "evidence that the two nulls agree per family.")
    print("  families whose rung changes sign under the new null: "
          + ", ".join(f"{PRETTY[r].lower()} {n}/{len(families)}"
                      for r, n in sign_flips.items()))

    # --- the share, and whether it carries an interval ----------------------
    print("\n" + "=" * 86)
    print("PAIRING AS A SHARE OF THE TOTAL")
    print("=" * 86)
    if ci is None:
        print("  not reportable: the total is not clearly positive, or a "
              "resample can put the denominator through zero")
    else:
        print(f"  point {ci['point']:+.1f}%   family-wise median "
              f"{med_pct['pairing']:+.1f}%")
        print(f"  bootstrap 95% [{ci['lo']:+.1f}%, {ci['hi']:+.1f}%] over "
              f"{ci['resamples']} resamples of the {len(families)} families, "
              "numerator and\n  denominator drawn together")
        print(f"  width {ci['hi'] - ci['lo']:.1f} points; resample range "
              f"[{ci['min']:+.1f}%, {ci['max']:+.1f}%]; "
              f"{ci['fraction_above_100']:.1%} of resamples above 100%")
        if ci["includes_100"]:
            print("  the interval INCLUDES 100%, so the share is not "
                  "distinguishable from the whole of the\n  gain.  That is the "
                  "same statement as the unpaired rung being indistinguishable"
                  "\n  from zero, which it is.")
    print(f"\n  derived share note:\n    {share_note}")

    print(f"\npercentages: '% tot' = mean component / mean total; 'med %' = "
          f"family-wise median over the {n_pct_families} of {len(families)} "
          "families whose own total is clearly positive. Shares are signed and "
          "unclipped.")
    for c in PRIMARY:
        if pct_gap[c] is not None and pct_gap[c] > PCT_DISAGREEMENT_FLAG:
            print(f"  FLAG {PRETTY[c]}: aggregate {agg_pct[c]:+.1f}% and "
                  f"median {med_pct[c]:+.1f}% disagree by {pct_gap[c]:.1f} "
                  "points; the families do not share one split")

    print("\nper-family components (points, averaged over the two budgets):")
    print(f"{'family':<11}" + "".join(f"{PRETTY[c][:13]:>15}" for c in ALL_ROWS)
          + f"{'total>0':>9}")
    for f in families:
        print(f"{f:<11}" + "".join(f"{fam_values[f][c]:>+15.2f}"
                                   for c in ALL_ROWS)
              + f"{'yes' if fam_pct_ok[f] else 'no':>9}")

    print("\nsign of each rung across families:")
    for c in PRIMARY:
        pos = [f for f in families if fam_values[f][c] > 0]
        neg = [f for f in families if fam_values[f][c] < 0]
        note = "consistent" if not pos or not neg else "INCONSISTENT"
        print(f"  {PRETTY[c]:<24}{len(pos)}+ / {len(neg)}-  {note}"
              + ("" if note == "consistent"
                 else f"  (+: {','.join(pos)}; -: {','.join(neg)})"))

    # --- legacy three-way split, kept because nothing verified replaces it --
    block("LEGACY THREE-WAY SPLIT -- no verified counterpart exists",
          LEGACY_ROWS, leg_stat, leg_pct, leg_med)
    print("\n" + LEGACY_NOTE)

    # --- supplementary sub-split -------------------------------------------
    print("\n" + "=" * 86)
    print("SUPPLEMENTARY (legacy) -- sub-split of the uninformative rung, "
          "strict avoidance policy")
    print("=" * 86)
    print(SUBSPLIT_CAVEAT)
    print()
    print(head)
    print("-" * len(head))
    for c in SUB + ("uninformative",):
        f_ = fmt(leg_stat[c])
        a = f"{leg_pct[c]:+.1f}" if leg_pct.get(c) is not None else "--"
        m = f"{leg_med[c]:+.1f}" if leg_med.get(c) is not None else "--"
        print(f"{PRETTY[c]:<24}{f_[''].strip('$'):>9}"
              f"{f_['Ci'].replace('$', ''):>20}{f_['P']:>8}"
              f"{f_['Positive']:>8}{a:>9}{m:>8}")

    aw = avoid_weight_sweep()
    print("\nSUPPLEMENTARY -- avoidance weight demonstration:")
    if not aw:
        print("  no avoidw_* artefacts; run experiments/14_avoid_weight.sh")
    else:
        print(f"  {'cell':<12}{'policy':<9}{'Coverage':>10}{'Acquisition':>13}"
              f"{'sum = Uninformative':>21}")
        last = None
        for r in aw:
            key = f"{r['family']} b{r['budget']}"
            print(f"  {key if key != last else '':<12}{r['policy']:<9}"
                  f"{r['coverage']:>+10.2f}{r['acquisition']:>+13.2f}"
                  f"{r['uninformative']:>+21.2f}")
            last = key
        for fam, budget in sorted({(r["family"], r["budget"]) for r in aw}):
            sub = [r for r in aw if r["family"] == fam and r["budget"] == budget]
            spread = max(r["coverage"] for r in sub) - min(r["coverage"]
                                                           for r in sub)
            usp = max(r["uninformative"] for r in sub) - min(
                r["uninformative"] for r in sub)
            signs = {np.sign(round(r["coverage"], 6)) for r in sub}
            print(f"  {fam} b{budget}: coverage spans {spread:.2f} points "
                  f"across policies"
                  + (" and CHANGES SIGN" if len({s for s in signs if s}) > 1
                     else "")
                  + f"; the uninformative rung spans {usp:.2f}")

    rows = cross_check(cells)
    print("\ncross-check of D_avoid against results/family_sweep "
          "(same design, history and budget):")
    worst_cc = None
    if not rows:
        print("  no overlapping cells")
    else:
        print(f"  {'family':<11}{'budget':>7}{'new':>9}{'sweep':>9}{'diff':>9}")
        for r in rows:
            print(f"  {r['family']:<11}{r['budget']:>7}{r['new']:>+9.2f}"
                  f"{r['sweep']:>+9.2f}{r['diff']:>+9.2f}")
        worst_cc = max(abs(r["diff"]) for r in rows)
        print(f"  worst |diff| = {worst_cc:.3f} recall points "
              f"({'within' if worst_cc <= CROSS_CHECK_BAR else 'ABOVE'} the "
              f"{CROSS_CHECK_BAR:.0f}-point comparability bar)")

    # --- macros -------------------------------------------------------------
    lines = [
        "% Generated by scripts/decompose_gain.py; do not edit.",
        "% The primary rungs come from results/crossed_auxiliary_v1/, whose",
        "% permutation is taken within each observed history.  The",
        "% uninformative, distribution, coverage and acquisition rungs have",
        "% no counterpart there and still come from the legacy campaign",
        "% artefacts; each is emitted under a \\gainLegacy... name as well, so",
        "% which run class a number came from is visible in this file.",
    ]
    for c in ALL_ROWS:
        for suffix, text in fmt(fam_stat[c]).items():
            lines.append(f"\\newcommand{{\\gain{camel(c)}{suffix}}}{{{text}}}")
        for suffix, text in fmt(cell_stat[c]).items():
            lines.append(
                f"\\newcommand{{\\gain{camel(c)}Cell{suffix}}}{{{text}}}")
        if c == "total":
            value = median = "$100.0$" if total_ok else "--"
        else:
            value = pct(across[c].mean(), total_mean, total_ok)
            median = "--" if med_pct[c] is None else f"${med_pct[c]:+.1f}$"
        lines.append(f"\\newcommand{{\\gain{camel(c)}Pct}}{{{value}}}")
        lines.append(f"\\newcommand{{\\gain{camel(c)}PctMedian}}{{{median}}}")
    # The legacy rungs keep their historical macro names, so the manuscript
    # builds while its prose is being updated, and gain a \gainLegacy... alias
    # that names the run class at the point of use.
    for c in LEGACY_SPLIT + SUB:
        owned = c in PRIMARY + EXTRA
        for suffix, text in fmt(leg_stat[c]).items():
            if not owned:
                lines.append(
                    f"\\newcommand{{\\gain{camel(c)}{suffix}}}{{{text}}}")
            lines.append(
                f"\\newcommand{{\\gainLegacy{camel(c)}{suffix}}}{{{text}}}")
        for suffix, text in fmt(leg_cell_stat[c]).items():
            if not owned:
                lines.append(
                    f"\\newcommand{{\\gain{camel(c)}Cell{suffix}}}{{{text}}}")
            lines.append(
                f"\\newcommand{{\\gainLegacy{camel(c)}Cell{suffix}}}"
                f"{{{text}}}")
        value = pct(leg_across[c].mean(), leg_total_mean, total_ok)
        median = "--" if leg_med[c] is None else f"${leg_med[c]:+.1f}$"
        if not owned:
            lines.append(f"\\newcommand{{\\gain{camel(c)}Pct}}{{{value}}}")
            lines.append(
                f"\\newcommand{{\\gain{camel(c)}PctMedian}}{{{median}}}")
        lines.append(f"\\newcommand{{\\gainLegacy{camel(c)}Pct}}{{{value}}}")
        lines.append(
            f"\\newcommand{{\\gainLegacy{camel(c)}PctMedian}}{{{median}}}")
    # The legacy values of the rungs the migration moved, so the supplement
    # can state what changed without a number typed by hand.
    for c in ("pairing", "total"):
        for suffix, text in fmt(leg_stat[c]).items():
            lines.append(
                f"\\newcommand{{\\gainLegacy{camel(c)}{suffix}}}{{{text}}}")
    # One shift macro per rung the two ladders share, so a sentence naming
    # what the change of null cost never carries a typed literal.
    for c in rungs:
        lines.append("\\newcommand{\\gainLegacy%sShift}{$%+.2f$}"
                     % (camel(c), migration[c]["difference"]))
        lines.append("\\newcommand{\\gain%sNullShift}{$%+.2f$}"
                     % (camel(c), migration[c]["difference"]))
    for c, n in sign_flips.items():
        lines.append("\\newcommand{\\gain%sSignFlips}{%d}" % (camel(c), n))
    lines.append("\\newcommand{\\gainMaxFamilyNullShift}{$%.2f$}"
                 % abs(worst_shift))
    lines.append("\\newcommand{\\gainMaxFamilyNullShiftRung}{%s}"
                 % PRETTY[worst_rung].lower())
    # The permutation table reports MtGvalueShuf, which is this script's
    # legacy pairing rung computed by another generator from the same legacy
    # records. The two agreed to the reported precision before the
    # decomposition moved to the verified artefacts, so a reader meeting
    # +12.16 and +12.01 in one document is owed the reason. The gap is
    # emitted here and checked against that generator's own output, so the
    # explanation cannot outlive the agreement it explains.
    perm_path = RESULTS / "family_inference_audit.json"
    gap = migration["pairing"]["difference"]
    if perm_path.exists():
        recs = load(perm_path)
        recs = recs["records"] if isinstance(recs, dict) else recs
        shuf = next((r for r in recs
                     if isinstance(r, dict) and r.get("name") == "MtGvalueShuf"),
                    None)
        if shuf is not None:
            theirs = float(shuf["estimate"])
            ours = float(leg_stat["pairing"]["estimate"])
            if abs(theirs - ours) > 5e-7:
                raise SystemExit(
                    f"the permutation table publishes MtGvalueShuf as "
                    f"{theirs:+.6f} but the legacy pairing rung here is "
                    f"{ours:+.6f}; they are the same quantity and the "
                    "caption explaining their gap would be wrong")
            gap = fam_stat["pairing"]["estimate"] - theirs
    lines.append("\\newcommand{\\permVsPairingGap}{$%.2f$}" % abs(gap))
    for suffix, text in fmt(migration["unpaired"]["legacy"]).items():
        lines.append(f"\\newcommand{{\\gainLegacyUnpaired{suffix}}}{{{text}}}")
    # (the unpaired shift is emitted with every other rung's, above)
    lines.append("\\newcommand{\\gainFamilies}{%d}" % len(families))
    lines.append("\\newcommand{\\gainCells}{%d}" % len(ver_cell))
    lines.append("\\newcommand{\\gainPctFamilies}{%d}" % n_pct_families)
    lines.append("\\newcommand{\\gainAdditivityResidual}{%.0e}"
                 % max(max(worst_add.values()), 1e-16))
    lines.append("\\newcommand{\\gainSubsplitCaveat}{%s}" % SUBSPLIT_CAVEAT)
    lines.append("\\newcommand{\\gainLegacyNote}{%s}" % LEGACY_NOTE)
    lines.append("\\newcommand{\\gainPairingShareNote}{%s}" % share_note)
    lines.append("\\newcommand{\\gainVerifiedCheckpoints}{%d}"
                 % cross_audit["checkpoints"])
    lines.append("\\newcommand{\\gainVerifiedCodeHash}{%s}"
                 % cross_audit["code_hash"][:12])
    lines.append("\\newcommand{\\gainWorstFamilyShift}{$%+.2f$}"
                 % fam_migration[worst_fam]["difference"]["pairing"])
    lines.append("\\newcommand{\\gainWorstFamilyShiftName}{%s}"
                 % ("PI3K" if worst_fam == "pi3k" else worst_fam.upper()))
    if ci is not None:
        lines.append("\\newcommand{\\gainPairingPctCi}{$[%+.1f,%+.1f]$}"
                     % (ci["lo"], ci["hi"]))
        lines.append("\\newcommand{\\gainPairingPctCiIncludesHundred}{%s}"
                     % ("yes" if ci["includes_100"] else "no"))
        lines.append("\\newcommand{\\gainPairingPctResamples}{%d}"
                     % ci["resamples"])
    if aw:
        spread = max(abs(max(r["coverage"] for r in aw if r["family"] == f)
                         - min(r["coverage"] for r in aw if r["family"] == f))
                     for f in {r["family"] for r in aw})
        lines.append("\\newcommand{\\gainAvoidWeightSpread}{$%.2f$}" % spread)
    if worst_cc is not None:
        lines.append("\\newcommand{\\gainAvoidCrossCheck}{$%.2f$}" % worst_cc)
    OUT_MACROS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_macros = sum(1 for line in lines if line.startswith("\\newcommand"))
    print(f"\nwrote {OUT_MACROS.relative_to(ROOT)} ({n_macros} macros)")

    # --- primary table ------------------------------------------------------
    tab = ["% Generated by scripts/decompose_gain.py; do not edit.",
           "% Primary ladder, from results/crossed_auxiliary_v1/: every rung",
           "% uses the same model and acquisition policy, and the rungs differ",
           "% only in whether the auxiliary responses sit on the compounds",
           "% they were measured on.  Shares are signed and unclipped; the",
           "% macro \\gainPairingShareNote carries the derived caveat.",
           "\\begin{tabular}{llrrrrr}", "\\toprule",
           ("Component & Adds & Points & 95\\% CI & $p$ & Sign & "
            "\\% of total \\\\"),
           "\\midrule",
           ("\\multicolumn{7}{l}{\\textit{Primary: %d protein families, "
            "signed-rank floor %.3f}} \\\\" % (fam_stat["total"]["n"],
                                               fam_stat["total"]["p_floor"]))]
    for c in PRIMARY:
        f_ = fmt(fam_stat[c])
        tab.append(f"{PRETTY[c]} & {GLOSS[c]} & {f_['']} & {f_['Ci']} & "
                   f"{f_['P']} & {f_['Positive']} & "
                   f"{pct(across[c].mean(), total_mean, total_ok)} \\\\")
    f_ = fmt(fam_stat["total"])
    tab += ["\\cmidrule(lr){1-7}",
            f"{PRETTY['total']} & {GLOSS['total']} & {f_['']} & {f_['Ci']} & "
            f"{f_['P']} & {f_['Positive']} & "
            f"{'$100.0$' if total_ok else '--'} \\\\",
            "\\midrule",
            ("\\multicolumn{7}{l}{\\textit{Secondary: %d configurations, floor "
             "%.6f; two budgets on one family are not independent}} \\\\"
             % (cell_stat["total"]["n"], cell_stat["total"]["p_floor"]))]
    for c in ALL_ROWS:
        f_ = fmt(cell_stat[c])
        tab.append(f"{PRETTY[c]} & & {f_['']} & {f_['Ci']} & {f_['P']} & "
                   f"{f_['Positive']} & \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    OUT_TABLE.write_text("\n".join(tab) + "\n", encoding="utf-8")
    print(f"wrote {OUT_TABLE.relative_to(ROOT)}")

    # --- compact variant, for the main text ---------------------------------
    # The full table above overflows \linewidth in the LLNCS main text by
    # about 70pt and costs a page, against a hard 10-page limit. This drops
    # the two widest things -- the `Adds` glosses and the secondary block --
    # which the surrounding prose already carries, and keeps six columns.
    #
    # The house convention is a bare tabular, with `\centering\small`
    # supplied by the `table` float that inputs it (see how the supplement
    # wraps table_design and table_permutation). This file is the exception
    # on purpose: in paper.tex the decomposition table is inputted bare into
    # running text, with no float and no wrapper to carry the size. The
    # `\small` therefore sits here, inside a group so it cannot leak into the
    # paragraph that follows, and it is harmless if the table is later moved
    # into a float that sets `\small` itself.
    main_tab = ["% Generated by scripts/decompose_gain.py; do not edit.",
                "% Compact variant for the main text: no `Adds` column and no",
                "% secondary block, so it fits \\linewidth. The full version,",
                "% with both, is table_gaindecomp.tex and belongs in the",
                "% supplement.  The share column carries its own interval;",
                "% \\gainPairingShareNote states what that interval implies.",
                "{\\small",
                "\\begin{tabular}{lrrrrr}", "\\toprule",
                "Component & Points & 95\\% CI & $p$ & Sign & \\% of total \\\\",
                "\\midrule"]
    for c in PRIMARY:
        f_ = fmt(fam_stat[c])
        share = pct(across[c].mean(), total_mean, total_ok)
        if c == "pairing" and ci is not None:
            share += f" \\, {{\\scriptsize $[{ci['lo']:+.1f},{ci['hi']:+.1f}]$}}"
        main_tab.append(f"{PRETTY[c]} & {f_['']} & {f_['Ci']} & {f_['P']} & "
                        f"{f_['Positive']} & {share} \\\\")
    f_ = fmt(fam_stat["total"])
    main_tab += ["\\cmidrule(lr){1-6}",
                 f"{PRETTY['total']} & {f_['']} & {f_['Ci']} & {f_['P']} & "
                 f"{f_['Positive']} & "
                 f"{'$100.0$' if total_ok else '--'} \\\\",
                 "\\bottomrule", "\\end{tabular}", "}"]
    OUT_TABLE_MAIN.write_text("\n".join(main_tab) + "\n", encoding="utf-8")
    print(f"wrote {OUT_TABLE_MAIN.relative_to(ROOT)}")

    # --- per-family table ---------------------------------------------------
    fam_tab = ["% Generated by scripts/decompose_gain.py; do not edit.",
               "% Verified rungs above the rule, legacy sub-splits below it.",
               "\\begin{tabular}{l" + "r" * (len(families) + 1) + "}",
               "\\toprule",
               "Component & " + " & ".join(
                   ("PI3K" if f == "pi3k" else f.upper()) for f in families)
               + " & Mean \\\\", "\\midrule"]
    for c in PRIMARY:
        row = " & ".join(f"${fam_values[f][c]:+.2f}$" for f in families)
        fam_tab.append(f"{PRETTY[c]} & {row} & ${across[c].mean():+.2f}$ \\\\")
    row = " & ".join(f"${fam_values[f]['total']:+.2f}$" for f in families)
    fam_tab += ["\\cmidrule(lr){1-%d}" % (len(families) + 2),
                f"{PRETTY['total']} & {row} & ${total_mean:+.2f}$ \\\\",
                "\\midrule",
                "\\multicolumn{%d}{l}{\\textit{Legacy split of the unpaired "
                "rung, and of its uninformative part}} \\\\"
                % (len(families) + 2)]
    for c in LEGACY_SPLIT + SUB:
        row = " & ".join(f"${leg_values[f][c]:+.2f}$" for f in families)
        fam_tab.append(f"{PRETTY[c]} & {row} & "
                       f"${leg_across[c].mean():+.2f}$ \\\\")
    fam_tab += ["\\bottomrule", "\\end{tabular}"]
    OUT_FAMILIES.write_text("\n".join(fam_tab) + "\n", encoding="utf-8")
    print(f"wrote {OUT_FAMILIES.relative_to(ROOT)}")

    # --- provenance comparison ----------------------------------------------
    prov = ["% Generated by scripts/decompose_gain.py; do not edit.",
            "% What the move from the legacy run class to the crossed control",
            "% cost each rung.  The two classes share stl and the measured",
            "% multi-task arm exactly, so Total cannot move; the differences",
            "% are entirely the change of null.",
            "\\begin{tabular}{lrrrr}", "\\toprule",
            "Rung & Legacy & Verified & Difference & Largest family move \\\\",
            "\\midrule"]
    for c in ("unpaired", "pairing", "total"):
        biggest = max(families,
                      key=lambda f: abs(fam_migration[f]["difference"][c]))
        label = "PI3K" if biggest == "pi3k" else biggest.upper()
        prov.append(
            f"{PRETTY[c]} & ${migration[c]['legacy']['estimate']:+.2f}$ & "
            f"${migration[c]['verified']['estimate']:+.2f}$ & "
            f"${migration[c]['difference']:+.2f}$ & "
            f"${fam_migration[biggest]['difference'][c]:+.2f}$ ({label}) \\\\")
    prov += ["\\bottomrule", "\\end{tabular}"]
    OUT_PROVENANCE.write_text("\n".join(prov) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PROVENANCE.relative_to(ROOT)}")

    # --- supplementary sub-split table --------------------------------------
    sub_tab = ["% Generated by scripts/decompose_gain.py; do not edit.",
               "% CAVEAT -- belongs in the caption, not in a footnote:",
               "% " + SUBSPLIT_CAVEAT.replace(". ", ".\n% "),
               "% The macro \\gainSubsplitCaveat holds this sentence.",
               "% LEGACY -- " + LEGACY_NOTE.replace(". ", ".\n% "),
               "\\begin{tabular}{llrrrrr}", "\\toprule",
               ("Component & Adds & Points & 95\\% CI & $p$ & Sign & "
                "\\% of total \\\\"),
               "\\midrule"]
    for c in SUB:
        f_ = fmt(leg_stat[c])
        sub_tab.append(f"{PRETTY[c]} & {GLOSS[c]} & {f_['']} & {f_['Ci']} & "
                       f"{f_['P']} & {f_['Positive']} & "
                       f"{pct(leg_across[c].mean(), leg_total_mean, total_ok)}"
                       " \\\\")
    f_ = fmt(leg_stat["uninformative"])
    sub_tab += ["\\cmidrule(lr){1-7}",
                f"{PRETTY['uninformative']} & their sum, policy-invariant & "
                f"{f_['']} & {f_['Ci']} & {f_['P']} & {f_['Positive']} & "
                f"{pct(leg_across['uninformative'].mean(), leg_total_mean, total_ok)}"
                " \\\\",
                "\\bottomrule", "\\end{tabular}"]
    OUT_SUBSPLIT.write_text("\n".join(sub_tab) + "\n", encoding="utf-8")
    print(f"wrote {OUT_SUBSPLIT.relative_to(ROOT)}")

    # --- supplementary avoidance-weight table -------------------------------
    aw_tab = ["% Generated by scripts/decompose_gain.py; do not edit.",
              "% Coverage moves with the avoidance policy; their sum does not,",
              "% because the sum never mentions the value-free arm.",
              "\\begin{tabular}{llrrr}", "\\toprule",
              "Cell & Policy & Coverage & Acquisition & Sum \\\\", "\\midrule"]
    if aw:
        last = None
        for r in aw:
            key = f"{r['family'].upper()} $b={r['budget']}$"
            if last is not None and key != last:
                aw_tab.append("\\midrule")
            aw_tab.append(
                f"{key if key != last else ''} & {r['policy'].replace('W=', '$W=')}"
                + ("$" if r["policy"].startswith("W=") else "")
                + f" & ${r['coverage']:+.2f}$ & ${r['acquisition']:+.2f}$ & "
                f"${r['uninformative']:+.2f}$ \\\\")
            last = key
    else:
        aw_tab.append("\\multicolumn{5}{l}{not run} \\\\")
    aw_tab += ["\\bottomrule", "\\end{tabular}"]
    OUT_AVOIDW.write_text("\n".join(aw_tab) + "\n", encoding="utf-8")
    print(f"wrote {OUT_AVOIDW.relative_to(ROOT)}")

    # --- machine-readable ---------------------------------------------------
    payload = {
        "generated_by": "scripts/decompose_gain.py",
        "units": "Recall@10 percentage points relative to stl",
        "primary_source": "results/crossed_auxiliary_v1/full",
        "primary_audit": cross_audit,
        "primary_ladder": {
            "unpaired": "D(PP), permutation within the observed history",
            "pairing": "D(MM) - D(PP)",
            "total": "D(MM)",
        },
        "legacy_split_of_unpaired": {
            "uninformative": "D(mt, q0)",
            "distribution": "D(mt, shuf) - D(mt, q0)",
            "note": LEGACY_NOTE,
        },
        "supplementary_subsplit": {
            "coverage": "D(stl_avoid), under one avoidance policy",
            "acquisition": "D(mt, q0) - D(stl_avoid)",
            "caveat": SUBSPLIT_CAVEAT,
            "note": LEGACY_NOTE,
        },
        "shared_arms_max_difference": shared,
        "provenance_migration": {
            c: {"legacy": migration[c]["legacy"]["estimate"],
                "legacy_ci95": migration[c]["legacy"]["ci95"],
                "verified": migration[c]["verified"]["estimate"],
                "verified_ci95": migration[c]["verified"]["ci95"],
                "difference": migration[c]["difference"]}
            for c in migration},
        "provenance_migration_by_family": fam_migration,
        "families": families,
        "n_families": len(families),
        "n_cells": len(ver_cell),
        "additivity_residual_max": worst_add,
        "value_free_max_drift": worst_vf,
        "cells": {
            f"{fam}_b{bud}": {
                "family": fam,
                "budget": bud,
                "n_campaigns": int(len(comp["total"])),
                "components": {
                    c: {"mean": float(comp[c].mean()),
                        "sem": float(comp[c].std(ddof=1)
                                     / np.sqrt(len(comp[c]))),
                        "ci95": list(interval(comp[c]))}
                    for c in ALL_ROWS},
                "legacy_components": {
                    c: {"mean": float(leg_cell[(fam, bud)][c].mean())}
                    for c in LEGACY_ALL},
            }
            for (fam, bud), comp in sorted(ver_cell.items())
        },
        "per_family": {
            fam: {
                "components": {c: fam_values[fam][c] for c in ALL_ROWS},
                "legacy_components": {c: leg_values[fam][c]
                                      for c in LEGACY_ALL},
                "total_ci95": list(interval(fam_arrays[fam]["total"])),
                "total_clearly_positive": bool(fam_pct_ok[fam]),
                "pct_of_total": {
                    c: (100.0 * fam_values[fam][c] / fam_values[fam]["total"]
                        if fam_pct_ok[fam] else None)
                    for c in PRIMARY},
            }
            for fam in families
        },
        "inference": {
            "primary_unit": "protein family",
            "secondary_unit": "configuration",
            "secondary_note": ("two budgets on one family are not "
                               "independent; reported as a secondary figure"),
            "family_level": {c: fam_stat[c] for c in ALL_ROWS},
            "cell_level": {c: cell_stat[c] for c in ALL_ROWS},
            "legacy_family_level": {c: leg_stat[c] for c in LEGACY_ALL},
        },
        "aggregate_pct": {
            c: {"pct_of_total": (100.0 if c == "total" and total_ok
                                 else agg_pct.get(c)),
                "pct_of_total_family_median": (100.0 if c == "total" and total_ok
                                               else med_pct.get(c)),
                "aggregate_vs_median_gap": pct_gap.get(c),
                "bootstrap_ci": pct_ci.get(c)}
            for c in dict.fromkeys(ALL_ROWS + LEGACY_SPLIT + SUB)
        },
        "pairing_share_note": share_note,
        "primary_secondary_disagreement": disagree,
        "total_clearly_positive": bool(total_ok),
        "n_families_with_clear_total": int(n_pct_families),
        "cross_check_vs_family_sweep": rows,
        "cross_check_bar_points": CROSS_CHECK_BAR,
        "avoid_weight_sweep": aw,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
