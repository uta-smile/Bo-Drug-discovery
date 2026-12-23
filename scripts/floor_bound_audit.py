"""Audit the manuscript's exact-test p-values against the floors they can reach.

    python scripts/floor_bound_audit.py

Writes ``report/generated/macros_floorbound.tex``.

WHY. An exact two-sided sign-flip or signed-rank test over $n$ units draws its
p-value from the $2^{n}$ equally likely sign assignments, so it cannot return
less than $2/2^{n}$. At six and seven protein families that floor is 0.03125
and 0.015625, and a contrast whose families all point the same way lands on it
exactly. Such a p reports unanimity and nothing else: two analyses can share it
while their effects differ by an order of magnitude, and in this manuscript two
of them do. Where the families disagree the p moves freely instead. Both halves
are visible in the same tables, which is what makes the property checkable
rather than something a reader has to take on trust.

The counts belong in the paper, so they are emitted as macros here rather than
typed into prose where they would drift as analyses are added.

WHAT THIS IS NOT. An earlier version of this script paired a p with its floor
by name, on the rule that a floor macro's stem prefixes the p-values beside it.
The generators do not name them that way. ``\\crossPFloor`` is not a prefix of
``\\crossInteractionP``, so that macro was dropped in silence, while
``\\crossPrimaryP`` was picked up only because "crossP" happens to spell the
start of "PrimaryP" -- a clean report on a macro the audit had never examined,
passing for a coincidental reason. Three further sets went the same way, and
the count the script printed described one macro file rather than the
manuscript. So the pairing is a registry now. It is longer and duller to read
and it cannot drop a macro without the gate below noticing.

HOW A p IS CLASSIFIED. Not by comparing it with a floor macro, because a floor
macro can itself be rounded: ``\\permPFloor`` prints $0.016$ for an exact
0.015625, and the twelve p-values beside it are rounded to match, so string
comparison inside that file sees agreement and reports nothing. The floor here
is recomputed from $n$, which is exact in binary floating point for these
values, and the printed p is asked which integer multiples of that floor it
could be, given the decimals it was set to. Exactly one candidate, equal to
one, means the p is on its floor. Exactly one candidate above one means it is
above. No candidate means the value is off the $2/2^{n}$ grid, which happens
when ``scipy``'s signed-rank test falls back to the normal approximation on
ties; such a p has no exact floor and is reported separately rather than
counted as above one. Several candidates means the p was set too coarsely to
tell, which is a failure and is reported as one.

A floor finer than half a unit in the p's last printed place cannot be resolved
at all. That is the campaign-level case, where $n$ runs to 128 and the floor is
around $10^{-38}$: every printed value sits on the grid at some enormous
multiple and the question stops meaning anything. Those are reported in their
own bucket and kept out of both the numerator and the denominator.

THE REGISTRY. One line per p macro, grouped by the file it is written to, the
$n$ its test runs over and the size of its Holm family. Each group cites the
source that establishes those, because the point of a registry is that a reader
can check it against the generator rather than against this file's confidence.
``n`` is usually a literal. Where a generator derives it from how much data has
landed, the entry names the macro that generator emits to declare it, which is
not an inference but the generator's own statement: ``macros_generality.tex``
is at six families while a sweep finishes and will move to seven, and a literal
here would go stale the moment it does.

THE GATE, enforced by ``tests/test_floor_bound_audit.py``, runs at two levels
and needed both. Per macro, in a file some registry entry names, every macro
whose value parses as a number in $[0, 1]$ must be registered as a p or
excluded by name with a reason, so a new analysis cannot join such a file
unnoticed. That level errs towards firing. An effect size that happens to be
positive and below one trips it and the fix is one line saying what it is,
which is a better trade than a gate that stays quiet because it was never
looking.

Per file, because the level above had its scope set by the thing it was
checking. "Covered" meant "named by some registry entry", so the per-macro
gate asked its question only where the registry had already arrived, and a
generated file that no entry mentioned was read and then skipped without a
word. ``macros_acqdecomp.tex`` and ``macros_auxcount.tex`` sat in that
position, carrying exact-test p-values under three declared floors between
them. So the file list is now taken from disk rather than from the registry:
every ``macros*.tex`` in ``report/generated`` must be named by a registry
entry or carry a line in ``FILES_WITHOUT_P`` saying what it holds instead, and
a file in neither is a finding. ``read_macros`` cannot supply that list
either, since it drops a file that defines no macro at all, and
``macros_covariance.tex`` is deliberately in that state while its sweep is
partial.

WHAT THE GATE DOES NOT DO, in terms a reader can check rather than as a claim
about coverage. It opens ``report/generated/macros*.tex`` and nothing else, so
a floor or a p-value typed by hand into ``report/paper.tex`` or
``report/supplement.tex`` lies outside it; two did, line 310 carrying $0.0156$
and line 314 carrying $p=0.0313$ against macros that render 0.015625 and
0.03125. It reads what a generator wrote and never what the generator
computed, so a file that rounds a p and its own floor to agree with each other
is caught only because the floor is recomputed here from $n$. And it takes
each group's $n$ and Holm size from this registry or from a macro the
generator emits to declare them, so a generator that declares one family size
while adjusting over another would pass the per-macro gate; the ``BELOW
FLOOR`` verdict is the only part of the arithmetic that can notice that
disagreement, and it notices it only when the printed value falls below what
the declared pair can reach.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

#: Beyond this many decimals a value is not a floor or a multiple of one, so
#: printing its full binary expansion would be noise rather than precision.
EXACT_MAX_DECIMALS = 20


def exact(value: float) -> str:
    """A dyadic value at full precision, trailing zeros removed.

    Shared with the generators, and through Decimal for the same reason: a
    fixed width has to be chosen for the deepest floor in the study and
    truncates anything deeper in silence.
    """
    text = format(Decimal(value).normalize(), "f")
    frac = text.split(".")[1] if "." in text else ""
    return text if len(frac) <= EXACT_MAX_DECIMALS else f"{value:.3f}"

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "report" / "generated"
OUT = GEN / "macros_floorbound.tex"

HEADER = "% Generated by scripts/floor_bound_audit.py; do not edit."

_DEF = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}")

#: Family counts this study runs at. A registered p whose n is one of these is
#: a family-level test and counts towards the headline; the campaign-level and
#: cell-level ones are audited too but reported apart, because the paper's
#: statement is about families.
FAMILY_SIZES = (6, 7)


@dataclass(frozen=True)
class Group:
    """A set of p macros sharing a file, a sample size and a Holm family.

    ``n`` is either the integer the test runs over, or the name of a macro in
    the same file from which it is read: ``"floor:<macro>"`` takes the n that
    a declared floor of $2/2^{n}$ implies, and ``"count:<macro>"`` reads it as
    an integer. ``holm`` takes the same forms and is the number of hypotheses
    the adjustment ranges over, 1 for an unadjusted p. ``source`` names what
    establishes both.

    Holm needs two numbers, not one, and conflating them misreports exact
    tests as approximations. Holm steps down, so the smallest p in a family of
    three is multiplied by three, the next by two and the largest by one. The
    smallest value an adjusted p can take is therefore ``holm`` times the
    unadjusted floor, but the values it can take are multiples of the
    unadjusted floor itself. Judging a mid-rank adjusted p against a grid of
    ``holm`` times the floor finds no multiple and concludes the test fell
    back to the normal approximation, which is wrong about the test and wrong
    in the direction that quietly shrinks the audited population.
    """

    file: str
    n: int | str
    holm: int | str
    source: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class Excluded:
    """Macros in a covered file that are not exact-test p-values."""

    file: str
    reason: str
    members: tuple[str, ...]


REGISTRY: tuple[Group, ...] = (

    # ---- scripts/summaries.py ------------------------------------------
    # summaries.py:79 takes wilcoxon(method="exact") and falls back to
    # method="approx" on ties; summaries.py:257 emits \n<base> beside every
    # \p<base>, so each group's n is the generator's own declaration and
    # tests/test_floor_bound_audit.py checks these against it.
    Group("macros.tex", 7, 1, "summaries.py:79 test, :257 declares n",
          ("pMtUniform", "pMtWithheld", "pMtDesignChange",
           "pPooledUniform", "pPooledWithheld", "pPooledDesignChange")),
    Group("macros.tex", 14, 1, "summaries.py:79 test, :257 declares n",
          ("pMtDesignChangeCell", "pPooledDesignChangeCell")),
    # The campaign-level block that used to stand here, sixteen macros at
    # n=128, is now an exclusion. summaries.py gives those records a paired
    # t-test, which has no 2/2**n floor, and the registry had claimed them as
    # exact tests on the strength of the \n macros printed beside them. Those
    # declare how many campaigns ran and say nothing about the test.

    # ---- scripts/family_inference_audit.py ------------------------------
    # The null comparison over the seven families, under sampled histories.
    # The file's header states the family count; the \permPt counterparts
    # beside these come from a paired t test and are excluded below.
    Group("macros_permutation.tex", 7, 1,
          "family_inference_audit.py emits a sign-flip p per row; the file "
          "header states seven families",
          ("permPMtUniform", "permPMtUnderShuf", "permPMtGvalueShuf",
           "permPMtUnderQZero", "permPMtGvalueQZero", "permPMtNullDifference",
           "permPPooledUniform", "permPPooledUnderShuf",
           "permPPooledGvalueShuf", "permPPooledUnderQZero",
           "permPPooledGvalueQZero", "permPPooledNullDifference")),

    # ---- scripts/acquisition_scan_table.py ------------------------------
    # acquisition_scan_table.py:266 takes wilcoxon(method="exact") and :268
    # falls back to the normal approximation with continuity correction, so a
    # value off the grid here is that fallback rather than an error.
    Group("macros_acquisition.tex", 7, 1,
          "acquisition_scan_table.py:266 test; :119 states the 2/2**n floor",
          ("acqScanPEi", "acqScanPUcb", "acqScanPPi", "acqScanPGreedy",
           "acqScanPTs", "acqScanPOracle", "acqScanPSwitchRandom",
           "acqScanPSwitchRr")),
    Group("macros_acquisition.tex", 7, 1,
          "acquisition_scan_table.py:266, each rule against EI",
          ("acqScanVsEiPMin", "acqScanVsEiPUcb", "acqScanVsEiPPi",
           "acqScanVsEiPGreedy", "acqScanVsEiPTs", "acqScanVsEiPOracle",
           "acqScanVsEiPSwitchRandom", "acqScanVsEiPSwitchRr")),
    Group("macros_acquisition.tex", 6, 1,
          "the same scan with the late family withheld",
          ("acqScanExLateP",)),

    # ---- scripts/summarize_crossed_auxiliary.py -------------------------
    # :154 takes wilcoxon(method="auto"); :43 sets the Holm family to the two
    # confirmatory contrasts, primary and interaction, so an adjusted p cannot
    # fall below twice the unadjusted floor. That file emits no Holm floor
    # macro, which is why the multiplier is registered here instead.
    Group("macros_crossed.tex", 7, 1,
          "summarize_crossed_auxiliary.py:154 test, seven families",
          ("crossPrimaryP", "crossInteractionP")),
    Group("macros_crossed.tex", 7, 2,
          "summarize_crossed_auxiliary.py:43 CONFIRMATORY holds two contrasts",
          ("crossPrimaryPHolm", "crossInteractionPHolm")),
    Group("macros_crossed.tex", 6, 1,
          "the same contrasts over the six published families",
          ("crossLegacyPrimaryP", "crossLegacyInteractionP")),
    Group("macros_crossed.tex", 6, 2,
          "summarize_crossed_auxiliary.py:43, over the six published families",
          ("crossLegacyPrimaryPHolm", "crossLegacyInteractionPHolm")),

    # ---- scripts/decompose_design.py ------------------------------------
    # :121 sets n = len(values) and :122 passes 2.0 ** (1 - n) as the floor;
    # :181 emits \decompFamilies, which the test checks this 7 against. This
    # file emits no floor macro of its own.
    Group("macros_decomp.tex", 7, 1,
          "decompose_design.py:121 n = len(values); :181 declares the count",
          ("decompStlAvoidTotalP", "decompStlAvoidArtefactP",
           "decompStlAvoidInformationP", "decompPooledTotalP",
           "decompPooledArtefactP", "decompPooledInformationP",
           "decompMtTotalP", "decompMtArtefactP", "decompMtInformationP",
           "decompBasisTotalP", "decompBasisArtefactP",
           "decompBasisInformationP", "decompBasisMinusMtUniformP",
           "decompBasisMinusMtPreferentialP")),

    # ---- scripts/decompose_gain.py --------------------------------------
    # The ladder's rungs are tested across families, and again across the
    # family-by-budget cells the sweep discovered; decompose_gain.py:557
    # renders each stored p_floor through the shared exact() helper.
    Group("macros_gaindecomp.tex", 7, 1,
          "decompose_gain.py, rungs across families",
          ("gainTotalP", "gainPairingP", "gainCoverageP", "gainAcquisitionP",
           "gainUninformativeP", "gainUnpairedP", "gainDistributionP",
           "gainLegacyTotalP", "gainLegacyPairingP", "gainLegacyCoverageP",
           "gainLegacyAcquisitionP", "gainLegacyUninformativeP",
           "gainLegacyUnpairedP", "gainLegacyDistributionP")),
    Group("macros_gaindecomp.tex", 14, 1,
          "decompose_gain.py:322 discovers the family-by-budget cells",
          ("gainTotalCellP", "gainPairingCellP", "gainCoverageCellP",
           "gainAcquisitionCellP", "gainUninformativeCellP",
           "gainUnpairedCellP", "gainDistributionCellP",
           "gainLegacyCoverageCellP", "gainLegacyAcquisitionCellP",
           "gainLegacyUninformativeCellP", "gainLegacyDistributionCellP")),

    # ---- scripts/generality_acquisition_table.py ------------------------
    # :506 derives n from the families whose cells are all present and :525
    # emits that floor, so n is read from the generator rather than fixed
    # here: the sweep is landing and the file moves from six to seven.
    Group("macros_generality.tex", "floor:genAcqPFloor", 1,
          "generality_acquisition_table.py:277 test, :506 derives n",
          ("genAcqPEi", "genAcqPLogei", "genAcqPThreshold",
           "genAcqVsEiPThreshold")),

    # ---- scripts/history_design_contrasts.py ----------------------------
    # The S8.2 design contrasts, Holm-adjusted across the three comparison
    # arms; the withheld-family variant repeats them at six.
    Group("macros_history_design.tex", 7, 1,
          "history_design_contrasts.py, sign-flip over seven families",
          ("histRandomizedAvoidanceP", "histRandomizedPooledP",
           "histRandomizedMtP", "histMeasuredAvoidanceP",
           "histMeasuredPooledP", "histMeasuredMtP")),
    Group("macros_history_design.tex", 7, 3,
          "history_design_contrasts.py, Holm over the three comparison arms",
          ("histRandomizedAvoidanceHolm", "histRandomizedPooledHolm",
           "histRandomizedMtHolm", "histMeasuredAvoidanceHolm",
           "histMeasuredPooledHolm", "histMeasuredMtHolm")),
    Group("macros_history_design.tex", 6, 1,
          "the same contrasts with the late family withheld",
          ("histExLateRandomizedAvoidanceP", "histExLateRandomizedPooledP",
           "histExLateRandomizedMtP", "histExLateMeasuredAvoidanceP",
           "histExLateMeasuredPooledP", "histExLateMeasuredMtP")),
    Group("macros_history_design.tex", 6, 3,
          "the withheld-family variant, Holm over the same three arms",
          ("histExLateRandomizedAvoidanceHolm",
           "histExLateRandomizedPooledHolm", "histExLateRandomizedMtHolm",
           "histExLateMeasuredAvoidanceHolm", "histExLateMeasuredPooledHolm",
           "histExLateMeasuredMtHolm")),

    # ---- scripts/summarize_auxiliary_count.py ---------------------------
    # Entry supplied by that generator's author. n is read from the
    # generator's own declared floor, not fixed here: the sweep is at six
    # families while jak runs and moves to seven. \auxMostCoupledShare and
    # \auxLeastCoupledShare are deliberately not here; both arms now emit an
    # estimate, an interval and a p instead, so the least-coupled arm carries
    # its own straddle of zero wherever it is quoted.
    Group("macros_auxcount.tex", "floor:auxPFloor", 1,
          "summarize_auxiliary_count.py signed-rank over families, "
          "emits \\auxPFloor and \\auxFamilies",
          ("auxGainOneP", "auxGainTwoP", "auxGainThreeP",
           "auxThreeMinusOneP", "auxTwoMinusOneP", "auxThreeMinusTwoP",
           "auxMostMinusLeastP", "auxMostCoupledP", "auxLeastCoupledP")),

    # ---- scripts/acquisition_gain_decomposition.py ----------------------
    # :364 takes wilcoxon(method="exact") and :366 falls back to the normal
    # approximation; :431 adjusts over the three rows gain, stl and mt, and
    # the file declares that family size as \ruleGainHolmSize, which is read
    # here rather than copied. Two blocks, over the families whose cells are
    # complete and over all of them, each declaring its own floor.
    Group("macros_acqdecomp.tex", "floor:ruleGainPFloor", 1,
          "acquisition_gain_decomposition.py:364 test, :374 the floor",
          ("ruleGainDeltaP", "ruleGainStlP", "ruleGainMtP")),
    Group("macros_acqdecomp.tex", "floor:ruleGainPFloor",
          "count:ruleGainHolmSize",
          "acquisition_gain_decomposition.py:431 adjusts over gain, stl "
          "and mt; the size is declared as \\ruleGainHolmSize",
          ("ruleGainDeltaPHolm", "ruleGainStlPHolm", "ruleGainMtPHolm")),
    Group("macros_acqdecomp.tex", "floor:ruleGainAllFamPFloor", 1,
          "the same decomposition over every family, :374 the floor",
          ("ruleGainDeltaAllFamP", "ruleGainStlAllFamP",
           "ruleGainMtAllFamP")),
    Group("macros_acqdecomp.tex", "floor:ruleGainAllFamPFloor",
          "count:ruleGainHolmSize",
          "acquisition_gain_decomposition.py:431, over every family",
          ("ruleGainDeltaAllFamPHolm", "ruleGainStlAllFamPHolm",
           "ruleGainMtAllFamPHolm")),

    # ---- scripts/pairwise_complete_audit.py -----------------------------
    # Two tests over the same seven families by two routes. :469 runs a
    # two-sided signed-rank on the family means. :519 calls transfer_slope's
    # wild_cluster_p, which enumerates all 2**7 cluster sign vectors and says
    # in its own docstring that |t| therefore comes in pairs and the
    # two-sided floor is 2/128. Both read n from \pwcFamilies, which the
    # generator emits to declare it.
    Group("macros_pairwise.tex", "count:pwcFamilies", 1,
          "pairwise_complete_audit.py:469 signed-rank over the family means, "
          ":673 emits the floor",
          ("pwcSignedRankP",)),
    Group("macros_pairwise.tex", "floor:pwcSlopeWildFloor", 1,
          "transfer_slope.py wild_cluster_p enumerates every cluster sign "
          "vector; pairwise_complete_audit.py:519 calls it per slope and "
          ":692 emits the floor it reaches",
          ("pwcSlopeCcP", "pwcSlopePwP")),

    # ---- scripts/transfer_slope.py --------------------------------------
    # :41 records that the wild bootstrap enumerates all 2**7 sign vectors
    # rather than sampling, which is what makes it exact; :340 stores the
    # resulting floor as 2.0 / ts.size.
    Group("macros_transferslope.tex", 7, 1,
          "transfer_slope.py:41 enumerates 2**7 sign vectors; :340 the floor",
          ("slopeSlopeP", "slopeTotalSlopeP", "splitBSlopeP",
           "structCtrlSlopeP", "structCoefP", "structCtrlSlopePairP")),
)


EXCLUSIONS: tuple[Excluded, ...] = (

    # ---- scripts/acquisition_gain_decomposition.py ----------------------
    # The complement of that file's REGISTRY block above. Its p-values are
    # registered there; everything else it emits that happens to land in
    # [0, 1] is listed here, because the gate reads a value and not a name.
    Excluded("macros_acqdecomp.tex",
             "the two signed-rank floors themselves, which the REGISTRY "
             "entries above read as floor:ruleGainPFloor and "
             "floor:ruleGainAllFamPFloor; a floor is the bound, not a p "
             "measured against it",
             ("ruleGainPFloor", "ruleGainAllFamPFloor")),
    Excluded("macros_acqdecomp.tex",
             "quantities in recall points, not probabilities: the smallest "
             "step a cell mean can take at k=10 over 128 campaigns, the "
             "smallest multitask decline among the discordant cells, the "
             "residual of gain minus (mt minus stl), and the largest "
             "disagreement between log EI and EI",
             ("ruleGainQuantum", "ruleGainMinDecline",
              "ruleGainAdditivityResidual", "ruleGainControlMaxDiff")),
    Excluded("macros_acqdecomp.tex",
             "counts that happen to be 0 or 1: tied absolute values in the "
             "family vector, and cell pairs refused by the protocol check",
             ("ruleGainAllFamTies", "ruleGainRejectedPairs")),

    Excluded("macros.tex",
             "standard errors and effect estimates in recall points, not "
             "probabilities",
             ("semMechJakMt", "semMechJakMtRZero", "semMechJakPooled",
              "semMtDesignChange", "semMtDesignChangeCell",
              "semNullJakMtRand", "semNullJakMtReal", "semNullJakPooledRand",
              "semScaleMatchedCyp", "semScaleMatchedJak",
              "valMechCypMtRZero", "valMechJakPooled", "valNullJakPooledRand",
              "valPooledUniform")),

    # These sixteen stood in the registry as exact tests at n=128 until the
    # generator was read rather than the macros beside them. summaries.py:88
    # sets p to the t statistic's value for any record whose test begins
    # "paired t-test", and the four record blocks that do are exactly these
    # names. The same line then forces p_exact false, and :382 renders them
    # with no floor, so the generator had been saying this all along. What
    # misled the registry was \nNullJakMtRand and its siblings, which declare
    # how many campaigns ran; a campaign count is not evidence of an exact
    # test. The verdict never reached the headline, since 2/2**128 cannot be
    # resolved at three decimals and these were bucketed apart, but the
    # registry was asserting a provenance the generator denies.
    Excluded("macros.tex",
             "campaign-level contrasts the generator gives a paired t-test "
             "(summaries.py:88), which has no 2/2**n floor; the same reason "
             "the \\permPt rows are excluded",
             ("pNullJakMtRand", "pNullJakPooledRand", "pNullJakMtReal",
              "pNullJakPooledReal", "pNullCypMtRand", "pNullCypPooledRand",
              "pNullCypMtReal", "pNullCypPooledReal", "pMechJakMtRZero",
              "pMechJakMt", "pMechJakPooled", "pMechCypMtRZero", "pMechCypMt",
              "pMechCypPooled", "pScaleMatchedJak", "pScaleMatchedCyp",
              "pScaleSweepBestCyp")),

    Excluded("macros.tex",
             "the length-scale grid the sweep searched and the gain at its "
             "best point; summaries.py:301 takes a maximum over that grid, "
             "so the estimate is conditional on the selected c and the "
             "bounds are scales rather than probabilities",
             ("cScaleSweepBestCyp", "loScaleSweepBestCyp",
              "hiScaleSweepBestCyp", "valScaleSweepBestCyp")),

    Excluded("macros_permutation.tex",
             "paired t test on the same rows, which has no 2/2**n floor "
             "(summaries.py:82 computes it alongside the signed-rank p)",
             ("permPtMtUniform", "permPtMtUnderShuf", "permPtMtGvalueShuf",
              "permPtMtUnderQZero", "permPtMtGvalueQZero",
              "permPtMtNullDifference", "permPtPooledUniform",
              "permPtPooledUnderShuf", "permPtPooledGvalueShuf",
              "permPtPooledUnderQZero", "permPtPooledGvalueQZero",
              "permPtPooledNullDifference")),
    Excluded("macros_permutation.tex",
             "the floor itself, and the effect estimates and standard errors "
             "beside it",
             ("permPFloor", "permMtNullDifference", "permPooledUniform",
              "permSemMtNullDifference", "permSemMtUnderQZero",
              "permSemMtUnderShuf", "permSemPooledNullDifference")),
    Excluded("macros_permutation.tex",
             "row counts that gate the supplement's claim about which of "
             "that table's rows sit on the floor",
             ("permUnanimousRows", "permUnanimousAtFloor", "permSplitRows",
              "permSplitAboveFloor")),

    Excluded("macros_acquisition.tex",
             "the declared floors, which are recomputed from n here rather "
             "than read",
             ("acqScanPFloor", "acqScanHolmFloor", "acqScanExLatePFloor",
              "acqScanExLateHolmFloor")),
    Excluded("macros_acquisition.tex",
             "areas under the recall curve, and the name of the rule that "
             "took the smallest p rather than a p",
             ("acqScanAucEi", "acqScanAucGreedy", "acqScanAucOracle",
              "acqScanAucPi", "acqScanAucSwitchRandom", "acqScanAucSwitchRr",
              "acqScanAucTs", "acqScanAucUcb", "acqScanVsEiPMinRule")),

    Excluded("macros_crossed.tex",
             "the declared floors",
             ("crossPFloor", "crossLegacyPFloor")),
    Excluded("macros_crossed.tex",
             "batch hit rates, a correlation spread and a sign count",
             ("crossMtAnchorMMBatchHits", "crossMtAnchorMPBatchHits",
              "crossMtAnchorPMBatchHits", "crossMtAnchorPPBatchHits",
              "crossMtAnchorQQBatchHits", "crossMtAnchorSTLBatchHits",
              "crossStlAnchorMPBatchHits", "crossStlAnchorPMBatchHits",
              "crossStlAnchorPPBatchHits", "crossStlAnchorQQBatchHits",
              "crossStlAnchorSTLBatchHits", "crossUninfCorrMax",
              "crossUninfCorrSd", "crossUninformativeGainPositive")),

    Excluded("macros_decomp.tex",
             "effect estimates in recall points, the arm count, and the "
             "declared floor, which this file gained so that its fourteen "
             "p-values are printed against a floor a reader can see",
             ("decompBasisArtefact", "decompMtInformation",
              "decompValidityArms", "decompFloor")),

    Excluded("macros_gaindecomp.tex",
             "the declared floors, family-level and cell-level",
             ("gainTotalFloor", "gainPairingFloor", "gainCoverageFloor",
              "gainAcquisitionFloor", "gainUninformativeFloor",
              "gainUnpairedFloor", "gainDistributionFloor",
              "gainLegacyTotalFloor", "gainLegacyPairingFloor",
              "gainLegacyCoverageFloor", "gainLegacyAcquisitionFloor",
              "gainLegacyUninformativeFloor", "gainLegacyUnpairedFloor",
              "gainLegacyDistributionFloor", "gainTotalCellFloor",
              "gainPairingCellFloor", "gainCoverageCellFloor",
              "gainAcquisitionCellFloor", "gainUninformativeCellFloor",
              "gainUnpairedCellFloor", "gainDistributionCellFloor",
              "gainLegacyCoverageCellFloor", "gainLegacyAcquisitionCellFloor",
              "gainLegacyUninformativeCellFloor",
              "gainLegacyDistributionCellFloor")),
    Excluded("macros_gaindecomp.tex",
             "shifts in recall points, an additivity residual and sign counts",
             ("gainAdditivityResidual", "gainDistributionNullShift",
              "gainLegacyDistributionShift", "gainLegacyUnpairedShift",
              "gainUnpairedNullShift", "gainUninformativeSignFlips",
              "gainUnpairedSignFlips", "permVsPairingGap")),

    Excluded("macros_generality.tex",
             "the declared floors and the counts and shares beside them",
             ("genAcqPFloor", "genAcqHolmFloor", "genAcqShrankCount",
              "genAcqVsEiReversalCountThreshold")),

    Excluded("macros_history_design.tex",
             "the declared floors, which are recomputed from n here",
             ("histFloor", "histHolmFloor", "histExLateFloor",
              "histExLateHolmFloor")),

    Excluded("macros_transferslope.tex",
             "the declared floor, and the smallest and largest of the "
             "per-proxy wild bootstrap p-values, which transfer_slope.py:1141 "
             "takes as a min and a max over proxies rather than running a "
             "further test",
             ("slopePFloor", "structPmin", "structPmax")),
    # Sign counts and tallies. These are listed in full rather than only where
    # they currently fall inside [0, 1], because a count of 0 or 1 is ordinary
    # and the gate should not have to be answered again each time one lands
    # there. Every name below is an integer count of families, cells or
    # campaigns, never a probability.
    Excluded("macros_acquisition.tex",
             "sign counts and tallies over rules, cells and campaigns",
             ("acqScanAllPositive", "acqScanMetaPositive",
              "acqScanRulesPositive", "acqScanVsEiSignificant",
              "eiUnderflowBoundary", "eiUnderflowDisagree",
              "eiUnderflowMinPositive", "eiUnderflowSelected")),
    Excluded("macros_crossed.tex",
             "sign counts over families for each crossed contrast",
             ("crossDistributionGainPositive",
              "crossFitMeasuredResponsePositive",
              "crossFitPermutedResponsePositive", "crossInteractionPositive",
              "crossLegacyInteractionPositive", "crossLegacyPrimaryPositive",
              "crossMeasuredGainPositive", "crossPermutedGainPositive",
              "crossPrimaryPositive", "crossResponseMeasuredFitPositive",
              "crossResponsePermutedFitPositive")),
    Excluded("macros_decomp.tex",
             "sign counts over families for each decomposition contrast",
             ("decompBasisArtefactPositive", "decompBasisInformationPositive",
              "decompBasisMinusMtPreferentialPositive",
              "decompBasisMinusMtUniformPositive", "decompBasisTotalPositive",
              "decompMtArtefactPositive", "decompMtInformationPositive",
              "decompMtTotalPositive", "decompPooledArtefactPositive",
              "decompPooledInformationPositive", "decompPooledTotalPositive",
              "decompStlAvoidArtefactPositive",
              "decompStlAvoidInformationPositive",
              "decompStlAvoidTotalPositive", "decompStlAvoidInformation")),
    Excluded("macros_gaindecomp.tex",
             "sign counts over families and over cells, and the sign-flip "
             "tallies beside them",
             ("gainAcquisitionCellPositive", "gainAcquisitionPositive",
              "gainCoverageCellPositive", "gainCoveragePositive",
              "gainDistributionCellPositive", "gainDistributionPositive",
              "gainDistributionSignFlips", "gainLegacyAcquisitionCellPositive",
              "gainLegacyAcquisitionPositive", "gainLegacyCoverageCellPositive",
              "gainLegacyCoveragePositive", "gainLegacyDistributionCellPositive",
              "gainLegacyDistributionPositive", "gainLegacyPairingPositive",
              "gainLegacyTotalPositive", "gainLegacyUninformativeCellPositive",
              "gainLegacyUninformativePositive", "gainLegacyUnpairedPositive",
              "gainPairingCellPositive", "gainPairingPositive",
              "gainPairingSignFlips", "gainTotalCellPositive",
              "gainTotalPositive", "gainUninformativeCellPositive",
              "gainUninformativePositive", "gainUnpairedCellPositive",
              "gainUnpairedPositive", "gainAvoidCrossCheck",
              "gainLegacyTotalShift", "gainTotalNullShift")),
    Excluded("macros_generality.tex",
             "counts of rules, cells and campaigns, and the largest observed "
             "difference between two bit-identical arms",
             ("genAcqAheadCount", "genDivDifferentSet", "genDivReplaced",
              "genAcqMaxDiffLogei")),
    Excluded("macros_history_design.tex",
             "sign counts over families for each design contrast",
             ("histExLateMeasuredAvoidancePositive",
              "histExLateMeasuredMtPositive",
              "histExLateMeasuredPooledPositive",
              "histExLateRandomizedAvoidancePositive",
              "histExLateRandomizedMtPositive",
              "histExLateRandomizedPooledPositive",
              "histMeasuredAvoidancePositive", "histMeasuredMtPositive",
              "histMeasuredPooledPositive", "histRandomizedAvoidancePositive",
              "histRandomizedMtPositive", "histRandomizedPooledPositive")),
    Excluded("macros_transferslope.tex",
             "a count of degenerate bootstrap draws",
             ("slopeBootDegenerate",)),

    Excluded("macros_transferslope.tex",
             "slopes, intercepts, correlations, gaps, leverages and retained "
             "fractions",
             ("sEightFourAtZero", "sEightFourIntercept",
              "sEightFourInterceptHigh", "sEightFourSlopeHigh",
              "sEightFourStructHigh", "sEightFourStructLow", "slopeCrossing",
              "slopeGapHigh", "slopeGapLow", "slopeLeverageMean",
              "slopeLeverageNext", "slopeLeverageTop", "slopeRhoMax",
              "slopeRhoMean", "slopeRhoMin", "slopeRhoNext", "slopeRsq",
              "slopeRsqQuad", "splitBMoves", "splitBSlope")),

    Excluded("macros_auxcount.tex",
             "the floor this file's registry entry reads as floor:auxPFloor, "
             "and the effect sizes and the pre-registered threshold beside "
             "it; a floor is the bound rather than a p, and a Recall@10 "
             "difference that happens to land between zero and one is a "
             "gain, not a probability",
             ("auxPFloor", "auxFalsifyPoints",
              "auxGainOne", "auxGainTwo", "auxGainThree",
              "auxThreeMinusOne", "auxTwoMinusOne", "auxThreeMinusTwo",
              "auxMostMinusLeast", "auxMostCoupled", "auxLeastCoupled")),

    Excluded("macros_pairwise.tex",
             "the floor the entries above read through \\pwcFamilies, and "
             "deltas in Spearman correlation, mean correlations and bridge "
             "discrepancies, all of which live on the same scale as a "
             "correlation and so fall in the unit interval without being "
             "probabilities",
             ("pwcSignedRankFloor", "pwcSlopeWildFloor", "pwcValueAgreement",
              "pwcPairDelta", "pwcPairDeltaMin", "pwcPairDeltaMax",
              "pwcMedianDelta", "pwcRhobarDelta", "pwcRhobarCc",
              "pwcRhobarPw", "pwcAltPairDelta",
              "pwcBridgeMeanAbs", "pwcBridgeMaxAbs",
              "pwcPublishedMin", "pwcPublishedMinNow")),
)

#: Registered p-values that restate a test registered elsewhere, and the macro
#: they restate. ``family_inference_audit.py`` recomputes what ``summaries.py``
#: reports, so two of its rows carry the same quantity under a second name:
#: \pMtUniform and \permPMtUniform are the same contrast over the same seven
#: families, which the matching estimates +10.60 and +0.44 confirm beside the
#: p-values. Both stay in the audit, because either could be cited and the
#: precision rule has to hold for the one that is; the headline counts tests
#: rather than macros, so the restatement is left out of it.
#:
#: Two clauses that stood here were true when written and are not now, which
#: is worth leaving visible rather than quietly correcting. The first said the
#: rule applies to whichever copy a reader meets first: a reader meets
#: neither, since no document in report/ cites \pMtUniform, \permPMtUniform,
#: \pPooledUniform or \permPPooledUniform. The second said the permutation
#: copy is kept because summaries.py rounds; it no longer does, and
#: \pMtUniform renders 0.015625 as well. The permutation copy stays the one
#: the count keeps, now for no reason beyond consistency with what the tests
#: already assert, and the pair is a tie rather than a preference.
DUPLICATES = {
    ("macros.tex", "pMtUniform"): ("macros_permutation.tex",
                                   "permPMtUniform"),
    ("macros.tex", "pPooledUniform"): ("macros_permutation.tex",
                                       "permPPooledUniform"),
}

#: Files every numeric macro of which the gate checks. A file enters this set
#: by holding at least one exact-test p-value.
COVERED = tuple(sorted({g.file for g in REGISTRY}))

#: Generated macro files that carry no exact-test p-value, and why.
#:
#: Without this the audit had the orphan defect one level up from the one it
#: was built to catch. ``COVERED`` is derived from ``REGISTRY``, and the macro
#: gate walks ``COVERED``, so a generated file that no entry mentioned was
#: read and skipped in silence: no warning, no count, a clean pass. Two files
#: were in that position and both carried exact-test p-values with their own
#: declared floors. Being emitted is not being audited.
#:
#: So every ``macros*.tex`` in the generated directory must appear either in
#: ``COVERED`` or here, and one that appears in neither fails the gate. The
#: check walks the directory rather than the files that happen to hold macros
#: today, because ``macros_covariance.tex`` deliberately emits none while its
#: sweep is partial and will emit p-values when it completes. A file-level
#: gate that only looked at files with content would not see it until the
#: moment it mattered.
FILES_WITHOUT_P: dict[str, str] = {
    "macros_avoidance.tex":
        "achieved and target ratios, AUC swings and avoidance weights",
    "macros_coupling.tex":
        "coupling coefficients and between-family correlations",
    "macros_families.tex":
        "two Spearman p-values, cited at report/supplement.tex:262; a rank "
        "correlation has no 2/2**n floor",
    "macros_panel_alpha.tex":
        "coverage fractions for the real panels",
    "macros_second_dataset.tex":
        "correlations, coverage and budget fractions, compound overlaps and "
        "block counts; second_dataset_tables.py:39 states the inference unit "
        "on KIBA is the dataset at n = 1, so nothing here is drawn from a "
        "sign-flip distribution and there is no 2/2**n floor to sit on",
    "macros_revision_controls.tex":
        "floors, effect sizes, intervals and sign counts; the S8 prose "
        "quotes p-values that live in the files that compute them",
    "macros_synthetic.tex":
        "cells indexed by separation strength and loading, which "
        "synthetic_separation.py:47 names Neg, Zero and Pos; not p-values",
    "macros_covariance.tex":
        "emits no result macro at all while its sweep is partial, by its "
        "own design; it must be registered, not merely listed here, once "
        "the remaining cells land and its p-values appear",
}


def read_macros() -> dict[str, dict[str, str]]:
    """Every generated macro, by file, as written."""
    out = {}
    for path in sorted(GEN.glob("macros*.tex")):
        if path == OUT:
            continue
        found = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            match = _DEF.match(line.strip())
            if match:
                found[match.group(1)] = match.group(2)
        if found:
            out[path.name] = found
    return out


def as_number(raw: str):
    """A macro's value as a float, or ``None`` when it is not a bare number."""
    text = raw.replace("$", "").replace("{,}", "").replace("\\%", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def decimals(raw: str) -> int:
    text = raw.replace("$", "").strip()
    return len(text.split(".")[1]) if "." in text else 0


def implied_n(floor: float) -> int | None:
    """The sample size a floor of $2/2^{n}$ implies."""
    if not 0 < floor <= 2:
        return None
    n = math.log2(2 / floor)
    return round(n) if abs(n - round(n)) < 1e-9 else None


def resolve_n(group: Group, macros: dict[str, str]) -> int | None:
    """A group's n, read from the generator where the entry defers to it."""
    return _resolve(group.n, macros)


def resolve_holm(group: Group, macros: dict[str, str]) -> int | None:
    """A group's Holm family size, likewise."""
    return _resolve(group.holm, macros)


def _resolve(spec: int | str, macros: dict[str, str]) -> int | None:
    if isinstance(spec, int):
        return spec
    kind, _, name = spec.partition(":")
    raw = macros.get(name)
    if raw is None:
        return None
    value = as_number(raw)
    if value is None:
        return None
    if kind == "floor":
        return implied_n(value)
    if kind == "count":
        return int(value) if float(value).is_integer() else None
    raise SystemExit(f"unknown source {spec!r} in the registry")


def multiples(value: float, step: float, shown: int) -> list[int]:
    """Which integer multiples of ``step`` the printed ``value`` could be.

    The printed value stands for an interval half a unit wide in its last
    decimal place, so the question is which grid points fall inside it. One
    candidate settles the matter; none means the value is off the grid; more
    than one means it was printed too coarsely to say.

    The interval is closed, and a grid point can land exactly on its edge: two
    floors at six families is 0.0625, which rounds to half even and prints
    0.062, and the difference then evaluates to 0.0005000000000000004 rather
    than to 0.0005. Comparing against the half alone would call that p off the
    grid, a finding against a value that is exactly where it should be. The
    slack is far below any decimal a generator prints and far above the
    representation error of one.
    """
    half = max(0.5 * 10.0 ** -shown, 1e-12) + 1e-12
    centre = value / step
    found = []
    for k in range(max(1, math.floor(centre) - 1), math.ceil(centre) + 2):
        if k >= 1 and abs(k * step - value) <= half:
            found.append(k)
    return found


def audit() -> list[dict]:
    """Every registered p, classified against the floor its n implies."""
    files = read_macros()
    rows = []
    for group in REGISTRY:
        macros = files.get(group.file, {})
        n = resolve_n(group, macros)
        holm = resolve_holm(group, macros)
        # ``step`` is the spacing of the values the test can return; ``floor``
        # is the smallest of them. They differ only under Holm, and the
        # difference is why an adjusted p of middle rank is not misread as an
        # approximation.
        step = None if n is None else 2.0 ** (1 - n)
        floor = None if (step is None or holm is None) else min(1.0,
                                                                holm * step)
        for name in group.members:
            raw = macros.get(name)
            row = {"file": group.file, "p": name, "n": n, "holm": holm,
                   "floor": floor, "step": step, "raw": raw,
                   "source": group.source,
                   "restates": DUPLICATES.get((group.file, name))}
            if raw is None:
                row["verdict"] = "MISSING"
                rows.append(row)
                continue
            value = as_number(raw)
            shown = decimals(raw)
            row["value"] = value
            row["shown"] = shown
            if value is None or floor is None:
                row["verdict"] = "UNREADABLE"
            elif step < 0.5 * 10.0 ** -shown:
                row["verdict"] = "UNRESOLVABLE"
            else:
                ks = multiples(value, step, shown)
                if not ks:
                    row["verdict"] = "OFF GRID"
                elif len(ks) > 1:
                    row["verdict"] = "AMBIGUOUS"
                elif ks[0] == holm:
                    row["verdict"] = "ON FLOOR"
                    row["exactly"] = abs(value - floor) <= 1e-12
                elif ks[0] < holm:
                    # Below the smallest value the adjustment can return.
                    row["verdict"] = "BELOW FLOOR"
                    row["k"] = ks[0]
                else:
                    row["verdict"] = "ABOVE"
                    row["k"] = ks[0]
            rows.append(row)
    return rows


def generated_files() -> list[str]:
    """Every generated macro file, whether or not it currently holds one."""
    return sorted(p.name for p in GEN.glob("macros*.tex") if p != OUT)


def unclassified_files() -> list[str]:
    """Generated macro files the registry neither reaches nor excuses."""
    known = set(COVERED) | set(FILES_WITHOUT_P)
    return [name for name in generated_files() if name not in known]


def files_with_candidates() -> list[str]:
    """Generated files holding at least one number the gate would ask about.

    The denominator the coverage claim needs. A file with no such macro can
    be left out of the registry without anything going unexamined, so the
    pair worth reporting is this list against ``COVERED`` rather than every
    generated file against it.
    """
    files = read_macros()
    found = []
    for name in generated_files():
        values = (as_number(raw) for raw in files.get(name, {}).values())
        if any(v is not None and 0.0 <= v <= 1.0 for v in values):
            found.append(name)
    return found


def unregistered() -> list[str]:
    """Macros in a covered file that are neither registered nor excluded."""
    known = {(g.file, m) for g in REGISTRY for m in g.members}
    known |= {(e.file, m) for e in EXCLUSIONS for m in e.members}
    files = read_macros()
    loose = []
    for filename in COVERED:
        for name, raw in sorted(files.get(filename, {}).items()):
            value = as_number(raw)
            if value is None or not 0.0 <= value <= 1.0:
                continue
            if (filename, name) not in known:
                loose.append(f"{filename}: \\{name} = {raw}")
    return loose


def problems(rows=None) -> list[str]:
    """Everything that should stop the count being quoted."""
    rows = audit() if rows is None else rows
    out = []
    for row in rows:
        if row["verdict"] == "MISSING":
            out.append(f"{row['file']}: \\{row['p']} is registered but the "
                       "file does not define it")
        elif row["verdict"] == "UNREADABLE":
            out.append(f"{row['file']}: \\{row['p']} cannot be read as a "
                       "number, or its n cannot be resolved")
        elif row["verdict"] == "AMBIGUOUS":
            out.append(
                f"{row['file']}: \\{row['p']} renders {row['raw']}, which at "
                f"n={row['n']} could be any of several multiples of its floor "
                f"{row['floor']:.10g}; set it to the floor's precision")
        elif row["verdict"] == "BELOW FLOOR":
            out.append(
                f"{row['file']}: \\{row['p']} renders {row['raw']}, below the "
                f"{row['floor']:.10g} its test and Holm family of "
                f"{row['holm']} can reach; either the registry has the wrong "
                "n or Holm size, or the generator is adjusting over a "
                "smaller family than it declares")
        elif row["verdict"] == "ON FLOOR" and not row.get("exactly"):
            out.append(
                f"{row['file']}: \\{row['p']} renders {row['raw']} but sits "
                f"on a floor of {row['floor']:.10g}; a reader comparing the "
                "two sees a gap that rounding invented")
    out.extend(f"{text} is in a covered file but neither registered as a "
               "p-value nor excluded with a reason" for text in unregistered())
    out.extend(
        f"{name} is in report/generated but no registry entry names it and "
        "FILES_WITHOUT_P does not say it carries no p-values, so nothing in "
        "this audit has looked at it" for name in unclassified_files())
    return out


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


WORD = ("zero", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
        "twenty-one", "twenty-two", "twenty-three", "twenty-four",
        "twenty-five", "twenty-six", "twenty-seven", "twenty-eight",
        "twenty-nine", "thirty")


def numeral(n: int) -> str:
    return WORD[n] if 0 <= n < len(WORD) else f"{n:,}".replace(",", "{,}")


def main() -> None:
    rows = audit()
    family = [r for r in rows if r["n"] in FAMILY_SIZES
              and r["verdict"] in ("ON FLOOR", "ABOVE", "OFF GRID")
              and not r["restates"]]
    on_floor = [r for r in family if r["verdict"] == "ON FLOOR"]
    above = [r for r in family if r["verdict"] == "ABOVE"]
    off_grid = [r for r in family if r["verdict"] == "OFF GRID"]
    sizes = sorted({r["n"] for r in family})

    lines = [HEADER, "",
             macro("floorBoundTotal", len(family)),
             macro("floorBoundTotalWord", numeral(len(family))),
             macro("floorBoundOnFloor", len(on_floor)),
             macro("floorBoundOnFloorWord", numeral(len(on_floor))),
             macro("floorBoundAbove", len(above)),
             macro("floorBoundAboveWord", numeral(len(above))),
             macro("floorBoundApprox", len(off_grid)),
             macro("floorBoundApproxWord", numeral(len(off_grid))),
             macro("floorBoundSmallestN", min(sizes) if sizes else 0),
             macro("floorBoundLargestN", max(sizes) if sizes else 0),
             # The floors themselves, so a sentence about the design can quote
             # one without borrowing a macro from whichever analysis happens
             # to emit a floor of the right value. \permPFloor holds 0.015625
             # and would read correctly in such a sentence while meaning only
             # the permutation table's floor.
             macro("floorBoundFloorAtSmallestN",
                   exact(2.0 ** (1 - min(sizes))) if sizes else "0"),
             macro("floorBoundFloorAtLargestN",
                   exact(2.0 ** (1 - max(sizes))) if sizes else "0"),
             macro("floorBoundFiles", len({r["file"] for r in family})),
             # Coverage, as a pair rather than a single number, because one
             # number cannot distinguish a registry that reaches everything
             # from one whose reach defines what it looks at. The first counts
             # the generated files holding any value the gate would ask
             # about; the second counts those a registry entry names, and the
             # third those the first counts and the second does not, each of
             # which FILES_WITHOUT_P excuses by saying what it holds instead.
             # A file outside all three is what the gate refuses.
             # The third closes the arithmetic. Without it the pair invites
             # the subtraction 17 minus 11 and the reading "six files nobody
             # examined", when those six are the ones FILES_WITHOUT_P excuses
             # by name and by what they hold. A coverage number that invites
             # a wrong subtraction is the same defect wearing a new face.
             macro("floorBoundFilesWithNumbers",
                   len(files_with_candidates())),
             macro("floorBoundFilesRegistered", len(COVERED)),
             macro("floorBoundFilesNoTest",
                   len([f for f in files_with_candidates()
                        if f not in COVERED]))]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"registered p-values: {len(rows)}; family-level: {len(family)}; "
          f"on floor: {len(on_floor)}; above: {len(above)}; "
          f"off the exact grid: {len(off_grid)}")
    for row in rows:
        extra = ""
        if row["verdict"] == "ABOVE":
            extra = f"  = {row['k']}x floor"
        print(f"  {row['verdict']:12s} n={str(row['n']):<4s} "
              f"holm={row['holm']}  {row['file']:28s} "
              f"\\{row['p']} = {row.get('raw')}{extra}")

    found = problems(rows)
    if found:
        print(f"\n{len(found)} problems:")
        for text in found:
            print(f"  ! {text}")
    else:
        print("\nno problems")


if __name__ == "__main__":
    main()
