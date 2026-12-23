#!/usr/bin/env bash
# The matched-CORRELATION control. Companion to 12_rate_matched_control.sh,
# and the one that decides what mechanism 10_neighbour_null.sh may name.
#
# WHERE THIS SITS. Experiment 12 held the moved fraction fixed and showed the
# neighbourhood result is not an artefact of how much of the column was
# permuted: at equal permutation rate, a chemical neighbour's auxiliary value
# retains about half the pairing effect that a random partner does not. That
# settled one alternative explanation. It did not settle this one:
#
#   a neighbourhood permutation leaves the column correlated with truth at
#   Spearman ~0.72, while the rate-matched random control sits at ~0.30, and
#   this paper's own auxiliary-quality result says a better-correlated
#   auxiliary helps more.
#
# So "chemical structure is doing the work" and "retained correlation is doing
# the work" are, as things stand, the same measurement. A paper whose argument
# is that gains get reported without the control that separates two
# explanations cannot ship a headline with two explanations and one control.
#
# WHAT IS HELD FIXED. Family, budget, history size and design (uniform), seed,
# repeats, batch, acquisition, arms, the primary target column and the scoring
# -- and the achieved SPEARMAN correlation between the perturbed auxiliary
# column and the true one, matched cell by cell to what the neighbourhood run
# achieved in that same cell.
#
# WHAT VARIES. Only where the error sits.
#   neighbour  -- the column's values are a permutation of the true values,
#                 relocated among chemically similar compounds. The error is
#                 confined to compound identity; chemical structure survives;
#                 the marginal distribution is preserved exactly.
#   this run   -- the column is the true column mixed with Gaussian noise. The
#                 error is spread over every compound without regard to
#                 chemistry; the marginal is not a permutation of the truth.
#
# WHAT WOULD FALSIFY THE CHEMISTRY READING. Stated before the run, so the
# number is not interpreted after the fact. Contrast at the family level,
# signed-rank across families, on the retained fraction:
#   neighbour - noise significantly POSITIVE
#       the structure of the error matters beyond its scalar correlation.
#       Chemistry-preserving error is less damaging than diffuse error of the
#       same magnitude, and "chemistry-level information" names a mechanism.
#   the two INDISTINGUISHABLE (95% CI spans 0, or signed-rank p >= 0.05)
#       correlation with truth is a sufficient statistic. The limiting result
#       survives untouched -- a 0.5-Tanimoto neighbour's value really does
#       serve nearly as well -- but the mechanism must be stated as
#       correlation preservation, not as chemical structure. The chemistry
#       reading is falsified as a separate mechanism.
#   neighbour - noise significantly NEGATIVE
#       neighbour-substituted error is MORE damaging than diffuse noise at
#       equal correlation. That contradicts the chemistry reading outright and
#       would need its own explanation before anything here is publishable.
#
# MATCHING ON THE RIGHT STATISTIC. `--aux-quality` sets PEARSON exactly and
# Spearman only approximately (see molbo.metrics.degrade_to_rho), while the
# neighbourhood runs report Spearman. Passing the Spearman target straight
# through would miss by up to ~0.03 on CYP -- enough to make "equally
# correlated" false. scripts/calibrate_aux_quality.py bisects the Pearson
# setting onto the target Spearman offline, in under a second, and the run
# then measures and stores what it actually achieved so the match is
# auditable rather than asserted.
#
# RADIUS ORDER. 0.5 first across every family, then 0.6, then the rest: those
# two are where the headline sits and where experiment 12's contrast peaks, so
# the decisive comparison exists before the tidying does.
#
# Writes OUT/neighbour/nbq_<family>_b<budget>_r<radius>.json
# Resumable: a cell whose output exists, or whose neighbourhood run does not,
# is skipped.
#
# To undo: delete OUT/neighbour/nbq_*.json.
source "$(dirname "$0")/common.sh"

# --potency is pinned deliberately, for comparability. Unset, it resolves
# from --source and returns `nanomolar` for the BindingDB block these cells
# use, so the two agree today; pinning states the assumption in the command
# instead of leaving it to resolution, and guarantees that a cell added later
# matches the ones already on disk, every one of which records
# potency=nanomolar. Verified: a pinned rerun reproduces a stored cell
# byte-for-byte. Keep it.
RUN_Q="uv run --locked python scripts/dense_block_campaign.py --potency nanomolar --batch 10 --repeats $REPEATS --audit"

NB_CELLS="${NB_CELLS:-\
cathepsin:37:20 mmp:55:50 dpp:66:50 cyp:74:50 hdac:83:50 pi3k:130:50 jak:200:50 \
cathepsin:55:20 mmp:82:50 dpp:99:50 cyp:111:50 hdac:125:50 pi3k:195:50 jak:300:50}"

RADII="${RADII:-0.5 0.6 0.4 0.7 0.3}"

mkdir -p "$OUT/neighbour"

for r in $RADII; do
  for cell in $NB_CELLS; do
    f=${cell%%:*}; rest=${cell#*:}; b=${rest%%:*}; h=${rest#*:}
    src="$OUT/neighbour/nb_${f}_b${b}_r${r}.json"
    out="$OUT/neighbour/nbq_${f}_b${b}_r${r}.json"
    if [ ! -f "$src" ]; then
      say "skip $f b$b r$r (no neighbourhood run to match)"
      continue
    fi
    if [ -f "$out" ]; then
      say "skip $f b$b r$r (control already written)"
      continue
    fi
    rho=$(uv run --locked python -c "import json,sys;print(f\"{json.load(open(sys.argv[1]))['neighbour_null']['achieved_correlation_mean']:.6f}\")" "$src")
    q=$(uv run --locked python scripts/calibrate_aux_quality.py "$f" "$rho")
    say "$f, budget $b, history $h, noise-degraded to Spearman $rho (--aux-quality $q, matching r=$r)"
    $RUN_Q --family "$f" --budget "$b" --history "$h" \
           --aux-quality "$q" --arms stl mt --out "$out"
  done
done

say "done; scripts/neighbour_null_summary.py picks the controls up automatically"
