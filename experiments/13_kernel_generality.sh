#!/usr/bin/env bash
# Is the transfer gain an artefact of ECFP4 at radius 2?
#
# Reviewer 2 asked whether the findings hold "under an alternative molecular
# kernel". Every GP here consumes a precomputed Gram matrix rather than
# molecules, so an alternative representation needs a different K and no
# change to any model. These cells are the generality sweep's own cells, at
# the same budgets, histories, seeds and repeats, with the representation as
# the only difference.
#
# The arms are stl and mt. The flexible covariance was answered separately in
# 07_generality.sh and adding it here would triple the cost while varying two
# things at once.
#
# Three representations, each varying a different axis. Gram correlation
# against ECFP4 is measured per family by scripts/kernel_departure.py, over
# the campaign's own filtered blocks, and written to
# results/kernel_departure.json. Worst case across the seven families:
#   maccs   0.867  what counts as a feature, 166 expert keys not hashed
#                  environments. The furthest departure available.
#   rdkit   0.919  the shape of a feature, linear paths not circular
#                  atom environments.
#   ecfp6   0.995  neighbourhood size, radius 3 not 2. A NEAR-CONTROL rather
#                  than evidence: a kernel this close to the original should
#                  reproduce the original gain, and if it does not, the
#                  harness is wrong rather than the representation.
#
# The spread across families is wide and it is why the gate below is stated on
# the worst case. RDKit path falls to 0.495 on one family and rises to 0.919
# on another, so a rule read off a single family would call it a departure or
# a near-copy depending which family was chosen.
#
# ecfp4_count reaches 0.984 and is deliberately NOT in the pre-registered set.
# It is the second-weakest departure, costs 35s a cell to build, and a fourth
# member would lift the Holm-adjusted floor to 0.125 at six families. If a
# reviewer asks, it runs as exploratory, outside the Holm family, with its
# correlation stated.
#
# PRE-REGISTERED READING, fixed before the first cell ran. Per representation,
# on the family-level mean of mt - stl in recall points:
#   preserved  mean >= +2.79 and positive in at least n-1 families
#   degraded   positive below +2.79, or positive in more than half the
#              families but fewer than n-1
#   absent     mean <= 0, or positive in at most half the families
# +2.79 is the lower bound of the existing ECFP4 gain's 95% interval, so it
# is the smallest gain those data are already consistent with rather than a
# threshold chosen once these numbers existed.
#
# The headline is gated on departure. "The gain is not an ECFP4 artefact" may
# be asserted only if `preserved` holds for a representation whose Gram
# correlation with ECFP4 stays below 0.90 in EVERY family, which is the worst
# case above rather than a mean or a favourable family. A representation that
# departs in six families and nearly copies ECFP4 in the seventh has not been
# tested on that seventh, and the sweep reports a family-level mean in which
# that family votes. On the measured numbers only `maccs` clears this gate.
# Preservation under ecfp6 alone does not license the claim, and neither does
# preservation under rdkit alone.
#
# Writes OUT/kernel/kern_<representation>_<family>_b<budget>.json
#
# Override the representations or the cells, for example a quick check:
#   REPEATS=2 KERN_CELLS="cathepsin:37" bash experiments/13_kernel_generality.sh
source "$(dirname "$0")/common.sh"

KERN_OUT="${KERN_OUT:-$OUT/kernel}"
mkdir -p "$KERN_OUT"

# The real departures first, so a degradation shows up early rather than
# after an hour of near-copies.
KERN_REPS="${KERN_REPS:-maccs rdkit ecfp6}"

# Cathepsin is the seventh family and runs at history 20 rather than 50, for
# the pool-coverage reason set out in 07_generality.sh. Kept identical here
# so each cell is paired with its ECFP4 twin.
history_for() {
  case "$1" in
    cathepsin) echo 20 ;;
    *)         echo 50 ;;
  esac
}

run_kernel_cell() {   # representation, family, budget
  rep=$1; f=$2; b=$3
  dest="$KERN_OUT/kern_${rep}_${f}_b${b}.json"
  if [ -f "$dest" ]; then
    say "$f b$b $rep already done, keeping $dest"
    return 0
  fi
  h=$(history_for "$f")
  say "$rep: $f, budget $b, history $h, arms stl mt"
  $RUN --family "$f" --budget "$b" --history "$h" --acquisition ei \
       --representation "$rep" --arms stl mt --out "$dest"
}

# Same order and same cells as the generality sweep, cheapest first, so a
# partial sweep is still informative. Clean-pool sizes are cathepsin 167,
# mmp 248, dpp 300, cyp 335, hdac 378, pi3k 590, jak 904.
KERN_CELLS="${KERN_CELLS:-cathepsin:37 cathepsin:55 mmp:55 mmp:82 dpp:66 dpp:99 cyp:74 cyp:111 hdac:83 hdac:125 pi3k:130 pi3k:195 jak:200 jak:300}"

for rep in $KERN_REPS; do
  for c in $KERN_CELLS; do
    f=${c%:*}; b=${c#*:}
    run_kernel_cell "$rep" "$f" "$b"
  done
done

say "wrote $KERN_OUT"
