#!/usr/bin/env bash
# Generality of the campaign result, against two restrictions the RECOMB
# reviews named. Both run the standard protocol on every family, so each is
# paired with the matching uniform-history cell from 01_family_comparison.
#
# Reviewer 2 asked whether the findings hold "under a more flexible task
# covariance matrix". The `mt` arm ties every pair of targets to one shared,
# nonnegative correlation. The `mt_free` arm fits each pair separately and may
# choose a negative one. Same model, same data, same seeds: the arms differ
# only in which task covariances the fit is allowed to pick from.
#
# Reviewer 3 asked to see "the acquisition function as a parameter to be
# adjusted in the experiments". Supplement S8.3 compares acquisitions on one
# frozen posterior; these are full sequential campaigns under each rule.
#   logei      stable log EI. Ranks as EI does wherever EI is representable,
#              so a difference isolates EI's underflow from EI's behaviour.
#   threshold  PI against the 80th percentile of observed primary values
#              instead of the running maximum, for the reviewer's point that
#              screening wants many actives rather than one record holder.
#
# Writes OUT/generality/gen_<acquisition>_<family>_b<budget>.json
#
# Stages, selected with STAGE (default both):
#   STAGE=covariance   the mt_free arm under EI
#   STAGE=acquisition  logei and threshold
#
# Override the cells with GEN_CELLS, for example a single quick check:
#   REPEATS=2 GEN_CELLS="cathepsin:37" STAGE=covariance bash experiments/07_generality.sh
source "$(dirname "$0")/common.sh"

STAGE="${STAGE:-both}"
GEN_OUT="${GEN_OUT:-$OUT/generality}"
mkdir -p "$GEN_OUT"

# Cathepsin is the seventh family. Its clean pool holds 167 compounds, so the
# 50-compound history the other six use would cover 90 percent of the pool and
# leave almost nothing to select from. It runs at history 20 instead, matching
# experiments/08_seventh_family.sh. Coverage is then 0.359, inside the
# 0.166 to 0.605 range the other six span.
history_for() {
  case "$1" in
    cathepsin) echo 20 ;;
    *)         echo 50 ;;
  esac
}

run_cell() {   # acquisition, family, budget, arms...
  acq=$1; f=$2; b=$3; shift 3
  dest="$GEN_OUT/gen_${acq}_${f}_b${b}.json"
  if [ -f "$dest" ]; then
    say "$f b$b $acq already done, keeping $dest"
    return 0
  fi
  h=$(history_for "$f")
  say "$f, budget $b, history $h, acquisition $acq, arms $*"
  $RUN --family "$f" --budget "$b" --history "$h" --acquisition "$acq" \
       --arms "$@" --out "$dest"
}

# Cheapest cell first, so a partial sweep is still informative. Clean-pool
# sizes are cathepsin 167, mmp 248, dpp 300, cyp 335, hdac 378, pi3k 590,
# jak 904; the mt_free fit costs several times the shared fit on the largest.
GEN_CELLS="${GEN_CELLS:-cathepsin:37 cathepsin:55 mmp:55 mmp:82 dpp:66 dpp:99 cyp:74 cyp:111 hdac:83 hdac:125 pi3k:130 pi3k:195 jak:200 jak:300}"

for c in $GEN_CELLS; do
  f=${c%:*}; b=${c#*:}

  if [ "$STAGE" = covariance ] || [ "$STAGE" = both ]; then
    run_cell ei "$f" "$b" stl mt mt_free
  fi

  if [ "$STAGE" = acquisition ] || [ "$STAGE" = both ]; then
    run_cell logei "$f" "$b" stl mt
    run_cell threshold "$f" "$b" stl mt
  fi
done

say "wrote $GEN_OUT"
