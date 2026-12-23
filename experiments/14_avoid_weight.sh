#!/usr/bin/env bash
# Is the coverage/acquisition sub-split a measurement, or an artefact of how
# hard `stl_avoid` avoids? This answers it by varying the avoidance strength
# and watching which quantities move.
#
# `--avoid-weight W` multiplies the acquisition value of every historically
# assayed compound by W (dense_block_campaign.py around line 804). EI is
# non-negative, so W interpolates: 1.0 leaves the ranking untouched and the arm
# IS `stl`, 0.0 drives those compounds to zero EI, and the flag left unset is
# the strict endpoint, -inf, which also outranks a tie at zero. Only the
# `stl_avoid` arm is affected, so the `stl` baseline in the same run stays a
# true reference and the two arms remain comparable across weights.
#
# THE POINT. In the gain decomposition,
#
#     COVERAGE    = D(stl_avoid)
#     ACQUISITION = D(mt, q0) - D(stl_avoid)
#
# so COVERAGE depends on the avoidance policy and ACQUISITION takes the mirror
# image, while their sum is D(mt, q0) -- which never mentions `stl_avoid` and
# therefore cannot move with W at all. If the numbers behave that way, the
# split between those two rungs is a modelling choice and must be reported as
# one, while their sum is the quantity a reviewer can hold the paper to.
#
# TWO FAMILIES, THE EXTREMES OF THE EFFECT. The size of COVERAGE tracks how
# much of the primary top-10 the auxiliary history happens to contain, because
# avoiding the history throws exactly that away. DPP captures 5.02 of the
# top-10 and shows COVERAGE -29.65; JAK captures 1.65 and shows -8.28. Running
# both says whether the policy dependence is general or a DPP quirk.
#
# Repeats stay at the campaign default (32, via common.sh), because both arms
# are single-task and the whole sweep costs well under a minute. Holding
# repeats fixed means these numbers drop straight beside the main table with
# no sample-size caveat attached.
#
# Writes OUT/avoidw_<family>_b<budget>_w<WWW>.json, where WWW is the weight
# times 100, zero padded. The strict endpoint is NOT rerun here: it is already
# on disk as OUT/coverage_<family>_b<budget>.json from script 09.
#
# To undo: delete those 8 files.
source "$(dirname "$0")/common.sh"

# The extremes of the history-capture axis, at their larger budget.
AW_CELLS="${AW_CELLS:-dpp:99 jak:300}"
# Strict (unset) comes from script 09; these span near-total avoidance to none.
AW_WEIGHTS="${AW_WEIGHTS:-0.0 0.25 0.5 1.0}"

say "avoid-weight sweep over $AW_CELLS at weights $AW_WEIGHTS"

for c in $AW_CELLS; do
  f=${c%:*}; b=${c#*:}
  for w in $AW_WEIGHTS; do
    # 0.25 -> 025, 1.0 -> 100. Printed, not parsed back: the weight is also
    # recorded inside the artefact, which is what the reader should trust.
    tag=$(awk -v w="$w" 'BEGIN{printf "%03d", w*100}')
    dest="$OUT/avoidw_${f}_b${b}_w${tag}.json"
    if [ -f "$dest" ]; then
      say "skipping $f b$b weight $w: $dest exists"
      continue
    fi
    say "$f, budget $b, uniform history, avoid weight $w"
    $RUN --family "$f" --budget "$b" --history 50 --avoid-weight "$w" \
         --arms stl stl_avoid --out "$dest"
  done
done

say "done; rerun scripts/decompose_gain.py to rebuild the sub-split table"
