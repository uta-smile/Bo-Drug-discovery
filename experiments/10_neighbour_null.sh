#!/usr/bin/env bash
# C1b: the neighbourhood-restricted permutation null.
#
# WHAT C1 CANNOT ANSWER. C1 permutes each auxiliary column across the whole
# library and finds that the multi-task gain collapses from +10.60 to -1.56
# Recall@10 points, so correct compound-level pairing is worth about +12.16.
# That establishes that pairing matters. It does not establish that the
# auxiliary assay carries information *about that compound*: a whole-library
# permutation destroys chemistry-level and compound-level information at the
# same time, so a gain that comes entirely from "this region of chemical space
# is active" would collapse exactly the same way.
#
# WHAT THIS ADDS. Permute each auxiliary column only among chemically similar
# compounds. Chemistry-level information survives; compound-level identity does
# not. Read it as:
#   gain stays near the real gain      -> chemistry-level. A near neighbour's
#                                         auxiliary value would have done. The
#                                         auxiliary is a chemistry readout.
#   gain collapses toward the global   -> compound-specific, which is the
#   permutation (-1.56)                   strongest evidence this data can give
#                                         for genuine cross-target transfer.
# Sweeping the radius traces the curve between the identity permutation (tight)
# and the whole-library permutation (loose), and where it breaks is the
# chemical resolution at which the auxiliary signal lives.
#
# HOW IT CAN GIVE A MEANINGLESS ANSWER, and how to tell. At a tight threshold
# most compounds are alone in their neighbourhood and cannot be permuted at
# all; the "null" is then the identity and matches the real condition for
# reasons that have nothing to do with chemistry. Every run stores the fraction
# of compounds in singleton groups, the fraction of history values that
# actually moved, and the achieved Spearman correlation against the true
# values. scripts/neighbour_null_summary.py prints all three beside every
# number, and no number here is quotable without them.
#
# HISTORY SIZE IS PER FAMILY, NOT GLOBAL. Six families use H=50; cathepsin uses
# H=20 because its clean pool is 167 compounds and 3x50 would cover 90% of it
# (see 08_seventh_family.sh). The history is written into the cell list below
# rather than defaulted, so 50 cannot reach cathepsin by accident.
#
# CELL ORDER. Cheapest first by clean-pool size -- cathepsin 167, mmp 248, dpp
# 300, cyp 335, hdac 378, pi3k 590, jak 904 -- and, within that, every family's
# *smaller* budget before any family's larger one. Cost rises steeply with
# budget, because the surrogate is refitted on a growing set each round, so the
# second budget of a family can cost more than the first budget of the next one
# along. Ordering this way means that if the sweep is interrupted, what exists
# is a complete radius curve on as many families as possible rather than two
# budgets on a few: the inference unit is the family (seven of them are what
# gives the signed-rank test a floor below 5%), and two budgets on one family
# are averaged rather than counted twice, so the second budget sharpens a
# family's estimate while the first makes the family exist at all.
#
# Writes OUT/neighbour/nb_<family>_b<budget>_r<radius>.json
# Resumable: a cell whose output already exists is skipped.
#
# To undo: delete OUT/neighbour/.
source "$(dirname "$0")/common.sh"

# common.sh's RUN is `uv run python`; this project is pinned, so take the
# locked interpreter. Everything else about the invocation matches script 03.
# --potency is pinned deliberately, for comparability. Unset, it resolves
# from --source and returns `nanomolar` for the BindingDB block these cells
# use, so the two agree today; pinning states the assumption in the command
# instead of leaving it to resolution, and guarantees that a cell added later
# matches the ones already on disk, every one of which records
# potency=nanomolar. Verified: a pinned rerun reproduces a stored cell
# byte-for-byte. Keep it.
RUN_NB="uv run --locked python scripts/dense_block_campaign.py --potency nanomolar --batch 10 --repeats $REPEATS --audit"

# family:budget:history. History is explicit on every row on purpose.
NB_CELLS="${NB_CELLS:-\
cathepsin:37:20 mmp:55:50 dpp:66:50 cyp:74:50 hdac:83:50 pi3k:130:50 jak:200:50 \
cathepsin:55:20 mmp:82:50 dpp:99:50 cyp:111:50 hdac:125:50 pi3k:195:50 jak:300:50}"

RADII="${RADII:-0.3 0.4 0.5 0.6 0.7}"

mkdir -p "$OUT/neighbour"

for cell in $NB_CELLS; do
  f=${cell%%:*}; rest=${cell#*:}; b=${rest%%:*}; h=${rest#*:}
  for r in $RADII; do
    out="$OUT/neighbour/nb_${f}_b${b}_r${r}.json"
    if [ -f "$out" ]; then
      say "skip $f b$b r$r (already written)"
      continue
    fi
    say "$f, budget $b, history $h, uniform, neighbourhood permutation r=$r"
    $RUN_NB --family "$f" --budget "$b" --history "$h" \
            --aux-shuffle --aux-permutation-scope neighbour \
            --aux-permutation-radius "$r" \
            --arms stl mt --out "$out"
  done
done

say "done; run scripts/neighbour_null_summary.py for the retained-fraction curve"
