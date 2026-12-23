#!/usr/bin/env bash
# Vary the number of auxiliary targets: the gain from one, two and three of
# them, over every subset of each size, on all seven families.
#
# WHAT BOUNDS THE AXIS. Every family holds four targets, so three auxiliaries
# per primary, so k=3 is the complete set. The sweep runs 1 to 3 because 3 is
# all there is. Two consequences, and they have to travel together because
# each alone invites the other misreading. g(3) re-measures the crossed
# experiment's measured arm under fresh history draws rather than estimating
# it independently, so agreement between the two is a seed-level reproduction
# and corroborates nothing. And nothing here speaks to a fourth auxiliary:
# a flattening between two and three is diminishing returns within the
# complete set, not saturation of an axis that continues past it.
#
# Seven subsets per primary, C(3,1) + C(3,2) + C(3,3), exhaustive at each
# size, so the count effect is not confounded with which auxiliary was drawn.
# The single-task arm is run once per cell and re-verified under a different
# subset; the summariser stops if it moved at all, because a baseline that
# shifts with the auxiliary set is not a baseline.
#
# History per auxiliary target is 50, and 20 for cathepsin, matching
# experiments/08_seventh_family.sh. The table is HISTORY and HISTORY_DEFAULT
# in scripts/auxiliary_count_sweep.py, beside BUDGETS; this script does not
# pass it, for the reason common.sh gives about CELLS.
#
# COST. About 5.9 CPU-hours at 32 repeats, of which jak is 5.0. jak is the
# only family at budget 300 against a 904-compound pool and sequential GP
# cost grows faster than linearly in both, so it costs 11 times pi3k per
# cell. Allow about an hour at six workers. A per-subset estimate summed over
# the seven subsets understates a real cell by four times and should not be
# used to schedule this.
#
# RESUME, as experiments/02_crossed_c1_c2.sh does. A finished cell is reused
# only when the settings recorded inside it are the ones this run would use,
# so resuming after a change of seed, budget, history table or generator
# version recomputes rather than stitching two designs into one result. Pass
# --fresh to the sweep to recompute regardless, or FRESH=1 here to move the
# whole stage aside first. This was added after a 50-minute cap killed the
# jak run 20 cells from the end; without it that cost the whole sweep again.
#
# The summariser refuses a family whose grid has holes, and families of
# unequal shape, so a sweep stopped part way is an error rather than a
# quietly smaller result. Running deliberately on fewer families is allowed
# and the count it ran at is declared in \auxFamilies.
#
# The secondary design, which holds total history fixed and so trades
# auxiliary count against per-target coverage, is --total-history on the
# sweep and --stage total on the summariser. It is not run here.
source "$(dirname "$0")/common.sh"

BASE="${AUXCOUNT_OUT:-results/auxiliary_count_v1}"

if [ "${FRESH:-0}" = 1 ] && [ -d "$BASE/full" ]; then
  previous="$BASE/full_previous_$(date +%Y%m%d_%H%M%S)"
  say "moving existing full stage to $previous"
  mv "$BASE/full" "$previous"
fi

say "auxiliary-count sweep: $REPEATS repeats per target, seven subsets each"
$PY scripts/auxiliary_count_sweep.py --repeats "$REPEATS" --workers "$WORKERS"

say "pre-registered tests, and the macros the manuscript reads"
$PY scripts/summarize_auxiliary_count.py --emit-tex
