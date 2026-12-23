#!/usr/bin/env bash
# The coverage rung of the gain decomposition: how much of the multitask gain
# is bought by knowing *which* compounds the auxiliary panel already assayed,
# before any auxiliary *value* is read.
#
# `stl_avoid` is the arm that answers it. It fits the single-task surrogate on
# the primary observations alone -- byte-identical modelling to `stl` -- and
# then demotes the historically assayed compounds in the ranking. It never
# touches an auxiliary response (dense_block_campaign.py around lines 600, 682
# and 784: `hist_idx` is built from `aux_idx` only). Being value-free, it has
# the same expectation under measured, shuffled and randomized responses, so a
# single run per cell serves all three conditions of the decomposition.
#
# WHY THIS SCRIPT EXISTS. The main campaign files carry arms stl, mt and pooled
# only. `stl_avoid` is on disk just for six families at their larger budget, in
# results/family_sweep/fam_<fam>_uniform_q1.json. The decomposition needs it
# for all 14 cells, cathepsin included, so this fills the gap. Both arms are
# single-task, which is why 14 cells is cheap: no coregionalised fit anywhere.
#
# HISTORY. 50 everywhere the six original families appear, matching the uniform
# design of scripts 01 and 03 and of the family sweep. Cathepsin takes 20, for
# the reason set out at the head of experiments/08_seventh_family.sh: its pool
# is 167 compounds, so history 50 would cover 90% of the library and put the
# cell at the degenerate end of the coverage axis.
#
# ORDER. Cells run cheapest first, by pool size -- cathepsin 167, mmp 248,
# dpp 300, cyp 335, hdac 378, pi3k 590, jak 904 -- so an interrupted run still
# leaves a usable majority of the families behind.
#
# RESUMABLE. A cell whose output already exists is skipped, announced rather
# than silently passed over. Delete the file to force a rerun.
#
# Writes OUT/coverage_<family>_b<budget>.json
#
# To undo: delete those 14 files.
source "$(dirname "$0")/common.sh"

# Pool sizes, smallest first. Families are named here only to ORDER the cells;
# the cells themselves still come from $CELLS, so an override is respected.
FAMILY_ORDER="${FAMILY_ORDER:-cathepsin mmp dpp cyp hdac pi3k jak}"

# The seventh family and its smaller history, appended to $CELLS as triples.
CATHEPSIN_CELLS="${CATHEPSIN_CELLS:-cathepsin:37 cathepsin:55}"
CATHEPSIN_HISTORY="${CATHEPSIN_HISTORY:-20}"
HISTORY="${HISTORY:-50}"

# family:budget:history triples, cheapest family first, smaller budget first.
plan=""
for fam in $FAMILY_ORDER; do
  for c in $CATHEPSIN_CELLS $CELLS; do
    [ "${c%:*}" = "$fam" ] || continue
    h="$HISTORY"
    case " $CATHEPSIN_CELLS " in *" $c "*) h="$CATHEPSIN_HISTORY" ;; esac
    plan="$plan ${c}:${h}"
  done
done

say "coverage arm over $(echo $plan | wc -w) cells, cheapest first"

for cell in $plan; do
  f=${cell%%:*}; rest=${cell#*:}; b=${rest%%:*}; h=${rest#*:}
  dest="$OUT/coverage_${f}_b${b}.json"
  if [ -f "$dest" ]; then
    say "skipping $f, budget $b: $dest exists"
    continue
  fi
  say "$f, budget $b, uniform history $h, coverage arm"
  $RUN --family "$f" --budget "$b" --history "$h" \
       --arms stl stl_avoid --out "$dest"
done

say "done; run scripts/decompose_gain.py to build the decomposition"
