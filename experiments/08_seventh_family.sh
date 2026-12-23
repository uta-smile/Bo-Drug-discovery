#!/usr/bin/env bash
# A seventh protein family, for the statistical resolution RECOMB Reviewer 2
# asked about. With six families the two-sided signed-rank floor is 0.03125,
# which Holm adjustment over the two planned contrasts doubles to 0.0625: the
# test cannot reject at 5% however large the effect. At seven the floor is
# 0.015625 and the adjusted value is 0.03125.
#
# Default family: cathepsin (CTSB, CTSK, CTSL, CTSS), a cysteine protease and
# so a seventh mechanistic class. Its block was cut by the same automated dense
# block scan as the other nine in the registry and has been on disk unused. It
# shares at most 6 compounds with any of the six families already reported.
#
# WHY THE HISTORY IS SMALLER HERE. Coverage is 3*HISTORY/n_pool. The cathepsin
# pool is 167 compounds, so the usual HISTORY=50 would cover 90% of the
# library: the degenerate end of the coverage axis, which find_dense_blocks.py
# names as a reason not to run a family. HISTORY=20 gives 0.36, which sits
# between PI3K (0.25) and HDAC (0.40), inside the range the six already span.
# The deviation holds *coverage* comparable rather than holding HISTORY
# comparable, and coverage is the quantity the paper's C4 and C5 reason about.
# State it in the paper; it is a deliberate choice, not an oversight.
#
# Runs the script 01 conditions and the script 03 uniform nulls together.
# family_inference_audit.py intersects all four conditions per cell, so running
# only some of them reports a pairing problem rather than a usable result.
#
# Writes the same filenames the existing consumers glob for, so a new family is
# picked up with no further wiring:
#   OUT/winleak_<family>_b<budget>.json        uniform history
#   OUT/win32_<family>_b<budget>.json          withheld history
#   OUT/sdrefu_<family>_b<budget>_q0.json      uniform, randomized responses
#   OUT/sdrefu_<family>_b<budget>_shuf.json    uniform, shuffled responses
#
# To undo: delete those eight files.
source "$(dirname "$0")/common.sh"

FAMILY="${FAMILY:-cathepsin}"
HISTORY="${HISTORY:-20}"
BUDGETS="${BUDGETS:-37 55}"

say "$FAMILY at history $HISTORY, budgets $BUDGETS"

for b in $BUDGETS; do
  say "$FAMILY, budget $b, uniform history"
  $RUN --family "$FAMILY" --budget "$b" --history "$HISTORY" --arms stl mt pooled \
       --out "$OUT/winleak_${FAMILY}_b${b}.json"

  say "$FAMILY, budget $b, withheld history"
  $RUN --family "$FAMILY" --budget "$b" --history "$HISTORY" --arms stl mt pooled \
       --history-excludes-top --out "$OUT/win32_${FAMILY}_b${b}.json"

  say "$FAMILY, budget $b, uniform history, randomized responses"
  $RUN --family "$FAMILY" --budget "$b" --history "$HISTORY" --aux-quality 0 \
       --arms stl mt pooled --out "$OUT/sdrefu_${FAMILY}_b${b}_q0.json"

  say "$FAMILY, budget $b, uniform history, shuffled responses"
  $RUN --family "$FAMILY" --budget "$b" --history "$HISTORY" --aux-shuffle \
       --arms stl mt pooled --out "$OUT/sdrefu_${FAMILY}_b${b}_shuf.json"
done

say "done; rerun scripts/family_inference_audit.py to see the family count"
