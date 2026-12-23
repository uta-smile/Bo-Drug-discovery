#!/usr/bin/env bash
# The control that decides whether 10_neighbour_null.sh means anything.
#
# THE CONFOUND. Under the neighbourhood permutation the fraction of auxiliary
# values that actually move is not a free parameter: it falls as the radius
# tightens, because more compounds end up alone in their neighbourhood and
# cannot be permuted at all. So the retained fraction rising with radius and
# the moved fraction falling with radius are the same observation twice, and
# the radius curve on its own cannot say which is responsible. Read across the
# cells on disk at radius 0.5:
#
#   cell         moved   singleton   retained
#   mmp_b55      69.1%      13.3%        0.99
#   cyp_b74      44.7%      37.9%        0.96
#   dpp_b66      80.8%       7.3%        0.68
#   cathepsin_b55 75.7%     12.0%        0.47
#   cathepsin_b37 75.7%     12.0%        0.27
#
# CYP retains 96% of the pairing effect, but fewer than half its values could
# move. That is not evidence about chemistry; it is evidence that little was
# permuted. A reviewer would be right to throw the curve out on this basis.
#
# THE CONTROL. Hold the moved fraction fixed and take the chemistry away.
# `--aux-permutation-scope rate_matched` moves exactly the fraction asked for,
# choosing each value's replacement uniformly at random across the library
# instead of from a chemical neighbourhood. The target is read out of the
# matching neighbourhood run's own stored `moved_fraction`, so the two cells
# differ in one thing only: whether similarity chose the replacement.
#
# HOW TO READ IT.
#   neighbour retains substantially more than rate-matched
#       -> chemical similarity is doing the work. The auxiliary signal is
#          chemistry-level, and the radius curve means what it appears to.
#   the two are indistinguishable
#       -> the curve is an artefact of how much got permuted and says nothing
#          about chemistry. That is a clean negative and it is reportable; it
#          is much better than an overclaimed positive.
#
# The match is exact over the pool by construction and binomial at the history
# sites, which is what the model is actually fed. Every run stores the target
# fraction, the achieved fraction and the miss, so the match is auditable per
# cell rather than asserted; scripts/neighbour_null_summary.py prints the miss
# beside the comparison.
#
# Writes OUT/neighbour/rm_<family>_b<budget>_r<radius>.json
# Resumable: a cell whose output already exists, or whose neighbourhood run
# does not exist yet, is skipped. Safe to re-run as the main sweep fills in.
#
# To undo: delete OUT/neighbour/rm_*.json.
source "$(dirname "$0")/common.sh"

# --potency is pinned deliberately, for comparability. Unset, it resolves
# from --source and returns `nanomolar` for the BindingDB block these cells
# use, so the two agree today; pinning states the assumption in the command
# instead of leaving it to resolution, and guarantees that a cell added later
# matches the ones already on disk, every one of which records
# potency=nanomolar. Verified: a pinned rerun reproduces a stored cell
# byte-for-byte. Keep it.
RUN_RM="uv run --locked python scripts/dense_block_campaign.py --potency nanomolar --batch 10 --repeats $REPEATS --audit"

# Same grid and the same cheapest-first order as experiment 10, so a partial
# control pairs with a partial sweep family by family rather than at random.
NB_CELLS="${NB_CELLS:-\
cathepsin:37:20 mmp:55:50 dpp:66:50 cyp:74:50 hdac:83:50 pi3k:130:50 jak:200:50 \
cathepsin:55:20 mmp:82:50 dpp:99:50 cyp:111:50 hdac:125:50 pi3k:195:50 jak:300:50}"

RADII="${RADII:-0.3 0.4 0.5 0.6 0.7}"

mkdir -p "$OUT/neighbour"

for cell in $NB_CELLS; do
  f=${cell%%:*}; rest=${cell#*:}; b=${rest%%:*}; h=${rest#*:}
  for r in $RADII; do
    src="$OUT/neighbour/nb_${f}_b${b}_r${r}.json"
    out="$OUT/neighbour/rm_${f}_b${b}_r${r}.json"
    if [ ! -f "$src" ]; then
      say "skip $f b$b r$r (no neighbourhood run to match yet)"
      continue
    fi
    if [ -f "$out" ]; then
      say "skip $f b$b r$r (control already written)"
      continue
    fi
    # The moved fraction at the HISTORY SITES, which is what the model saw and
    # what the confound is stated in -- not the pool-wide figure.
    frac=$(uv run --locked python -c "import json,sys;print(f\"{json.load(open(sys.argv[1]))['neighbour_null']['moved_fraction']:.6f}\")" "$src")
    say "$f, budget $b, history $h, rate-matched random permutation at $frac (matching r=$r)"
    $RUN_RM --family "$f" --budget "$b" --history "$h" \
            --aux-shuffle --aux-permutation-scope rate_matched \
            --aux-permutation-move-fraction "$frac" \
            --arms stl mt --out "$out"
  done
done

say "done; scripts/neighbour_null_summary.py picks the controls up automatically"
