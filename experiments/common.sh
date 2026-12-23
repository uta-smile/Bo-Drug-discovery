# Shared settings for the experiment scripts. Sourced by each script, not run directly.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Optional overrides, for example a quick check on one family:
#   REPEATS=2 OUT=results/quick CELLS="cyp:111" bash experiments/01_family_comparison.sh
#   REPEATS  repeats per primary target (the paper uses 32)
#   OUT      folder the campaign results are written to (the paper reads results/)
#   CELLS    family:budget cells for scripts 01 and 03 (default: both budgets of
#            the six families those scripts run at --history 50; see below)
#   LARGE    family:budget cells for script 06 (default: the larger budget of each
#            of those same six families)
#   WORKERS  parallel workers for the crossed experiment (default 4)
#
# WHY CATHEPSIN IS NOT IN CELLS OR LARGE. The seventh family is a seventh cell
# list, not two more entries here. Scripts 01, 03 and 06 pass --history 50 as a
# literal on their own command lines; neither variable can carry a history, so a
# `cathepsin:37` added here would run at 50. Cathepsin's clean pool is 167
# compounds, so history 50 covers 3*50/167 = 0.90 of the library -- the
# degenerate end of the coverage axis that find_dense_blocks.py names as a
# reason not to run a family. It runs at history 20 (coverage 0.36) instead.
#
# Worse than wrong: scripts 01 and 03 write winleak_<fam>_b<b>.json,
# win32_<fam>_b<b>.json and sdrefu_<fam>_b<b>_{q0,shuf}.json -- the exact
# filenames experiments/08_seventh_family.sh already wrote at history 20. The
# degenerate runs would overwrite the good artefacts in place, under the names
# every consumer globs, with nothing to say they had changed.
#
# Cathepsin therefore lives in experiments/08_seventh_family.sh, which sets its
# own HISTORY. Scripts that need all seven in one sweep carry a per-family
# history of their own: see history_for() in 07_generality.sh and
# CATHEPSIN_CELLS/CATHEPSIN_HISTORY in 09_coverage_arm.sh. Add a seventh family
# the same way; do not widen CELLS.
REPEATS="${REPEATS:-32}"
OUT="${OUT:-results}"
WORKERS="${WORKERS:-4}"
CELLS="${CELLS:-jak:200 jak:300 cyp:74 cyp:111 dpp:66 dpp:99 hdac:83 hdac:125 mmp:55 mmp:82 pi3k:130 pi3k:195}"
LARGE="${LARGE:-jak:300 cyp:111 dpp:99 hdac:125 mmp:82 pi3k:195}"
mkdir -p "$OUT"

PY="uv run python"

# Every campaign in the paper uses batches of 10 and the runtime audit.
RUN="$PY scripts/dense_block_campaign.py --batch 10 --repeats $REPEATS --audit"

say() { printf '\n== %s\n' "$*"; }
