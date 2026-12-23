#!/usr/bin/env bash
# Recompute every number, table, and generated figure in the paper from the
# saved results in results/, and write them to report/generated/.
# No campaign is rerun. Takes about two minutes.
#
# This is a thin wrapper. The list of generators, the order they run in, the
# flags each one needs, and the checks on what they produced all live in
# scripts/regenerate_report.py. Keeping them in one place is deliberate.
#
# This script used to carry its own list, and it fell behind: it ran 9 of the
# 15 generators and missed every one added during the revision, so the README
# claim that it rebuilt every number had quietly stopped being true. A second
# partial path is worse than none, because it looks authoritative.
#
# Add a new generator to STAGES in scripts/regenerate_report.py, not here.
#
# Arguments are passed straight through, so this also works:
#   bash experiments/reproduce_numbers.sh --check   # verify, writing nothing
source "$(dirname "$0")/common.sh"

say "regenerate report/generated from results/"
$PY scripts/regenerate_report.py "$@"
