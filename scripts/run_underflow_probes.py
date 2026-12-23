"""Re-run every expected-improvement underflow probe.

    python scripts/run_underflow_probes.py
    python scripts/run_underflow_probes.py --check

``scripts/ei_underflow_probe.py`` answers Reviewer 3's numerical objection
one cell at a time, and takes the cell on its command line. Six probes are
reported in the supplement, and ``scripts/acquisition_scan_table.py`` reads
all six through a glob to build the \\eiUnderflow macros.

That generator is a stage of ``scripts/regenerate_report.py``; the probe is
not, and cannot be, because it has no single invocation. The result was a
hole: the documented regeneration command rebuilt the underflow macros from
whatever the probe had last left in results/, with no step that refreshed
them and no check that could notice. This file closes it by being the one
invocation the orchestrator can call.

The probe set is written out here rather than discovered from the files on
disk. Discovery would make the set self-confirming: delete a probe and the
driver would simply stop running it, and the macros would quietly describe
five cells while the prose said six. Declaring it means
tests/test_run_underflow_probes.py can compare this list against both the
artefacts and the supplement's count, and fail when they drift apart.

Each entry reproduces the stored artefact exactly, which the probe checks
for itself through --verify.

COST, measured rather than assumed. These are not quick. One timing of the
smallest cell suggested seconds and that was wrong: cathepsin b37 has a
167-compound pool and takes about 6 seconds, but cyp b111 took 5m46s and
hdac b83 3m44s, and cost scales with the pool rather than the budget. The
whole set is tens of minutes, which is a real addition to the documented
regeneration command. It is still the right trade: the alternative is
macros rebuilt from whatever the probe last left on disk, which no check in
this repository could see. If the cost becomes intolerable, measure it and
decide deliberately -- do not quietly drop the stage.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROBE = "scripts/ei_underflow_probe.py"

# family, budget, history, repeats, withheld history, artefact to reproduce
PROBES = (
    ("cathepsin", 37, 20, 32, False, "results/generality/gen_ei_cathepsin_b37.json"),
    ("cyp", 111, 50, 32, False, "results/generality/gen_ei_cyp_b111.json"),
    ("hdac", 83, 50, 32, False, "results/generality/gen_ei_hdac_b83.json"),
    ("mmp", 55, 50, 32, False, "results/generality/gen_ei_mmp_b55.json"),
    # The withheld-history design, which is the one the acquisition scan
    # runs. Verified against win_* rather than a generality cell, so these
    # two do not wait on the generality sweep.
    ("mmp", 55, 50, 8, True, "results/win_mmp_b55.json"),
    ("jak", 300, 50, 8, True, "results/win_jak_300.json"),
)


def out_name(family: str, budget: int, withheld: bool) -> str:
    return (f"ei_underflow_{family}_b{budget}"
            f"{'_withheld' if withheld else ''}.json")


def command(family, budget, history, repeats, withheld, verify, out: Path):
    argv = [sys.executable, PROBE, "--family", family,
            "--budget", str(budget), "--history", str(history),
            "--repeats", str(repeats), "--out", str(out)]
    if withheld:
        argv.append("--history-excludes-top")
    if verify and (ROOT / verify).exists():
        argv += ["--verify", verify]
    return argv


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true",
                   help="re-run into a temporary directory and compare, "
                        "writing nothing; nonzero exit if any probe moved")
    args = p.parse_args(argv)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="underflow_")) if args.check else None
    moved, missing_verify = [], []
    try:
        for family, budget, history, repeats, withheld, verify in PROBES:
            name = out_name(family, budget, withheld)
            final = RESULTS / name
            target = (scratch / name) if args.check else final
            if not (ROOT / verify).exists():
                missing_verify.append(f"{name}: {verify} absent, probe runs "
                                      "without its reproduction check")
            cmd = command(family, budget, history, repeats, withheld,
                          verify, target)
            print(f"  {name} ...", end="", flush=True)
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                print(" FAILED")
                print(r.stdout, r.stderr, sep="\n")
                return 1
            if args.check:
                if not final.exists():
                    moved.append(f"{name}: not on disk at all")
                elif not filecmp.cmp(final, target, shallow=False):
                    moved.append(f"{name}: stored copy differs from a "
                                 "fresh run")
                print(" ok")
            else:
                print(f" wrote {final.relative_to(ROOT)}")
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)

    for note in missing_verify:
        print(f"  note: {note}")
    if args.check and moved:
        print("\nthese probe outputs are stale; run this script without "
              "--check:")
        for m in moved:
            print(f"  {m}")
        return 1
    if args.check:
        print(f"\nall {len(PROBES)} probe outputs reproduce exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
