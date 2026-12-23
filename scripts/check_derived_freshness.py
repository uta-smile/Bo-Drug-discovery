"""Stop the build when a derived artefact is older than what it derives from.

    python scripts/check_derived_freshness.py

Some producers under ``results/`` are too expensive to re-run on every
regeneration. ``scripts/results_producer_audit.py`` lets those sit in its
EXEMPT list with the reason written down, which keeps the audit honest
about what it is not covering -- but an exemption on its own permits
exactly the failure the audit exists to prevent. The artefact goes stale,
the generator reads it, the macro is wrong, and nothing says so.

This is the cheap half of the guarantee. It re-runs nothing. It compares
modification times, and fails when an artefact is older than the newest
input it was derived from. A stale audit becomes a stopped build instead of
a quietly wrong number, at the cost of a few stat calls.

It also checks a second thing the orchestration audit cannot see. A
producer can be a stage and still not reproduce its own artefact, because
the stage runs it with default arguments and the artefact was built with
others. ``covariance_sign_audit.py`` defaults ``--repeats`` to 4 while its
committed artefact records 32, so staging it naively would have replaced a
5248-fit audit with roughly a 650-fit one -- same filename, same schema,
every number different, no failure anywhere. Where an artefact records the
fidelity it was built at, that value is checked against the producer's
default here.

Entries are declared rather than discovered. Discovery would have to guess
which inputs matter, and a guess that is too narrow fails open.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class Derived:
    """One artefact, what it is built from, and how to rebuild it."""

    def __init__(self, artefact, inputs, rebuild, fidelity=None,
                 producer=None):
        self.artefact = artefact        # path under results/
        self.inputs = inputs            # globs it is derived from
        self.rebuild = rebuild          # the command that refreshes it
        #: (key in the artefact JSON, argparse flag of the producer) whose
        #: values must agree, when the artefact records its own fidelity
        self.fidelity = fidelity
        self.producer = producer


DERIVED = (
    Derived(
        artefact="covariance_sign_audit.json",
        inputs=("generality/gen_ei_*.json",),
        rebuild="python scripts/covariance_sign_audit.py --repeats 32",
        fidelity=("repeats_per_family", "--repeats"),
        producer="covariance_sign_audit.py",
    ),
    Derived(
        artefact="logei_divergence.json",
        inputs=("generality/gen_ei_*.json", "generality/gen_logei_*.json"),
        rebuild="python scripts/logei_divergence_audit.py",
    ),
)


def argparse_default(script: Path, flag: str):
    """The declared default for one option of a producer."""
    tree = ast.parse(script.read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "attr", None) != "add_argument" or not node.args:
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and first.value == flag):
            continue
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                return kw.value.value
    return None


def check(entry: Derived) -> list[str]:
    problems = []
    art = RESULTS / entry.artefact
    if not art.exists():
        return [f"{entry.artefact} is missing; run: {entry.rebuild}"]
    art_mtime = art.stat().st_mtime
    newest, newest_name = 0.0, None
    for pattern in entry.inputs:
        for src in RESULTS.glob(pattern):
            m = src.stat().st_mtime
            if m > newest:
                newest, newest_name = m, src.relative_to(RESULTS).as_posix()
    if newest_name and newest > art_mtime:
        problems.append(
            f"{entry.artefact} is older than {newest_name}, which it is "
            f"derived from. Every macro built from it describes an earlier "
            f"sweep. Run: {entry.rebuild}")

    if entry.fidelity and entry.producer:
        key, flag = entry.fidelity
        script = ROOT / "scripts" / entry.producer
        if script.exists():
            declared = argparse_default(script, flag)
            try:
                recorded = json.loads(art.read_text(encoding="utf-8")).get(key)
            except (ValueError, OSError):
                recorded = None
            if recorded is not None and declared is not None \
                    and recorded != declared:
                problems.append(
                    f"{entry.artefact} records {key}={recorded}, but "
                    f"{entry.producer} defaults {flag} to {declared}. Running "
                    f"the producer with no arguments would overwrite the "
                    f"artefact at a different fidelity, keeping the filename "
                    f"and changing every number. Run: {entry.rebuild}")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    problems = []
    for entry in DERIVED:
        problems += check(entry)
    if problems:
        print("derived artefacts that are out of date or would be rebuilt "
              "at the wrong fidelity:")
        for line in problems:
            print(f"  {line}")
        return 1
    if not args.quiet:
        print(f"all {len(DERIVED)} declared derived artefacts are newer than "
              "their inputs and reproduce at their recorded fidelity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
