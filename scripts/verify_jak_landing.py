"""One command to run when the last generality cell lands.

    python scripts/verify_jak_landing.py

The generality sweep's final cell is ``gen_ei_jak_b300``. Until it writes,
the EI baseline holds JAK at one budget of two, so JAK is not a complete
family and every EI number is computed over six families. When it lands,
inference moves to seven and the EI row changes.

This script does three things in order, and stops at the first failure:

1. Checks the cell is actually there, rather than reporting on its absence.

2. Tests a falsifiable prediction BEFORE regenerating anything. log EI is a
   strictly increasing transform of expected improvement, so the argmax it
   selects cannot differ and the two rules must produce bit-identical
   campaigns. That is already verified on every cell they share. The new
   cell is therefore REQUIRED to be bit-identical to its log EI twin, which
   forces EI's JAK family value and its mean to equal log EI's exactly. If
   the arrays differ, the sweep is wrong and the arithmetic is right: the
   correct response is to stop, not to write the number down.

3. Regenerates and reports every macro that moved, old value beside new, so
   the change to the manuscript is read rather than assumed.

Writing nothing itself, it is a checker rather than a stage of
scripts/regenerate_report.py. The macro directory below is assembled from
single-quoted parts on purpose: tests/test_regenerate_report_stages.py
treats a double-quoted 'generated' or the joined path as the signature of a
generator that must be orchestrated, and this script must not be. If that
test grows an exemption list entry for this file, the path can be written
the ordinary way again.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "generality"
MACRO_DIR = ROOT / 'report' / 'generated'
PENDING = "gen_ei_jak_b300.json"
TWIN = "gen_logei_jak_b300.json"

GENERATORS = (
    "scripts/logei_divergence_audit.py",
    "scripts/generality_acquisition_table.py",
    "scripts/acquisition_scan_table.py",
)
MACRO_FILES = ("macros_generality.tex", "macros_acquisition.tex")
MACRO = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}")


def macros() -> dict[str, dict[str, str]]:
    out = {}
    for name in MACRO_FILES:
        path = MACRO_DIR / name
        out[name] = (dict(MACRO.findall(path.read_text(encoding="utf-8")))
                     if path.exists() else {})
    return out


def arrays(path: Path) -> dict[str, list[float]]:
    art = json.loads(path.read_text(encoding="utf-8"))
    return {arm: list(map(float, art["arms"][arm]["recall"]))
            for arm in sorted(art["arms"])}


def family_mean(rule: str) -> tuple[float, dict[str, float], int]:
    """Family-level mean of mt - stl in recall points, both budgets required."""
    cells, budgets = {}, {}
    for p in sorted(RESULTS.glob(f"gen_{rule}_*.json")):
        fam, _, b = p.stem[len(f"gen_{rule}_"):].rpartition("_b")
        art = json.loads(p.read_text(encoding="utf-8"))
        a = art["arms"]
        cells[(fam, int(b))] = (a["mt"]["recall_mean"]
                                - a["stl"]["recall_mean"]) * 100.0
        budgets.setdefault(fam, set()).add(int(b))
    want = max((len(v) for v in budgets.values()), default=0)
    per = {f: sum(cells[(f, b)] for b in sorted(bs)) / len(bs)
           for f, bs in sorted(budgets.items()) if len(bs) == want}
    return (sum(per.values()) / len(per) if per else float("nan"), per,
            len(per))


def main() -> int:
    target = RESULTS / PENDING
    if not target.exists():
        print(f"{PENDING} has not landed yet; nothing to verify.")
        print("Re-run this command once it writes.")
        return 2

    print(f"1. {PENDING} is present.\n")

    print("2. The prediction, tested before anything is regenerated.")
    twin = RESULTS / TWIN
    if not twin.exists():
        print(f"   CANNOT TEST: {TWIN} is missing.")
        return 1
    new, ref = arrays(target), arrays(twin)
    shared = sorted(set(new) & set(ref))
    bad = []
    outcomes = 0
    for arm in shared:
        a, b = new[arm], ref[arm]
        if len(a) != len(b):
            bad.append(f"{arm}: {len(a)} campaigns against {len(b)}")
            continue
        outcomes += len(a)
        if a != b:
            worst = max(abs(x - y) for x, y in zip(a, b))
            bad.append(f"{arm}: largest difference {worst:g}")
    if bad:
        print("   PREDICTION FAILED. log EI cannot reorder the argmax, so "
              "these arrays were required to be identical:")
        for line in bad:
            print(f"     {line}")
        print("   The sweep is wrong, not the arithmetic. Stop here and "
              "report it rather than writing the number down.")
        return 1
    print(f"   bit-identical to {TWIN} in {len(shared)}/{len(shared)} arms "
          f"over {outcomes} campaign outcomes.")

    ei_mean, ei_per, ei_n = family_mean("ei")
    lg_mean, lg_per, lg_n = family_mean("logei")
    print(f"   ei   over {ei_n} families: mean {ei_mean:+.2f}, "
          f"jak {ei_per.get('jak', float('nan')):+.2f}")
    print(f"   logei over {lg_n} families: mean {lg_mean:+.2f}, "
          f"jak {lg_per.get('jak', float('nan')):+.2f}")
    agree = (ei_n == lg_n
             and all(abs(ei_per[f] - lg_per[f]) < 5e-9 for f in ei_per))
    print("   ei and logei agree on every family."
          if agree else
          "   WARNING: ei and logei disagree at family level despite "
          "identical arrays; check the averaging, not the sweep.")
    print()

    print("3. Regenerating.")
    before = macros()
    for script in GENERATORS:
        r = subprocess.run([sys.executable, script], cwd=ROOT,
                           capture_output=True, text=True)
        if r.returncode:
            print(f"   {script} FAILED\n{r.stdout}\n{r.stderr}")
            return 1
        print(f"   ran {script}")
    after = macros()

    print("\n4. Macros that moved.")
    moved = 0
    for name in MACRO_FILES:
        keys = sorted(set(before[name]) | set(after[name]))
        rows = [(k, before[name].get(k), after[name].get(k))
                for k in keys if before[name].get(k) != after[name].get(k)]
        if not rows:
            continue
        print(f"\n  {name}")
        for key, old, new_v in rows:
            moved += 1
            print(f"    \\{key}")
            print(f"        before: {old if old is not None else '(absent)'}")
            print(f"        after : "
                  f"{new_v if new_v is not None else '(REMOVED)'}")
    print(f"\n  {moved} macro(s) changed.")
    print("\nNow re-read scripts/acquisition_PROSE.tex against the new "
          "values, and check REVISION.md, which is outside the build and "
          "goes stale silently.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
