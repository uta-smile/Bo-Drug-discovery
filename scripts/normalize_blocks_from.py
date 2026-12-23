"""Backfill `provenance.blocks_from` to a repository-relative path.

    python scripts/normalize_blocks_from.py results/kiba_c1 --dry-run
    python scripts/normalize_blocks_from.py results/kiba_c1

`block_provenance` records `--blocks-from` exactly as the caller gave it, so a
run launched with an absolute path stores one. A later diff of two cells in the
same panel then shows a provenance difference that no measured quantity depends
on, and a result cut on Windows does not match one cut on Linux. The path
transform lives in `run_kiba_c1.repo_relative` and is imported rather than
restated, so the writer and this backfill cannot drift into agreeing only by
coincidence.

WHY THIS EDITS TEXT RATHER THAN RE-SERIALISING. `json.load` followed by
`json.dump` rewrites the whole file: key order survives in CPython but float
formatting and separators need not, and a provenance fix that produces
whitespace churn across every measured cell is one somebody has to audit line
by line to be sure it changed nothing. So exactly one JSON-encoded string is
replaced, found by its encoded form, and every other byte is left alone.

WHAT IT REFUSES TO DO. It does not touch any other field; it does not create
`blocks_from` where there is none; it does not run if the encoded value is not
found exactly once; and it verifies, for every file, that the document is
unchanged once `blocks_from` is removed from both sides. That check is the
point of the exercise, so it is not optional and not a flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_kiba_c1 import repo_relative  # noqa: E402

FIELD = "blocks_from"


def fingerprint(text: str) -> str:
    """A hash of the document with `blocks_from` removed.

    Canonicalised with sorted keys so the comparison is about content and not
    about the order a re-serialisation happened to produce. Floats go through
    `repr` via `json.dumps`, which round-trips exactly, so a moved measured
    value cannot hide here.
    """
    doc = json.loads(text)
    prov = doc.get("provenance")
    if isinstance(prov, dict):
        prov.pop(FIELD, None)
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()


def normalise(path: Path, *, dry_run: bool):
    """Returns (status, before, after). Raises if the document would move."""
    text = path.read_text(encoding="utf-8")
    doc = json.loads(text)
    current = (doc.get("provenance") or {}).get(FIELD)
    if current in (None, ""):
        return "no-field", None, None

    target = repo_relative(current)
    if current == target:
        return "already", current, current

    old_encoded = f'"{FIELD}": {json.dumps(current)}'
    new_encoded = f'"{FIELD}": {json.dumps(target)}'
    found = text.count(old_encoded)
    if found != 1:
        raise SystemExit(
            f"{path}: found the encoded {FIELD} {found} times, expected once; "
            "refusing to guess which occurrence to replace")

    updated = text.replace(old_encoded, new_encoded)
    before, after = fingerprint(text), fingerprint(updated)
    if before != after:
        raise SystemExit(
            f"{path}: the document changed outside {FIELD}\n"
            f"  before {before}\n  after  {after}")
    # Belt as well: only the one field may differ, read back through the parser.
    reparsed = json.loads(updated)
    if reparsed["provenance"][FIELD] != target:
        raise SystemExit(f"{path}: {FIELD} did not take the new value")
    if not dry_run:
        path.write_text(updated, encoding="utf-8")
    return "normalised", current, target


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", type=Path,
                   help="directory of campaign result JSONs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    directory = args.directory if args.directory.is_absolute() \
        else ROOT / args.directory
    files = sorted(directory.glob("*.json"))
    if not files:
        raise SystemExit(f"no JSON under {directory}")

    counts = {"normalised": 0, "already": 0, "no-field": 0}
    for path in files:
        status, before, after = normalise(path, dry_run=args.dry_run)
        counts[status] += 1
        if status == "normalised":
            verb = "would rewrite" if args.dry_run else "rewrote"
            print(f"{verb} {path.name}\n    {before}\n -> {after}")
    print(f"\n{len(files)} files: {counts['normalised']} normalised, "
          f"{counts['already']} already relative, "
          f"{counts['no-field']} without the field")
    print("every rewritten document is byte-identical once "
          f"{FIELD} is removed from both sides")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
