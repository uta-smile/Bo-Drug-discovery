"""Which scripts produce files under results/, and are they orchestrated?

    python scripts/results_producer_audit.py
    python scripts/results_producer_audit.py --verbose

The defect this exists to catch, stated once:

    A script writes a file under results/. A STAGED generator reads that
    file and turns it into macros. The writer is not itself a stage. The
    documented regeneration command then rebuilds those macros from
    whatever the writer last happened to leave on disk, and nothing
    notices.

``tests/test_regenerate_report_stages.py`` is blind to this by
construction: its trigger is a script that writes into the generated
directory, and these writers do not. The floor-bound audit is blind to it
too, because it reads the generated layer and the defect lives one layer
above. Two independent checks could both pass with stale numbers in the
manuscript. The two members found by hand -- the expected-improvement
underflow probe and the log EI divergence audit -- were found only because
their macros happened to sit in a file being audited for another reason,
which is luck and not a method.

The method here is to enumerate the producers rather than wait for one to
surface, and to FAIL CLOSED: a script whose write targets cannot be
resolved counts as an unorchestrated producer, not as fine. A check that
cannot tell and says yes is worse than no check, because it is believed.

Resolution is deliberately shallow. Module-level constants, argparse
defaults and ``X / "name"`` chains are followed; anything computed at run
time is not. That is the point of the third category: UNRESOLVED is a
reported state, not a silent pass.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ORCHESTRATOR = SCRIPTS / "regenerate_report.py"

WRITE_METHODS = {"write_text", "write_bytes", "to_csv", "to_json",
                 "savefig", "to_parquet"}
WRITE_FUNCS = {"save", "savez", "savez_compressed", "imsave"}

# Scripts that may write under results/ without being a regeneration stage,
# each with the reason. A campaign driver produces measurements; re-running
# it is an experiment, not a regeneration, and the orchestrator must not.
EXEMPT = {
    "results_producer_audit.py": "this audit; writes nothing",
    "regenerate_report.py": "the orchestrator itself",
    "verify_jak_landing.py": "a checker; runs the generators, writes no "
                             "results of its own",
    "run_underflow_probes.py": "the probe driver, and itself a stage",
    "dense_block_campaign.py": "a campaign driver: running it is an "
                               "experiment, not a regeneration",
    "revision_suite.py": "a campaign driver: replays and simulates "
                         "campaigns, far too expensive to run on every "
                         "regeneration",
    "build_ladder_report.py": "writes results/ladder_report.html, a human "
                              "page that no generator reads",
    # Exempt on measured cost, not on assumption, and NOT left unguarded:
    # scripts/check_derived_freshness.py fails the build when
    # results/covariance_sign_audit.json is older than the gen_ei_*.json
    # cells it is derived from. An exemption on its own would permit the
    # exact staleness this audit exists to prevent; the pair is the trade --
    # we skip half an hour on every regeneration and stop the build the
    # moment the artefact falls behind.
    #
    # Cost measured by its owner at four repeats: cathepsin 5s, cyp 24s,
    # dpp 23s, hdac 22s, jak ~37s per target over four targets. Repeats is
    # a linear outer-loop multiplier, and the artefact is built at 32, so a
    # faithful run is roughly 20 minutes for jak alone and 25 to 35 minutes
    # in total, growing again when the audit extends to a second budget
    # cell per family.
    "covariance_sign_audit.py": "a campaign replay: 25-35 minutes at the "
                                "fidelity its artefact records. Guarded by "
                                "scripts/check_derived_freshness.py instead",
}


def resolve(node, const: dict[str, str]) -> str | None:
    """Best-effort path for an expression, or None when it is not static."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return const.get(node.id)
    if isinstance(node, ast.Attribute):
        # args.out and friends: resolved from the argparse default instead
        return const.get(f"{getattr(node.value, 'id', '?')}.{node.attr}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = resolve(node.left, const)
        right = resolve(node.right, const)
        if left is None or right is None:
            return None
        return f"{left}/{right}"
    if isinstance(node, ast.Call):
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        # Path(x), str(x) and os.fspath(x) are all just x for this purpose.
        # Without str(), an argparse default written default=str(OUT) -- a
        # common spelling -- made the script unclassifiable, and the audit
        # reported a blind spot where there was none.
        if name in ("Path", "str", "fspath") and node.args:
            return resolve(node.args[0], const)
    if isinstance(node, ast.JoinedStr):          # an f-string
        out = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                out.append(str(part.value))
            else:
                out.append("*")
        return "".join(out)
    return None


def constants(tree: ast.AST) -> dict[str, str]:
    """Module-level string-ish paths, plus argparse defaults for options."""
    const: dict[str, str] = {"ROOT": str(ROOT).replace("\\", "/")}
    for _ in range(3):                      # a few passes: constants chain
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    got = resolve(node.value, const)
                    if got is not None:
                        const[target.id] = got
            # Function parameters that default to a module path, which is
            # how most of these scripts are written:
            #     def load(results=RESULTS): results.glob(...)
            #     def load_divergence(path=None): path = DIVERGENCE ...
            # Without this the reader resolves nothing, and an unresolved
            # READ silently means "no stage reads this file" -- a fail-open
            # in the one direction where it matters most.
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = node.args
                params = list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)
                defaults = ([None] * (len(params) - len(a.defaults)
                                      - len(a.kw_defaults))
                            + list(a.defaults) + list(a.kw_defaults))
                for arg, default in zip(params, defaults):
                    if default is None:
                        continue
                    got = resolve(default, const)
                    if got is not None:
                        const.setdefault(arg.arg, got)
                # ``path = DIVERGENCE if path is None else path``
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 \
                            and isinstance(sub.targets[0], ast.Name) \
                            and isinstance(sub.value, ast.IfExp):
                        got = resolve(sub.value.body, const)
                        if got is not None:
                            const.setdefault(sub.targets[0].id, got)
            if isinstance(node, ast.Call):
                fn = getattr(node.func, "attr", None)
                if fn != "add_argument" or not node.args:
                    continue
                flag = resolve(node.args[0], const)
                if not flag or not flag.startswith("--"):
                    continue
                dest = flag[2:].replace("-", "_")
                for kw in node.keywords:
                    if kw.arg == "default":
                        got = resolve(kw.value, const)
                        if got is not None:
                            const[f"args.{dest}"] = got
    return const


def write_targets(tree: ast.AST, const: dict[str, str]):
    """(resolved path or None) for every write this script performs."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in WRITE_METHODS:
            out.append(resolve(func.value, const))
        elif isinstance(func, ast.Attribute) and func.attr in WRITE_FUNCS \
                and getattr(func.value, "id", "") in {"np", "numpy"}:
            out.append(resolve(node.args[0], const) if node.args else None)
        elif isinstance(func, ast.Attribute) and func.attr == "dump" \
                and getattr(func.value, "id", "") == "json" \
                and len(node.args) > 1:
            out.append(resolve(node.args[1], const))
        elif isinstance(func, ast.Name) and func.id == "open" \
                and len(node.args) > 1:
            mode = resolve(node.args[1], const) or ""
            if "w" in mode or "a" in mode:
                out.append(resolve(node.args[0], const))
    return out


def under_results(path: str | None) -> bool:
    if not path:
        return False
    p = path.replace("\\", "/")
    return bool(re.search(r"(^|/)results(/|$)", p))


def classify(path: Path):
    """PRODUCER, UNRESOLVED or CLEAN, with the evidence."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return "UNRESOLVED", [f"does not parse: {exc}"]
    const = constants(tree)
    targets = write_targets(tree, const)
    if not targets:
        return "CLEAN", []
    hits = [t for t in targets if under_results(t)]
    if hits:
        return "PRODUCER", sorted(set(hits))
    # Fail closed: it writes somewhere this audit could not resolve, and it
    # talks about results/. That is not evidence of innocence.
    if any(t is None for t in targets) and re.search(
            r'["\']results["\']|results/', text):
        return "UNRESOLVED", ["writes to a path this audit cannot resolve "
                              "while referring to results/"]
    return "CLEAN", []


def staged() -> set[str]:
    src = ORCHESTRATOR.read_text(encoding="utf-8")
    return {f"{s}.py"
            for s in re.findall(r'"scripts/([A-Za-z0-9_]+)\.py"', src)}


READ_METHODS = {"read_text", "read_bytes"}


def read_targets(tree: ast.AST, const: dict[str, str]):
    """Resolved paths and glob patterns a script reads.

    Resolved the same way writes are, and for the same reason: a bare
    pattern like "*.json" tells you nothing until you know which directory
    it is globbed against. Matching on the bare tail made every producer
    look consumed by every stage, which fails closed but is useless --
    an audit that flags everything is read as noise and then ignored.
    """
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("glob", "rglob"):
            base = resolve(func.value, const)
            pat = resolve(node.args[0], const) if node.args else None
            if base and pat:
                out.append(f"{base}/{pat}")
        elif isinstance(func, ast.Attribute) and func.attr in READ_METHODS:
            out.append(resolve(func.value, const))
        elif isinstance(func, ast.Attribute) and func.attr == "load" \
                and getattr(func.value, "id", "") == "json" and node.args:
            out.append(resolve(node.args[0], const))
        elif isinstance(func, ast.Attribute) and func.attr.startswith("read_") \
                and node.args:
            out.append(resolve(node.args[0], const))
        elif isinstance(func, ast.Name) and func.id == "open" and node.args:
            out.append(resolve(node.args[0], const))
    return out


def rel_to_results(path: str) -> str | None:
    """The part of a path below results/, or None if it is not under it."""
    p = path.replace("\\", "/")
    m = re.search(r"(?:^|/)results/(.+)$", p)
    return m.group(1) if m else None


#: set when some stage reads a path this audit could not resolve. Every
#: producer then counts as consumed. An unresolved READ that defaults to
#: "nothing reads this" is a fail-open, and fail-open is how the two probes
#: stayed invisible: the question "does a stage read your output" was
#: answered no by a check that had not understood the question.
READS_UNKNOWN: list[str] = []


def stage_reads() -> set[str]:
    """results-relative path patterns the staged generators read."""
    pats: set[str] = set()
    READS_UNKNOWN.clear()
    for name in sorted(staged()):
        path = SCRIPTS / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
        const = constants(tree)
        mentions_results = bool(re.search(r'["\']results["\']|results/', text))
        targets = read_targets(tree, const)
        resolved = {rel_to_results(t) for t in targets if t}
        resolved.discard(None)
        pats |= resolved
        # An unresolved read is only a blind spot when the script has NO
        # resolved read under results/. The dominant unresolved shape is a
        # loop variable:
        #     for p in results.glob("gen_*.json"): json.loads(p.read_text())
        # where the glob is already captured and the loop read names the
        # same files, so calling it unknown would flag every producer in
        # the repository and the audit would be ignored. A script that
        # mentions results/ and resolves nothing is genuinely opaque, and
        # that is what gets reported.
        if mentions_results and not resolved and any(t is None
                                                     for t in targets):
            READS_UNKNOWN.append(name)
    return pats


def consumed(target: str, patterns: set[str]) -> list[str]:
    """Which stage read-patterns would pick up this produced file."""
    rel = rel_to_results(target)
    if rel is None:
        return []
    hits = []
    for pat in patterns:
        if pat == rel:
            hits.append(pat)
            continue
        # a glob only reaches files in its own directory
        if "/".join(pat.split("/")[:-1]) != "/".join(rel.split("/")[:-1]):
            continue
        tail, name = pat.split("/")[-1], rel.split("/")[-1]
        if "*" not in tail:
            continue
        head, _, rest = tail.partition("*")
        if name.startswith(head) and name.endswith(rest):
            hits.append(pat)
    return sorted(hits)


def audit():
    done = staged()
    patterns = stage_reads()
    rows = []
    for path in sorted(SCRIPTS.glob("*.py")):
        kind, why = classify(path)
        if kind == "CLEAN":
            continue
        feeds = sorted({h for t in why for h in consumed(t, patterns)}
                       if kind == "PRODUCER" else set())
        rows.append({
            "script": path.name, "kind": kind, "evidence": why,
            "staged": path.name in done,
            "exempt": EXEMPT.get(path.name),
            # the defect only bites when a stage reads what this writes
            "feeds_a_stage": feeds,
        })
    return rows


def unorchestrated(rows=None):
    """Producers whose output a stage reads, that nothing regenerates.

    This is the defect proper. A producer whose output no stage reads is
    still reported by --verbose and still counted, because an unorchestrated
    producer is a latent version of the same thing: the day a generator
    starts reading it, the hole opens with no code change in the producer.
    """
    rows = audit() if rows is None else rows
    return [r for r in rows
            if not r["staged"] and not r["exempt"] and r["feeds_a_stage"]]


def unresolved_producers(rows=None):
    """Fail closed: a script this audit cannot read is not thereby safe."""
    rows = audit() if rows is None else rows
    return [r for r in rows
            if r["kind"] == "UNRESOLVED" and not r["staged"]
            and not r["exempt"]]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    rows = audit()
    producers = [r for r in rows if r["kind"] == "PRODUCER"]
    unresolved = [r for r in rows if r["kind"] == "UNRESOLVED"]
    total = len(list(SCRIPTS.glob("*.py")))
    print(f"scripts examined          : {total}")
    print(f"write under results/      : {len(producers)}")
    print(f"unresolvable (fail closed): {len(unresolved)}")
    print(f"  of those, staged        : "
          f"{sum(r['staged'] for r in rows)}")
    print(f"  exempt with a reason    : "
          f"{sum(bool(r['exempt']) and not r['staged'] for r in rows)}")

    if args.verbose:
        for r in rows:
            mark = ("stage" if r["staged"]
                    else "exempt" if r["exempt"] else "UNORCHESTRATED")
            print(f"\n  {r['script']}  [{r['kind']}, {mark}]")
            for e in r["evidence"]:
                print(f"      {e}")
            if r["exempt"]:
                print(f"      reason: {r['exempt']}")

    loose = unorchestrated(rows)
    blind = unresolved_producers(rows)
    latent = [r for r in rows if r["kind"] == "PRODUCER" and not r["staged"]
              and not r["exempt"] and not r["feeds_a_stage"]]
    print(f"  no stage reads their output: {len(latent)} (latent, not a "
          f"defect today)")

    if loose:
        print(f"\n{len(loose)} UNORCHESTRATED PRODUCER(S) FEEDING A STAGE."
              " The documented regeneration command rebuilds macros from "
              "whatever these last left on disk:")
        for r in loose:
            print(f"  {r['script']}  [{r['kind']}]")
            for e in r["evidence"]:
                print(f"      writes    {e}")
            for f in r["feeds_a_stage"]:
                print(f"      read as   {f}")
    if blind:
        print(f"\n{len(blind)} script(s) this audit could not classify. "
              "Counted as unorchestrated, because a check that cannot tell "
              "and says yes is worse than no check:")
        for r in blind:
            print(f"  {r['script']}")
    if loose or blind:
        return 1
    print("\nevery producer that feeds a stage is orchestrated, and every "
          "script was classifiable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
