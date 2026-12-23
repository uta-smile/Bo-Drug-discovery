"""The direction of ``Y``, and the route that used to get around the guard.

``PANELS`` pairs each dump with the ``--potency`` it needs because the two
settings are not symmetric in failure: ``nanomolar`` on a KIBA score is a
strictly decreasing map, so it inverts the objective and optimises for the
weakest binders while every audit invariant still holds. A guard was written
for exactly that, and then a legitimate route appeared around it.

The guard was keyed on the *family name* and gated on ``not --blocks-from``.
``scripts/run_xfam_options.py`` reaches its eighteen KIBA blocks through
``--blocks-from``, so their labels are ``k01``..``k18``, no ``PANEL_FAMILIES``
entry matches, the guard never fired, and ``--potency`` kept its BindingDB
default on a KIBA dump. Seventy-two stored artefacts record ``"nanomolar"``
against ``kiba_score.csv`` because of it.

Those results are sound, and that is not luck worth relying on: ``build_block``
returns a cached CSV *before* applying the transform and the cache key omits
potency, so the flag is inert on a cache hit and the cached blocks hold raw
KIBA values. A cache miss would have inverted the objective in full silence.

So the fix moves the question from the family name to the source, where the
direction of ``Y`` actually lives, and these tests pin that it fires on every
route. ``test_blocks_from_route_still_resolves`` is the regression: it fails on
the pre-fix code.

The stored artefacts are deliberately **not** rewritten. Correcting a
provenance record by editing it is its own provenance problem; they are
documented where someone reading them will see it instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dense_block_campaign import (  # noqa: E402
    DEFAULT_POTENCY,
    PANELS,
    SOURCE,
    panel_for_source,
    resolve_potency,
)
import run_xfam_options  # noqa: E402

KIBA = PANELS["kiba"]["source"]


# --------------------------------------------------------------- the registry

def test_every_panel_resolves_to_its_own_potency():
    """A registry that disagrees with the resolver would be worse than neither."""
    for panel in PANELS.values():
        assert resolve_potency(panel["source"], None) == panel["potency"]


def test_kiba_is_not_the_default_direction():
    """If it were, nothing here would be worth testing."""
    assert PANELS["kiba"]["potency"] != DEFAULT_POTENCY


def test_unregistered_source_keeps_the_bindingdb_default():
    """The BindingDB path must stay exactly as it was.

    Every stored campaign outside the panels was run under this value, so a
    change here would silently redefine what those numbers mean.
    """
    assert resolve_potency(SOURCE, None) == DEFAULT_POTENCY
    assert resolve_potency(Path("data/cache/tdc/anything_else.csv"),
                           None) == DEFAULT_POTENCY


# ------------------------------------------------------------- the resolution

def test_explicit_value_is_checked_not_overridden():
    """A flag that silently overrides what the caller typed is its own trap."""
    assert resolve_potency(KIBA, "identity") == "identity"
    assert resolve_potency(SOURCE, "nanomolar") == "nanomolar"


def test_inverting_value_is_refused():
    with pytest.raises(ValueError, match="invert"):
        resolve_potency(KIBA, "nanomolar")


def test_refusal_names_the_dump_and_the_fix():
    """The message has to be actionable from the terminal it appears in."""
    with pytest.raises(ValueError) as exc:
        resolve_potency(KIBA, "nanomolar")
    assert "identity" in str(exc.value)
    assert Path(KIBA).stem in str(exc.value)


def test_panel_lookup_is_by_path_not_by_string():
    """A backslash copy on Windows must not read as a different dump."""
    assert panel_for_source(str(KIBA).replace("/", "\\")) is not None
    assert panel_for_source(SOURCE) is None


# ----------------------------------------------------------- the bypass itself

def test_blocks_from_route_still_resolves():
    """THE REGRESSION. Fails on the pre-fix code.

    Nothing about a block's label can be consulted here. ``k01`` carries no
    hint of its dump, which is the entire reason the old guard missed it, so
    the only thing the resolver is given is the source.
    """
    assert resolve_potency(KIBA, None) == "identity"


def test_resolution_does_not_depend_on_the_family_name():
    """Same source, any label, same answer."""
    answers = {resolve_potency(KIBA, None) for _ in ("k01", "k18", "kiba_lck")}
    assert answers == {"identity"}


def test_run_xfam_options_passes_potency_explicitly():
    """Belt as well as braces: the call site says what it means.

    The resolver would now cover this script anyway. It is written out because
    a reader of the argv should not have to know the resolver exists to see
    that the direction is right.
    """
    base = run_xfam_options.BASE
    assert "--potency" in base
    assert base[base.index("--potency") + 1] == PANELS["kiba"]["potency"]


def test_run_xfam_options_source_is_the_panel_it_claims():
    """If the source drifted, the explicit potency above would become wrong."""
    assert panel_for_source(run_xfam_options.SOURCE) is PANELS["kiba"]


# ------------------------------------------------- the siblings sharing the fix

@pytest.mark.parametrize("module", ["dense_block_campaign", "init_headroom"])
def test_potency_flag_defaults_to_none(module):
    """``None`` is what makes "typed nanomolar" and "typed nothing" different.

    With a string baked into the parser the two arrive identically, and an
    explicit wrong value cannot be told from an unset one. ``init_headroom``
    carried the same bypass and additionally never checked an explicit value.
    """
    src = (ROOT / "scripts" / f"{module}.py").read_text(encoding="utf-8")
    i = src.index('"--potency"')
    assert "default=None" in src[i:i + 400], (
        f"{module} must default --potency to None for resolve_potency to "
        "distinguish an unset flag from an explicit one")


@pytest.mark.parametrize("module", ["dense_block_campaign", "init_headroom"])
def test_no_module_keeps_a_private_copy_of_the_rule(module):
    """One resolver, as `block_provenance` already argues for itself.

    A second copy is how the two drift, and the drift would be invisible: both
    would still run, and only one would be right.
    """
    src = (ROOT / "scripts" / f"{module}.py").read_text(encoding="utf-8")
    assert "resolve_potency" in src
    assert 'p.get_default("potency")' not in src


@pytest.mark.parametrize("module", ["dense_block_campaign", "init_headroom"])
def test_potency_resolution_is_not_gated_on_blocks_from(module):
    """The gate was the bug, so pin that the call is unconditional.

    Both siblings call ``resolve_potency`` from inside a ``try`` in the body of
    ``main``, which is one level of indentation below the function. Anything
    deeper means it has been put back inside an ``if``, which is how the
    original guard came to be reachable only on some routes.
    """
    src = (ROOT / "scripts" / f"{module}.py").read_text(encoding="utf-8")
    call = src.index("resolve_potency(args.source")
    line_start = src.rindex("\n", 0, call) + 1
    line = src[line_start:src.index("\n", call)]
    indent = len(line) - len(line.lstrip())
    assert indent == 8, (
        f"{module} resolves potency at indent {indent}, expected 8 (the body "
        f"of a try: in main). Deeper means it sits inside a conditional again.")
