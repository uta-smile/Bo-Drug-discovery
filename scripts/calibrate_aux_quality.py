"""Find the ``--aux-quality`` setting that lands on a target SPEARMAN.

    uv run --locked python scripts/calibrate_aux_quality.py <family> <spearman>

WHY THIS EXISTS. ``molbo.metrics.degrade_to_rho`` sets *Pearson* exactly and
says so: it mixes the z-scored truth with standardised noise, and the Spearman
that comes out is close only for near-normal inputs. A pIC50 column that has
had its censoring pile-ups removed is not near-normal, so passing
``--aux-quality 0.72`` does not reliably give an achieved Spearman of 0.72.

That gap does not matter when the quality axis is being swept, because the
achieved value is measured and reported either way. It matters a great deal
when the quality level is being *matched* to another condition: the whole
claim of the matched-correlation control is that two columns correlate with
truth equally and differ only in where their error sits, and a match made on
the wrong statistic is not a match. The neighbourhood runs report Spearman, so
the control has to be calibrated in Spearman.

HOW. Bisect the Pearson setting until the mean achieved Spearman, measured the
way the campaign measures it -- over the family's auxiliary columns, averaged
across several noise draws -- reaches the target. This is arithmetic on columns
already on disk: no campaign is run and it costs well under a second, which is
why it is worth doing properly rather than accepting the miss.

Prints the calibrated Pearson setting on stdout, so a shell script can capture
it, and the achieved Spearman on stderr for the log.
"""
from __future__ import annotations

import contextlib

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from dense_block_campaign import FAMILIES, PANEL_FAMILIES  # noqa: E402
from dense_block_h1 import (  # noqa: E402
    SOURCE, build_block, drop_censored, nanomolar_potency)
from molbo.metrics import degrade_to_rho  # noqa: E402

# Draws per candidate. The campaign redraws the degraded column per (target,
# repeat), so what has to match is the *mean* achieved Spearman, not any one
# draw. 24 draws puts the standard error of that mean well below the 0.005
# tolerance below, so the bisection is not chasing its own noise.
DRAWS = 24
TOL = 0.005
SEED = 20261222


def auxiliary_columns(family: str, pile_frac: float = 0.02) -> np.ndarray:
    """The family's target columns, filtered exactly as the campaign filters.

    Every target takes its turn as the primary, so every column is used as an
    auxiliary by some cell; the calibration therefore averages over all of
    them rather than picking one.
    """
    mapping = {**FAMILIES, **PANEL_FAMILIES}[family]
    block, _ = build_block(mapping, source=SOURCE, potency=nanomolar_potency)
    targets = [t for t in mapping.values() if t in block.columns]
    block, _ = drop_censored(block, targets, pile_frac=pile_frac)
    return block[targets].to_numpy(float)


def achieved_spearman(vals: np.ndarray, pearson: float, rng) -> float:
    """Mean Spearman of the degraded column against its own truth."""
    out = []
    for _ in range(DRAWS):
        for col in range(vals.shape[1]):
            truth = vals[:, col]
            out.append(spearmanr(degrade_to_rho(truth, pearson, rng),
                                 truth).statistic)
    return float(np.mean(out))


def calibrate(vals: np.ndarray, target: float) -> tuple[float, float]:
    """Bisect the Pearson setting onto a target mean Spearman.

    Monotone in the setting by construction -- more signal in the mix can only
    raise the rank correlation -- so bisection is sound and needs no restart.
    """
    lo, hi = 0.0, 1.0
    best = (1.0, achieved_spearman(vals, 1.0, np.random.default_rng(SEED)))
    for step in range(40):
        mid = 0.5 * (lo + hi)
        got = achieved_spearman(vals, mid, np.random.default_rng(SEED + step))
        if abs(got - target) < abs(best[1] - target):
            best = (mid, got)
        if abs(got - target) < TOL:
            return mid, got
        if got < target:
            lo = mid
        else:
            hi = mid
    return best


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[2].strip())
    family, target = sys.argv[1], float(sys.argv[2])
    # `build_block` reports the censoring filter on stdout, and a caller
    # capturing this script's stdout to read the calibrated setting would
    # swallow that report into the number. Everything but the number belongs
    # on stderr, where the log still sees it.
    with contextlib.redirect_stdout(sys.stderr):
        vals = auxiliary_columns(family)
    pearson, got = calibrate(vals, target)
    print(f"{pearson:.6f}")
    print(f"{family}: target Spearman {target:+.4f} -> --aux-quality "
          f"{pearson:.4f} (predicted achieved {got:+.4f}, "
          f"miss {got - target:+.4f})", file=sys.stderr)


if __name__ == "__main__":
    main()
