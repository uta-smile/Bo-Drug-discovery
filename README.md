# Interpreting Auxiliary Assay Gains in Molecular Bayesian Optimization

When a screening campaign borrows assay data from related protein targets,
hit recovery usually improves. This paper asks what that improvement
actually shows. We run five controls on six BindingDB protein families
(JAK, CYP, DPP, HDAC, MMP, PI3K).

| Control | Question |
|---|---|
| C1 | Does the gain need each auxiliary activity attached to the right compound? |
| C2 | Does fitting on measured responses help regardless of the responses used for conditioning? |
| C3 | Can a change in acquisition uncertainty alone reproduce the gain? |
| C4 | Does the gain depend on which compounds the history contains? |
| C5 | Is a basis transfer model less sensitive to the history design? |

The [paper](report/paper.tex) and the [supplement](report/supplement.tex)
share one title. The [response to the original reviews](REVISION.md) lists
the supporting sections and the limitations we could not resolve.

## Install

You need Python 3.12, [uv](https://docs.astral.sh/uv/), a LaTeX distribution
with `pdflatex` and `bibtex`, and Bash. On Windows, use Git Bash. No GPU is
required.

```bash
git clone https://github.com/uta-smile/Bo-Drug-discovery.git
cd Bo-Drug-discovery
uv sync
```

`uv sync` installs the exact versions pinned in `uv.lock`, which are the
versions that produced the saved results.

## Reproduce the paper

Start here. These two commands rebuild every number, table, figure, and PDF
from the saved results in `results/`. No campaign is rerun, and it takes a
few minutes.

```bash
bash experiments/reproduce_numbers.sh
bash experiments/build_paper.sh
```

`git status report/generated` should then report no changes.

## Rerun the experiments

The scripts live in [`experiments/`](experiments/) and run from any folder.
Each one reruns a single experiment and overwrites its results in `results/`
with identical files. Run `reproduce_numbers.sh` and `build_paper.sh`
afterwards.

| Script | What it runs | Time |
|---|---|---|
| `01_family_comparison.sh` | Multitask and pooled BO under uniform and withheld histories (Results, C4) | hours |
| `02_crossed_c1_c2.sh` | Crossed fitting and conditioning: MM, MP, PM, PP (C1, C2, Fig. 3) | hours |
| `03_randomized_responses_c1.sh` | Randomized and shuffled auxiliary responses (C1, Supplement S1.2) | hours |
| `04_uncertainty_rescaling_c3.sh` | Uncertainty rescaling of single task BO on JAK and CYP (C3) | under an hour |
| `05_history_reversal_c4.sh` | CYP history reversal and the selection control (C4) | about half an hour |
| `06_history_design_c5.sh` | Uniform, preferential, and reversed histories with basis transfer (C5, Table 1) | hours |
| `run_all.sh` | Runs 01 through 06, then rebuilds the numbers and both PDFs | a day or more |

Every campaign cell runs 128 campaigns: 4 primary targets with 32 repeats
each. A CYP cell takes about 4 minutes on a laptop. JAK and PI3K take
longer.

### Try a small run first

Settings at the top of [`experiments/common.sh`](experiments/common.sh) can
be overridden. This runs one family with 2 repeats and writes to a separate
folder, so the saved results stay untouched.

```bash
REPEATS=2 OUT=results/quick CELLS="cyp:111" LARGE="cyp:111" bash experiments/01_family_comparison.sh
```

## Revision analyses

The revision adds paired analyses in Supplement S8. Run these from the
repository root.

```sh
uv sync --locked --extra dev --extra plot
UV_LOCKED=1 UV_EXTRA=plot bash experiments/reproduce_numbers.sh
uv run --locked --extra plot python -u scripts/revision_suite.py
bash report/build.sh
uv run --locked --extra dev --extra plot python -m pytest
```

The first step validates the archived trajectories, including a common top
ten assignment across tied outcomes. The second writes endpoint, replay, and
synthetic CSV files to `results/revision` and prints the S8 contrasts.
Because S8 is typeset by hand, check those printed contrasts after any
change.

The replay uses one new batch per state. Its three extra families are
separate from the six family campaign inference.

### Redrawing Figure 2

Figure 2 is a vector PDF built from the editable D2 source at
`report/assay_loop.d2`. The prebuilt version works with the normal paper
build. To redraw it, put D2 0.12.0 on your PATH (or set `D2_BIN`) and use
Edge on Windows or Playwright Chromium elsewhere.

```sh
uv run --isolated --no-project --with playwright python report/render_loop.py
```

### Optional selection audit

Place the original TDC BindingDB IC50 CSV at
`data/cache/tdc/bindingdb_ic50.csv`, then run:

```sh
uv run --locked python scripts/revision_endpoints.py
```

The audit checks that the intersection of all four targets reproduces the
archived blocks. This revision reports no estimates drawn from pairs alone.

## Where each part of the paper comes from

| Paper content | Experiment | Saved results | Number script |
|---|---|---|---|
| Multitask and pooled gains, uniform and withheld histories | `01` | `winleak_*`, `win32_*` | `summaries.py`, `family_inference_audit.py` |
| C1 and C2, Fig. 3, fitted coupling r̂ | `02` | `crossed_auxiliary_v1/full/` | `summarize_crossed_auxiliary.py`, `make_crossed_figure.py`, `coupling_by_family.py` |
| Randomized response controls | `03` | `sdref_*`, `sdrefu_*` | `summaries.py`, `family_inference_audit.py` |
| Uncertainty rescaling (C3) | `04` | `mech_*`, `sdscale_*` | `summaries.py` |
| CYP history reversal and selection control (C4) | `05` | `sdrows_*`, `avoid_*`, `avoidw_*`, `avoidcal_*` | `avoidance_calibration.py` |
| History design and basis transfer (C5, Table 1) | `06` | `family_sweep/` | `decompose_design.py` |
| Family table and activity correlations (Supplement S1.3) | | `data/bindingdb/` | `family_table.py` |

The six BindingDB family blocks are in `data/bindingdb/`. Figures 1 and 2
are drawn by hand and saved in `report/generated/`. Figure 3 is generated
from the results.

## Tests

```bash
uv sync --extra dev
uv run pytest
```
