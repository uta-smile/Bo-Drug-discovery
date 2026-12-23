# Interpreting Auxiliary Assay Gains in Molecular Bayesian Optimization

When a screening campaign borrows assay data from related protein targets,
hit recovery usually improves. This paper asks what that improvement
actually shows. We run five controls on seven BindingDB protein families
(JAK, CYP, DPP, HDAC, MMP, PI3K, cathepsin).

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

Start here. These two commands rebuild every number, table, and figure from
the saved results in `results/`, then build both PDFs. No campaign is rerun.
Together they take about three minutes.

```bash
uv run --locked python scripts/regenerate_report.py
bash report/build.sh
```

The first command runs every stage in the order they need. Several
of them write nothing unless given the right flag, and three read files that
other generators write, so running them by hand in the wrong order gives
stale output with no error. The script handles that for you.

`git status report/generated` should then report no changes.

### Check without changing anything

To confirm the committed files match what the code produces, without writing
to your working tree:

```bash
uv run --locked python scripts/regenerate_report.py --check
```

This copies the repository to a temporary folder, deletes the generated LaTeX
there, rebuilds it from `results/`, and compares. Because it starts with
nothing, a clean result also shows that a fresh clone can produce every
generated file from the saved results alone. It exits 0 when everything
matches, and names the files that differ when it does not. Your
`report/generated/` and `results/` are not written to either way.

### What a regeneration changes

Besides `report/generated/`, nine derived JSON files under `results/` are
rewritten. `git status` will list them. That is expected.

```
results/summaries.json
results/family_inference_audit.json
results/avoidance_calibration.json
results/crossed_auxiliary_v1/full/summary.json
results/acquisition_scan.json
results/transfer_slope.json
results/generality_acquisition.json
results/synthetic_separation.json
results/covariance_structure.json
```

### What it does not rebuild

It does not rerun the campaigns, and you do not need them to check the paper.
Every number, table, and figure is computed from the saved campaign artefacts
in `results/`, which are committed. Rerunning the campaigns is a separate
step, described in the next section, and takes a day or more on a laptop.

Two figures are drawn by hand and have no script. `assay_loop.pdf` and
`design.pdf` in `report/generated/` are committed as PDFs.

## Rerun the experiments

To check the paper you want the previous section, not this one. It rebuilds
every number, table, and figure from the saved results in about three
minutes. Rerun a campaign only to reproduce a measurement from scratch.

The scripts live in [`experiments/`](experiments/) and run from any folder.
Each one reruns a single experiment and overwrites its results in `results/`
with identical files. Run `scripts/regenerate_report.py` and
`report/build.sh` afterwards.

| Script | What it runs | Time |
|---|---|---|
| `01_family_comparison.sh` | Multitask and pooled BO under uniform and withheld histories (Results, C4) | hours |
| `02_crossed_c1_c2.sh` | Crossed fitting and conditioning: MM, MP, PM, PP (C1, C2, Fig. 3) | hours |
| `03_randomized_responses_c1.sh` | Randomized and shuffled auxiliary responses (C1, Supplement S1.2) | hours |
| `04_uncertainty_rescaling_c3.sh` | Uncertainty rescaling of single task BO on JAK and CYP (C3) | under an hour |
| `05_history_reversal_c4.sh` | CYP history reversal and the selection control (C4) | about half an hour |
| `06_history_design_c5.sh` | Uniform, preferential, and reversed histories with basis transfer (C5, Table 1) | hours |
| `07_generality.sh` | A freely fitted task covariance, and the log EI and threshold acquisitions, over all seven families (not in the paper yet) | not measured; JAK at budget 300 takes over an hour by itself |
| `08_seventh_family.sh` | Cathepsin under the `01` and `03` conditions at history 20 (Results, C1, Supplement S2.2) | not measured |
| `09_coverage_arm.sh` | The coverage arm, which demotes historically assayed compounds without reading their values, over 14 cells (Supplement S2.8) | not measured; single task arms only |
| `10_neighbour_null.sh` | Auxiliary responses permuted among chemically similar compounds, over five Tanimoto radii (not in the paper yet) | not measured |
| `11_neighbour_quality_control.sh` | The matched correlation control for the neighbour null, degrading the auxiliary column with noise instead (not in the paper yet) | not measured |
| `12_rate_matched_control.sh` | The matched permutation rate control for the neighbour null, with replacements drawn at random (not in the paper yet) | not measured |
| `13_kernel_generality.sh` | MACCS, RDKit path, and ECFP6 in place of ECFP4, on the cells `07` uses (not in the paper yet) | not measured |
| `14_avoid_weight.sh` | Avoidance strength swept over DPP and JAK at four weights (Supplement S2.8) | under a minute |
| `15_auxiliary_count.sh` | One, two, and three auxiliary targets, every subset of each size, on all seven families (not in the paper yet) | about 6 CPU hours, of which JAK is 5 |
| `run_all.sh` | Runs 01 through 06, then rebuilds the numbers and both PDFs | a day or more |

Every campaign cell runs 128 campaigns: 4 primary targets with 32 repeats
each. A CYP cell takes about 4 minutes on a laptop. JAK and PI3K take
longer.

`run_all.sh` covers `01` through `06` only. The revision scripts cost many
CPU hours each and are run one at a time, so they are not in it.

Six of the revision scripts have no paper reference yet, namely `07`,
`10_neighbour_null.sh` with its two controls, `13` and `15`. Their results
are on disk, and `07` and `15` do write generated macros, but nothing in
`report/paper.tex` or `report/supplement.tex` reads them, so this table does
not claim a link. `13_kernel_generality.sh` has not been run at all, so
`results/kernel/` does not exist yet.

`scripts/decompose_gain.py` stops with an error when the coverage cells are
missing, so run `09_coverage_arm.sh` before regenerating the gain
decomposition.

Each revision script takes its own cell list from the environment, so you can
run one family or one radius without touching the rest: `GEN_CELLS` and
`STAGE` for `07`, `FAMILY` and `BUDGETS` for `08`, `CELLS` for `09`,
`AW_CELLS` and `AW_WEIGHTS` for `14_avoid_weight.sh`, `NB_CELLS` and `RADII`
for the neighbour scripts, `KERN_CELLS` and `KERN_REPS` for `13`. `REPEATS`
and `OUT` work everywhere.

Every revision script except `08_seventh_family.sh` and
`15_auxiliary_count.sh` skips a cell whose output already exists, so an
interrupted sweep resumes where it stopped. Those two recompute everything,
and interrupting `15` costs the whole sweep.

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
uv run --locked --extra plot python scripts/regenerate_report.py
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
separate from the seven family campaign inference.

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

The seven BindingDB family blocks are in `data/bindingdb/`. Figures 1 and 2
are drawn by hand and saved in `report/generated/`. Figure 3 is generated
from the results.

## Tests

```bash
uv sync --extra dev
uv run pytest
```
