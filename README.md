# Interpreting Auxiliary Assay Gains in Molecular Bayesian Optimization

Suppose a screening campaign finds more active compounds after we give the
model data from assays on related proteins. How much did the model learn
from the activity measurements? Would it have helped just to know which
compounds had already been tested?

We studied these questions in retrospective screens across seven protein
families from BindingDB. In every family, the model recovered more hits
when each activity was paired with the correct compound than when we
shuffled the measurements. But the choice of search rule also mattered.
In some screens, the multitask model's lead over the baseline grew even
as it found fewer hits. The baseline lost more.

## Get started

We used Python 3.12 and [uv](https://docs.astral.sh/uv/). The experiments
run on a CPU. The shell scripts use Bash, so on Windows use Git Bash.

```bash
git clone --branch revision-paper https://github.com/uta-smile/Bo-Drug-discovery.git
cd Bo-Drug-discovery
uv sync --locked --extra dev --extra plot
```

## Check the results

The [saved campaigns](results/) let you check the reported estimates
without running the screens again. From the repository root, run

```bash
uv run --locked --extra plot python scripts/regenerate_report.py --check
```

The script repeats the analyses in a temporary copy and reports any
differences in the generated tables and estimates. Omit `--check` to
update the summaries in your working directory.

The [pairwise analysis](scripts/pairwise_complete_audit.py) in Supplement S7 needs internet access on its
first run. It compares two ways of selecting compounds from a newer
BindingDB snapshot than the one used for the screening campaigns.

## Run a screening experiment

A small CYP screen is a useful way to try the code. This example runs two
repeats per primary target at a budget of 111 assays and saves the output
in `results/quick/`, separate from the archived results.

```bash
REPEATS=2 OUT=results/quick CELLS="cyp:111" bash experiments/01_family_comparison.sh
```

The full study rotates each of four targets through the primary role,
with 32 repeats per target at each budget. The seven families are JAK,
CYP, DPP, HDAC, MMP, PI3K and cathepsin. We used smaller assay histories
for cathepsin because its compound library is smaller.

The scripts in [experiments](experiments/) use the defaults in
[common.sh](experiments/common.sh). Full runs can take hours and may
overwrite saved results. Check the output settings in the individual
script before starting a run. The [batch script](experiments/run_all.sh)
runs experiments 01 through 06 only.

### Find the experiment behind a result

| Question | Experiment | Where to look |
|---|---|---|
| How much does multitask screening improve recovery? | [01](experiments/01_family_comparison.sh) and [08](experiments/08_seventh_family.sh) | Family comparisons, including cathepsin |
| Does it matter which compound received each activity? | [02](experiments/02_crossed_c1_c2.sh) and [03](experiments/03_randomized_responses_c1.sh) | C1 and C2, Figure 3 |
| Can uncertainty alone change which compounds are selected? | [04](experiments/04_uncertainty_rescaling_c3.sh) | C3 |
| How does the choice of previously tested compounds affect recovery? | [05](experiments/05_history_reversal_c4.sh), [09](experiments/09_coverage_arm.sh) and [14](experiments/14_avoid_weight.sh) | C4 and Supplement S2.8 |
| Does sensitivity to historical sampling vary by model? | [06](experiments/06_history_design_c5.sh) | C5 and Supplement S8.2 |
| How does the search rule affect the comparison? | [07](experiments/07_generality.sh) | Supplement S5 |
| How much do the number and choice of assays matter? | [15](experiments/15_auxiliary_count.sh) | Supplement S2.9 |

Experiment 07 also allows correlations to vary across target pairs.
Experiments [10](experiments/10_neighbour_null.sh),
[11](experiments/11_neighbour_quality_control.sh) and
[12](experiments/12_rate_matched_control.sh) compare ways of disrupting
the link between compounds and activities.
[Experiment 13](experiments/13_kernel_generality.sh) compares molecular
fingerprints. The repository includes partial results for some of these
additional experiments.

## Additional analyses

### Alternative screening objectives and simulations

The analyses in Supplement S8 compare recall at different cutoffs,
the best activity found and the next batch selected from the same
campaign state. To rerun them and the synthetic controls, use

```bash
uv run --locked --extra plot python -u scripts/revision_suite.py
```

The script writes `endpoints.csv`, `replay.csv` and `synthetic.csv` to
[results/revision](results/revision/). Each replay evaluates one new
batch. The full campaigns track how those choices affect later rounds.

### Check the original BindingDB panels

If you have the original TDC BindingDB IC50 export, place it at
`data/cache/tdc/bindingdb_ic50.csv` and run

```bash
uv run --locked python scripts/revision_endpoints.py
```

This optional check compares compounds measured on all four targets
with the [archived panels](data/bindingdb/).

## Run the tests

```bash
uv run --locked --extra dev --extra plot python -m pytest
```
