# Pre-registration: does the pairing contrast scale with measured target relatedness?

Written before any contrast was computed. What was visible beforehand is recorded
under "What had already been seen", so the record is not overstated.

## Why this analysis exists

The manuscript decomposes the multitask gain into three exactly additive rungs and
reports that PAIRING accounts for about 115% of the total. Biological transfer is a
subset of pairing, so that is an upper bound of 115% of a gain. It does not exclude
transfer explaining all of the gain, and nobody proposed that transfer exceeded the
gain. As a bound it is vacuous, and restating it as a measurement would be a
tautology.

Section 3.4 states the reason no positive estimate is available: permutation removes
every compound level correspondence at once, so the pairing contrast confounds genuine
cross target transfer with destruction of within target structure activity structure.

That same structure supplies an identifying restriction:

  The structure activity destruction artefact is a property of permuting a column.
  It has no reason to depend on how strongly the auxiliary targets correlate with
  the primary one. A genuine transfer component must scale with that correlation,
  because transfer is carried by the correlation.

Under that restriction, regressing the per target pairing contrast on the per target
mean auxiliary correlation separates the two: the intercept at zero correlation is the
non transfer part, and the slope times the observed mean correlation is the transfer
part.

The restriction is an assumption, not a theorem. It is stated here as the assumption
the estimate rests on, and the Results text must label it as such.

## What had already been seen before this file was written

- The family level contrasts in `results/crossed_auxiliary_v1/full/summary.json`,
  which are already published in the manuscript (for example CYP MM minus PP = +17.89).
- One single repeat file, `cyp/CYP2C19_r00.json`, opened to learn the schema.
- The predictor, in full, for all 28 targets. The predictor was computed first on
  purpose: the plan has to state whether the correlation range supports extrapolation
  to zero, and that cannot be stated without seeing the range. No outcome was
  aggregated, and nothing was regressed on anything, before this file existed.

## Artefacts

Only `results/crossed_auxiliary_v1/`, the verified crossed control, whose provenance
chain is closed. The legacy `results/winleak_*` and `results/sdrefu_*` artefacts are
not read. `report/supplement.tex` disavows the legacy permutation class because those
records do not document whether permutation preceded history selection, so this
analysis must not inherit them.

The family block CSVs under `data/bindingdb/` are read through
`dense_block_h1.build_block(FAMILIES[fam])` and `dense_block_h1.drop_censored`, which
is the same pair of calls `scripts/summarize_crossed_auxiliary.py` uses to reconstruct
the pool. No provenance is taken from a legacy file.

## Outcome variable

For primary target t, with B(t) the two budgets of t's family and 32 repeats:

    Delta_pair(t) = 100 * mean over b in B(t) [ mean over r in 1..32 (
                      Recall@10_MM(t, r, b) - Recall@10_PP(t, r, b) ) ]

in Recall@10 percentage points. Repeats are averaged within a budget, then the two
budgets are averaged, matching the aggregation order the crossed README fixes. MM is
the measured fit, measured conditioning policy; PP is the permuted fit, permuted
conditioning policy. Both are refitted. This is the verified artefact analogue of the
decomposition's PAIRING rung, which is D(mt, real) minus D(mt, shuf) and therefore also
a measured minus permuted difference. It is not numerically the same quantity: PP
permutes only the actually observed historical responses within each auxiliary target,
while the legacy `shuf` class permuted across the whole library. The two are reported
as analogues, never as equals.

Secondary outcome, for the falsification check in Step 4:

    Delta_total(t) = 100 * mean [ Recall@10_MM(t, r, b) - Recall@10_stl(t, r, b) ]

## Predictor

For primary target t in family f with target set T(f) of size 4:

    rhobar(t) = mean over j in T(f) \ {t} of Spearman( y_t , y_j )

computed on the censoring filtered family pool, that is `build_block(FAMILIES[f])`
followed by `drop_censored(block, targets, pile_frac=0.02)`. The auxiliary set is the
other three targets in the family, which is exactly what `crossed_auxiliary.run_case`
uses (`others = [j for j in range(len(targets)) if j != ti]`).

This is Spearman rank correlation, over all compounds surviving the project's own
censoring filter, the same definition `scripts/family_table.py` uses for the pairwise
activity correlations reported in the manuscript's dataset table, restricted to the
pairs containing t. The block is a fully observed sub matrix by construction, so no
missing pair handling arises; the script asserts zero NaNs rather than assuming it.

Pearson was not used. The manuscript calls this quantity the activity correlation and
reports it as Spearman throughout, and a Pearson value would not be comparable to the
coupling numbers in Section 3 or to `couplingVsCorr`.

Robustness variant, declared now: the same correlation restricted to the historical
indices the campaign actually conditioned on, rather than the whole pool. The whole
pool version is primary because it is the manuscript's definition.

Observed predictor range, 28 targets: +0.016 (CTSK) to +0.717 (HDAC1), with CTSK at
+0.016 and DPP4 at +0.039 sitting essentially at zero, in two different families.
Family medians run +0.260 (DPP) to +0.643 (CYP). Consequence, fixed now: at the target
level the intercept is interpolation, not extrapolation, because the support reaches
zero and does so in more than one family. Had the analysis been run at the family
level the intercept would have been an extrapolation from 0.26 and would have had to
be labelled one.

## Model

28 targets, 4 per family, 7 families, perfectly balanced.

Primary:

    Delta_pair(t) = b0 + b1 * rhobar(t) + e(t),  OLS over the 28 targets.

Because the design is balanced at 4 targets per family, unweighted OLS already weights
every family equally; no reweighting is applied.

  b0                 estimates the non transfer part of the pairing effect
  b1 * mean(rhobar)  estimates the transfer part at the observed mean correlation

Secondary, confound robust:

    Delta_pair(t) = a_f(t) + b1w * rhobar(t) + e(t),  family fixed effects.

The pooled slope mixes within family and between family variation, and families differ
in library size, pool size, budget and history coverage as well as in correlation. The
fixed effects slope uses only within family variation and so is not confounded by any
family level property. It cannot estimate an absolute intercept, only a slope. Both are
reported. If the two slopes disagree materially, the pooled intercept is confounded and
the Results text must say so.

## Uncertainty

Targets within a family share a library, a pool, a kernel and a budget pair, so they
are not independent. There are 7 clusters. A random effects variance component is
poorly estimated at 7 clusters and asymptotic cluster robust standard errors are known
to be anti conservative there, so neither is used for inference. No naive OLS standard
error is reported as if it were valid.

Inference, all with a fixed seed and deterministic output:

1. Cluster bootstrap resampling FAMILIES with replacement, B = 10000, percentile
   intervals for b0, b1 and the implied transfer b1 * mean(rhobar). Resamples in which
   the predictor has near zero variance are discarded and counted.
2. Wild cluster bootstrap, restricted null, Rademacher weights, for the p value on
   b1 = 0. With 7 clusters there are 2^7 = 128 distinct weight vectors, so all 128 are
   enumerated and the p value is exact rather than simulated. The two sided floor is
   2/128 = 0.015625, the same floor the manuscript already prints beside its n = 7
   Wilcoxon tests. The floor is reported beside the p value.
3. Leave one family out refits, all 7.

The cluster bootstrap interval is the headline interval. The wild bootstrap p value is
reported beside it because the two can disagree at 7 clusters and reporting only the
more favourable one would be selection.

## What counts as evidence for, and what counts as evidence against

Fixed before the outcome was computed.

EVIDENCE FOR a transfer component:
  b1 > 0, the cluster bootstrap 95% interval for b1 excludes zero, and the wild
  cluster bootstrap p < 0.05. The implied transfer b1 * mean(rhobar) is then reported
  as a point estimate with its interval, and as a share of the total gain.

EVIDENCE AGAINST a transfer component:
  the interval for b1 contains zero AND the interval is informative, meaning its upper
  end implies a transfer share below 50% of the total gain. That is a positive finding:
  the pairing effect does not scale with measured target relatedness, which is what the
  manuscript's thesis predicts and what the current decomposition cannot show.

INCONCLUSIVE:
  the interval for b1 contains zero and is wide enough that a transfer share above 50%
  of the total gain remains inside it. Then the data do not separate the components and
  the Results text says exactly that, with the interval, and claims nothing else.

A flat slope is not a failed experiment. It is a stronger and more publishable result
than the present decomposition, because a bound of 115% of the gain excludes nothing
while a tight interval around a zero slope is direct evidence against correlation
driven transfer. This sentence is in the plan so that outcome cannot later be treated
as a disappointment and quietly reframed.

The result is reported whichever of the three it turns out to be. No outcome is a
reason to change the model, the predictor or the decision rule after the fact.

## Pre declared threats, all reported whatever they show

- Leave one family out: does the sign and rough size of b1 survive dropping each of
  the 7 families in turn.
- Single extreme family: CYP has the highest family median correlation and cathepsin
  contains the lowest target. Report both exclusions explicitly.
- Linearity: a quadratic term over the observed range, and the residual pattern. If a
  straight line does not describe the range, the intercept is not interpretable and
  the text says so.
- Support at zero: settled above, the support reaches +0.016, so the intercept is
  interpolation. The two near zero targets are named in the Results text so a reader
  can see what carries the intercept.
- Same regression on Delta_total. If the total gain slopes with correlation the same
  way the pairing contrast does, the decomposition adds nothing and the analysis is
  reporting a property of the gain, not of pairing. Report the two slopes side by side
  and their difference with a cluster bootstrap interval.
- Consistency with the manuscript's claim that measured labels beat permuted ones at
  zero population correlation. That claim is in the Discussion as 1.17 versus 0.96 hits
  per batch. Its units are hits per batch in a simulation, not final Recall@10 points
  in these panels, so only the sign and the fact of a non zero value at zero
  correlation can be compared, never the magnitude. Any claim of numerical agreement
  would be false and is ruled out here in advance.

## Deliverables

`scripts/transfer_slope.py` (deterministic, fixed seed), `results/transfer_slope.json`,
`report/generated/macros_transferslope.tex`, `report/generated/table_transferslope.tex`,
and a Results paragraph of at most 15 lines.

---

## Addendum, written after the first results were seen

Everything above was fixed before any contrast was computed. Everything in this
section was not. It was requested after the first results were reported and is
post hoc. No decision rule was fixed in advance for it, and it must not be
presented as pre-registered.

Two corrections to the record above.

Supplement S8 exists. The earlier claim that it was a dangling reference was
wrong: `report/supplement.tex` line 1089 is `\input{revision_controls}`, and
`report/revision_controls.tex` declares the eighth section, whose fourth
subsection is the synthetic separation of structure and relatedness. All three
`Supplement~S8` citations resolve. The further claim, that 1.17 and 0.96 are
hardcoded literals with no generator, is also now wrong: `scripts/
synthetic_separation.py` and `results/synthetic_separation.json` were added to
this worktree concurrently and are exactly that generator. This analysis reads
the artefact and asserts it reproduces the cells the supplement quotes, so the
provenance is checked rather than assumed.

The sign of the second component. `PP - stl` is minus 1.42 points, a small
disadvantage of the permuted arm against single task, not an advantage.

## The post hoc two component split

    total gain (MM - stl) = A + B,  A = MM - PP,  B = PP - stl

The identity is exact. A is the pairing contrast. B is what the multitask
machinery does when the auxiliary responses carry no correct compound pairing.

B cannot be cross target biological transfer. That follows from how B is built,
not from how B behaves: PP conditions and fits on permuted responses, so there
is no correct compound correspondence left for transfer to travel through.
B's flatness in relatedness is therefore a positive control on the permutation,
confirming it removed the relatedness dependent signal, and is not an
identifying fact. The write up must not present it as one.

Reported for each component: the mean with a cluster bootstrap interval over
families, the share of the total gain with an interval, the slope on relatedness
with an interval and the exact wild cluster bootstrap p, the leave one family
out slopes, the quadratic coefficient, and the within family slope.

## Reconciliation with S8.4, now that it can be read

S8.4 varies the primary to auxiliary correlation while holding the predictable
variance fraction s fixed, which is exactly the separation this analysis
attempts. Its quoted contrasts are arithmetic inputs here, never re-derived.
Hits per batch and Recall@10 points do not convert, so the comparison is made on
a unit free quantity, the share of the pairing contrast that the fit assigns to
the correlation independent part.

## What S8.4 turns out to say

The artefact carries the s = 0.75 row at all three loadings; the supplement
quotes that row only at c = 0. Fitting the contrast against correlation
separately at each structure level shows the slope is a function of structure,
not a property of transfer: it is steep at low structure and nearly flat at
high structure, while the relatedness independent part grows. The restriction
this whole analysis rests on, that the artefact does not depend on relatedness,
is therefore not safe in the regime the panels occupy, because the panels do
not hold structure fixed and cannot.

## The structure confound, tested rather than asserted

Also post hoc. Earlier reports from this analysis asserted that the relatedness
slope is confounded because families differ in how well the kernel describes
their targets. That assertion is now tested. The single task posterior's
predictive rank correlation against truth, read from the verified replay
records at the shared ten observation state, is a panel analogue of the
synthetic design's predictable variance fraction and involves no auxiliary
response.

It is strongly related to relatedness across families, negatively, and adding
it to the regression leaves most of the slope in place. The confound story is
therefore not supported by the one direct test available, and the earlier
assertion was too strong. The control is weak rather than reassuring, because
the structure coefficient is itself poorly determined, and controlling one
measured covariate is not exogeneity.

The direction matters and runs against the artefact reading. Structure is
higher where relatedness is lower, and the synthetic design puts the
relatedness independent part of the contrast higher at higher structure. A
gradient in that direction flattens a pooled slope. It cannot create one.

## The better structure proxy, run

Also post hoc. Three proxies, none of which reads an auxiliary response.

`replay_n10` is the single task predictive rank correlation at the shared ten
observation state. `replay_n50` is the same measurement at fifty observations,
the largest state every family reaches, which isolates the noise objection
from the definition: same quantity, five times the data. `cv_pool` is a five
fold cross validated Spearman on the whole censoring filtered pool using the
project's own fingerprints, Gram and surrogate, and is the better analogue of
the synthetic design's predictable variance fraction, because that is a
population property of a target rather than a state on one trajectory.

Retention of the relatedness slope is between 88 and 94 per cent under every
proxy, and 92 per cent with two of them in the model together. Reducing the
measurement noise moved retention by four points, so the direction of travel
exists, is small, and does not extrapolate to the slope dissolving. The
narrowing in the Discussion therefore stands unchanged.

The controls remain weak and the text says so. `cv_pool` varies little across
families, six of seven lying close together, so there is little for it to
absorb; `replay_n10` and `replay_n50` vary more but are noisier. Their
weaknesses differ and their answers agree, which is worth more than any one of
them, and is still not exogeneity. The wild cluster p on the relatedness slope
moves between 0.0469 and 0.0781 depending on the proxy, which is the
instability to expect at seven clusters and is reported rather than resolved.
