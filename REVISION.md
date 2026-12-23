# Response to the RECOMB reviews of submission 98

We thank the four reviewers for their careful reading. Their comments
separated two questions that our original framing had run together. Does the
model use the measured labels at all? And how much of the gain reflects real
biological relationships between targets? The revision answers the first and
is explicit about what our data can and cannot say about the second.

The paper now carries a title that matches that scope: *Interpreting
Auxiliary Assay Gains in Molecular Bayesian Optimization: Activity,
Acquisition, and Historical Coverage*. We also separate the two planned
campaign contrasts from the exploratory checks added after review.

Section numbers refer to the revision. S refers to the supplement.

## Reviewer 1

1. **Central message, and the status of C3 and C4.** Uncertainty and
   historical coverage are now central to the explanation in Section 3.3 and
   in the Discussion. We kept C1 and C2 as the primary contrasts, because
   relabelling exploratory tests as confirmatory after seeing their results
   would misstate how the study was run. The abstract explains why the assignment of activities matters
   and how the search rule can change the apparent advantage.

2. **Permuted labels and inconsistent fits.** We agree that shuffling can
   damage the model. C1 is not designed to avoid that. It measures how
   sensitive the gain is to which compound each label sits on. The four C2
   policies are diagnostic interventions rather than deployable methods.
   Section 3.2 now derives the change in conditional mean at fixed fitted
   parameters and observations, in Eq. 4. S8.4 shows that a finite advantage
   is still possible at zero population correlation.

3. **Coupling and the title.** The descriptive rank correlation of +0.96
   across seven families is consistent with a model that uses related
   activity signals. It does not tell us how much of the gain came from biological
   transfer. We removed the categorical title and state the limits of
   attribution in Sections 3.2 and 4.

4. **Uniform nonnegative coupling.** One scalar makes the two extremes, zero
   sharing and complete sharing, easy to interpret. It cannot represent
   heterogeneous or negative correlations, which is a real limitation. In
   S8.3 under a uniform history, measured against permuted EI gave 1.071
   against 0.897 hits with shared coupling, and 1.085 against 0.884 with a
   signed pairwise fit. These are single batch averages. How much the
   sequential C2 interaction depends on the restriction remains open.

5. **C3 and C4 with measured labels.** S8.3 crosses measured and permuted
   labels with uniform and preferential locations at matched primary states.
   Doubling the predictive SD moved measured shared EI from 1.098 to 0.933
   hits under preferential histories, and from 1.071 to 0.996 under uniform
   ones. This checks whether the sensitivity survives when the labels are
   real. The preferential replay is not the same as the full withheld
   history campaign.

6. **The JAK gain under randomized labels.** Section 3.3 and S2 show the same
   rounded +2.03 percentage points for MT and for joint fitting with
   coupling fixed at zero. Scaling the single task SD by 0.80 gave +2.34
   points. Direct cross target conditioning was not needed here. These
   comparisons point to plausible routes through shared parameter fitting
   and acquisition. They do not assign exact causal shares.

7. **Direct interaction and the architecture ablation.** S8.2 now compares
   within family changes directly. Basis minus MT was +3.20 points with
   randomized responses and +5.33 with measured labels, each with a Holm
   adjusted p of 0.046875. Adding the seventh family made every one of these
   contrasts smaller while extending the agreement from 6 of 6 families to 7
   of 7 in all six contrasts; the adjusted p fell because that is where the
   sign-flip floor moved, not because any effect grew, and we do not read it
   as significance acquired. The paper distinguishes randomized responses from
   permuted ones and cautions against comparing magnitudes across the two.
   We also substituted a chemistry only trend of equal rank for the
   auxiliary trend, meaning it to test the feature source. It cannot. That
   arm reads no auxiliary assay, so its selections do not respond to how
   the historical locations were chosen, and its recall is identical
   campaign by campaign under preferential and uniform histories in every
   family under both response qualities. Its history design effect is
   exactly zero rather than small, so Basis minus chemistry reduces to the
   Basis history design effect and returns the estimate and interval we
   already report for Basis alone. Equal rank is held fixed in how the
   comparator is built, but the quantity being differenced is a response to
   history design, which an arm blind to the auxiliary assay cannot have.
   S8.2 states this and withdraws the ablation as evidence on the feature
   source question. Answering it needs a comparator that reads an auxiliary
   assay while holding rank fixed, which we do not have and do not claim.
   The Basis and MT comparison does not isolate every covariance difference between Basis
   and MT, so we make no claim that one architecture is better.

## Reviewer 2

1. **Intervening on coupling.** S8.3 holds the measured responses, the
   primary state, the noise ratio, and the signal variance fixed. Setting r
   to 0, 0.5, and 0.9 gave 1.000, 1.112, and 1.013 hits under uniform
   histories. Under preferential sampling, recovery peaked at the
   intermediate setting. This tests the next decision only.

2. **Alternative covariance.** We implemented the flexible covariance
   option as a fixed state replay rather than as a sequential arm. S8.3
   allows pair specific negative entries subject to positive
   semidefiniteness, holding the molecular representation fixed. Those
   estimates are single batch averages at matched primary states and do not
   measure cumulative recall, so how far the sequential C2 interaction
   depends on the restriction remains open. Response 1.4 gives the numerical
   comparison and its scope.

3. **Selection and structure.** S8.4 varies predictable variance and shared
   feature loading in synthetic data and states the implied correlation. In S7
   we compare all four targets with pairwise samples from the same newer
   BindingDB snapshot. Across 42 pairs, the mean change in Spearman
   correlation was +0.015. Individual changes ran in both directions.
   Section 4 explains why this does not establish the effect of selection
   on recovery in the original campaigns.

4. **Statistical resolution.** The original six families showed the same
   direction for both planned contrasts. We added cathepsin after reviewing
   those results. Both contrasts also held in this family. The Holm adjusted
   p value for each changed from 0.0625 to 0.03125. We report both analyses
   in S1 and treat the expanded panel as exploratory. S8 reports sensitivity
   to leaving out individual families and distinguishes the FGFR and SSTR
   replays from full campaigns.

5. **Alternative endpoints.** S8.1 recomputes fractional tie credit from the
   archived trajectories. C1 gains at recall cutoffs 5, 10, and 20 were
   10.04, 12.08, and 10.27 points. The difference in best observed activity
   was +0.033 pIC50, with a 95% interval of [−0.008, +0.074]. That is not
   sufficient evidence of improvement in the single best hit.

## Reviewer 3

1. **Novelty.** The introduction now credits Caruana's 1997 shuffle test. Our
   contribution is the crossed fitting and conditioning comparison, the
   matched replay analysis, and the calibrated selection control. Eq. 4
   makes the model level interpretation explicit. We do not claim a new
   optimizer.

2. **Choice of acquisition function.** S8.3 compares EI, upper confidence
   bound, probability of improvement, posterior mean, and a threshold rule
   on identical states. This is a ranking comparison, with no claim about
   long run policy ordering.

3. **Recovering many hits.** The threshold rule uses the observed primary
   80th percentile plus the probability rule offset, not the unknown library
   cutoff. S8.1 and the Conclusion report recovery and best activity
   separately.

4. **Figure 4.** We agree that it carried little information. We removed it
   and report the reversal and uncertainty comparison in Section 3.3.

5. **Why historical compounds may be avoided.** Section 3.3 relates the
   smaller predictive SD at historical compounds to EI and reports the
   calibrated penalty control, which reproduced 73% of the CYP reversal at
   90% coverage. We define coverage as the union of distinct locations
   divided by library size, and we explain why excluding hits is an oracle
   stress test.

6. **The failed reproduction.** Thank you for running the code and reporting
   the traceback. The original assertion assumed one particular ranking
   among compounds tied at tenth place. The validator now enforces feasible
   bounds and a common top ten set across the recorded decisions for each
   target, and the regression tests include inconsistent assignments. S8.1
   recomputes the fractional scores independently. We cannot identify your
   exact Ubuntu environment from the traceback alone, but this removes the
   portability risk it exposed.

7. **The abstract.** We open with the question of what a recovery gain
   measures. We then explain why shuffling cannot isolate transfer and
   how a decline in baseline recovery can widen the apparent advantage.
   Section 2.2 describes the analysis and S1 gives the statistical details.

## Reviewer 4

1. **Scope and inference.** Section 2.2 distinguishes the original study
   from the exploratory expansion. Section 4 explains what the controls
   establish about transfer and where their interpretation is limited.

2. **Equations and figures.** Sections 2.1 and 3.2 explain the covariance,
   EI, and the fixed state conditioning identity. Figure 2 is redrawn. It
   traces inputs through fitting, conditioning, and ranking, and shows the
   primary feedback loop. The former Figure 4 is gone.

3. **Delivering the supplement.** You were right that the supplement was hard
   to find and carried a different title. It now shares the paper title. The
   build produces `paper.pdf` and `supplement.pdf` as separate files and
   checks references and layout, and both must accompany any future
   submission. The original GitHub link identifies the original archive
   only, until the revision is published.
