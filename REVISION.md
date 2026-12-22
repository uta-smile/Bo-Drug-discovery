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
   would misstate how the study was run. The abstract now gives the six
   family sampling contrast before the extreme CYP stress test.

2. **Permuted labels and inconsistent fits.** We agree that shuffling can
   damage the model. C1 is not designed to avoid that. It measures how
   sensitive the gain is to which compound each label sits on. The four C2
   policies are diagnostic interventions rather than deployable methods.
   Section 3.2 now derives the change in conditional mean at fixed fitted
   parameters and observations, in Eq. 4. S8.4 shows that a finite advantage
   is still possible at zero population correlation.

3. **Coupling and the title.** The descriptive rank correlation of +0.94
   across six families is consistent with a model that uses related activity
   signals. It does not tell us how much of the gain came from biological
   transfer. We removed the categorical title and state the limits of
   attribution in Sections 3.2 and 4.

4. **Uniform nonnegative coupling.** One scalar makes the two extremes, zero
   sharing and complete sharing, easy to interpret. It cannot represent
   heterogeneous or negative correlations, which is a real limitation. In
   S8.3 under a uniform history, measured against permuted EI gave 0.964
   against 0.771 hits with shared coupling, and 0.964 against 0.724 with a
   signed pairwise fit. These are single batch averages. How much the
   sequential C2 interaction depends on the restriction remains open.

5. **C3 and C4 with measured labels.** S8.3 crosses measured and permuted
   labels with uniform and preferential locations at matched primary states.
   Doubling the predictive SD moved measured shared EI from 0.958 to 0.828
   hits under preferential histories, and from 0.964 to 0.958 under uniform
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
   within family changes directly. Basis minus MT was +3.40 points after
   permutation and +5.95 with measured labels, each with a Holm adjusted p
   of 0.09375. A rank matched chemistry only trend tests the feature source.
   The comparison does not isolate every covariance difference between Basis
   and MT, so we make no claim that one architecture is better.

## Reviewer 2

1. **Intervening on coupling.** S8.3 holds the measured responses, the
   primary state, the noise ratio, and the signal variance fixed. Setting r
   to 0, 0.5, and 0.9 gave 0.813, 1.005, and 1.026 hits under uniform
   histories. Under preferential sampling, recovery peaked at the
   intermediate setting. This tests the next decision only.

2. **Alternative covariance.** We took the flexible covariance option. S8.3
   allows pair specific negative entries subject to positive
   semidefiniteness, holding the molecular representation fixed. Response
   1.4 gives the numerical comparison and its scope.

3. **Selection and structure.** S8.4 varies predictable variance and shared
   feature loading in synthetic data and states the implied correlation. The
   original four target blocks omit observations recorded on only one pair.
   The optional audit in `scripts/revision_endpoints.py` checks the source
   intersection before comparing pairwise, complete, and filtered
   correlations. The source dump was not available to us, so we report no
   pairwise estimates. Selection bias is still unquantified, and Section 4
   says so.

4. **Statistical resolution.** Section 2.2 reports a raw p of 0.03125 and a
   Holm adjusted p of 0.0625 for each planned test. With six families, that
   procedure cannot reject at a family wise 5% level. S8 adds leave one
   family out sensitivity and replay results on cathepsins, FGFR, and SSTR.
   We do not count those as independent full campaign replications.

5. **Alternative endpoints.** S8.1 recomputes fractional tie credit from the
   archived trajectories. C1 gains at recall cutoffs 5, 10, and 20 were
   11.15, 12.74, and 11.10 points. The difference in best observed activity
   was +0.041 pIC50, with a 95% interval of [−0.003, 0.085]. That is not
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

7. **The abstract.** We now motivate the attribution question before
   describing the controls, report the multiplicity correction, and separate
   the six family evidence from the extreme stress test.

## Reviewer 4

1. **Scope and inference.** Sections 2 and 3 now separate the two planned
   contrasts from the additional explanatory analyses. Section 4 gives a
   reporting checklist and states the limits of biological attribution.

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
