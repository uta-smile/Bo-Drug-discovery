# The twelve `sdrefu_*_shuf.json` that record no permutation scope

`scripts/dense_block_campaign.py` writes two fields whenever `--aux-shuffle`
runs: `aux_permutation_scope`, which is non-null exactly when the shuffle ran,
and `aux_permutations`, the per-(target, repeat) provenance of each draw.

Twelve stored artefacts carry neither:

    sdrefu_{cyp,dpp,hdac,jak,mmp,pi3k}_b{74,111,66,99,83,125,200,300,55,82,130,195}_shuf.json

They predate the field. The two cathepsin files written for the seventh family,
`sdrefu_cathepsin_b37_shuf.json` and `sdrefu_cathepsin_b55_shuf.json`, were
produced after it and do carry both, which is what dates the change.

**An absent field reads the same whether it is absent for a reason or absent by
accident, so this says which.** For those twelve the null that ran is recoverable
only from the `_shuf` suffix in the filename, and a rename would lose it. The
scope they ran under is `library`, the whole-column permutation that was the
flag's default and still is; `experiments/03_randomized_responses_c1.sh` passes
no `--aux-permutation-scope`, so the default is what they got.

**They are not rewritten.** Adding a field to a stored artefact to say what the
run would have recorded had the code been newer is inventing a record of a run
nobody watched. The same reasoning kept provenance out of the three stored
`results/kiba_*.json` when `block_provenance` was added, and it applies here.
Re-runs carry both fields for real.

## This matters for more than tidiness

`library` scope and `history` scope are different nulls, and the manuscript's C1
is the second one. The crossed protocol permutes "only the actually observed
responses within each auxiliary target"
(`results/crossed_auxiliary_v1/README.md`), which is `history`. A reader who
assumed these twelve were the manuscript's C1 null, because they are the files
named after C1's experiment script, would be comparing against the wrong
construction. The campaign-level shuffle in
`experiments/03_randomized_responses_c1.sh` is a companion null reported
alongside `--aux-quality 0`; the contrast the paper quotes as C1 is `MM - PP`
from the crossed archive.
