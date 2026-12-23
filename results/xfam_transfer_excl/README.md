# Read the `potency` field in these artefacts as `identity`, not as stored

Every JSON in this directory records

    "provenance": { "source": "data/cache/tdc/kiba_score.csv",
                    "potency": "nanomolar", ... }

and that pairing is wrong. KIBA scores are already higher-is-better, so the
direction these campaigns needed is `identity`. `nanomolar` applies
`9 - log10(Y)`, which on this value range is a strictly decreasing map
(Spearman against the raw column is exactly -1.0, and the transformed top ten
shares no compound with the true top ten). A campaign that had actually used it
would have optimised for the weakest binders.

**The stored results are sound. Only the record is wrong.** `build_block`
returns a cached block CSV *before* applying the potency transform, and the
cache key does not include potency, so `--potency` is inert whenever the cache
hits. The eighteen cached blocks these runs read hold raw KIBA values (column
ranges 9.96 to 15.80) and their row counts match the `n_block` recorded here
exactly. So the campaigns conditioned and scored on raw KIBA scores, in the
correct direction, and every number in this directory stands.

## How the wrong record got written

`scripts/run_xfam_options.py` passed `--source <kiba>` and no `--potency`. The
guard that exists to catch exactly this was keyed on the *family name* and
gated on `not --blocks-from`. These blocks are reached through `--blocks-from`,
so their labels are `k01`..`k18`, no `PANEL_FAMILIES` entry matched, the guard
never fired, and the flag kept its BindingDB default. `block_provenance` then
recorded that default faithfully.

## What was changed, and what was not

Changed: `dense_block_campaign.resolve_potency` now keys on `--source`, which
is where the direction of `Y` lives, and runs on every route into a block.
`init_headroom.py` carried the same bypass and shares the resolver.
`run_xfam_options.py` passes `--potency identity` explicitly.
`tests/test_potency_resolution.py` pins the bypass closed.

**Not changed: these artefacts.** Editing a provenance record to say what the
run should have said is itself a provenance problem, and it would leave no
trace that the field had ever been wrong. The note is here instead.
