"""Invariants for the paired revision diagnostic."""
import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    "revision_probe", Path(__file__).resolve().parents[1] / "scripts" / "revision_probe.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_score_batch_fixed_inputs_and_history_ratio():
    mu = np.arange(6, dtype=float)
    sd = np.ones(6)
    obs = np.array([0.])
    cand = np.arange(6)
    truth = np.arange(6, dtype=float)
    a = module.score_batch(mu, sd, obs, cand, truth, np.array([4, 5]), 2,
                           np.zeros(6))
    b = module.score_batch(mu, sd, obs, cand, truth, np.array([4, 5]), 2,
                           np.zeros(6))
    assert a == b
    assert a["greedy"]["selected"] == [5, 4]
    assert a["greedy"]["historical_selection_ratio"] == 3.0


def test_real_block_probe_invariants():
    path = module.ROOT / "data" / "bindingdb" / module.BLOCKS["abc"]
    frame, targets, rows = module.sample_block(path, 36, 3)
    assert len(targets) == 4 and len(np.unique(rows)) == 36
    X = module.fingerprint_matrix(frame.smiles.tolist())
    K = module.tanimoto_gram(X, X)
    a = module.probe(K, frame[targets].to_numpy(float), 0, 3, 6, 4, 3,
                     rho_grid=(0.0, 0.5))
    assert len(a["arms"]) == 4
    assert set(a["coupling_intervention"]) == {"0.0", "0.5", "0.9"}
    for arm in a["arms"].values():
        assert set(arm["native"]) == set(module.ACQUISITIONS)
        assert len(arm["sd_x0.5"]["ei"]["selected"]) == 4
        assert not set(arm["native"]["ei"]["selected"]) & set(a["observed"])
    params = list(a["coupling_intervention"].values())
    assert len({x["parameters"]["eta"] for x in params}) == 1
    assert len({x["parameters"]["signal_variance"] for x in params}) == 1
