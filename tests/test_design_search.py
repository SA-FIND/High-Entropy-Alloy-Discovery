"""The search evaluates many alloys at once; these values must match the one-alloy functions."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
pytest.importorskip("pymoo")
import design_nsga2 as design  # noqa: E402


@pytest.fixture(scope="module")
def alloys():
    return design.BoundedRepair()._do(None, np.random.default_rng(0).random((60, 9)) * 0.35)


def test_repaired_alloys_obey_the_composition_rules(alloys):
    n = (alloys > 0).sum(1)
    assert np.allclose(alloys.sum(1), 1) and n.min() >= 4 and n.max() <= 6
    assert alloys[alloys > 0].min() >= 0.05 and alloys.max() <= 0.35


def test_many_alloys_at_once_match_one_at_a_time(alloys):
    f = [design.to_fractions(x) for x in alloys]
    physics, misfit, rho = design.physics_many(alloys, 1000.0)
    assert np.allclose(design.magpie_many(alloys), [design.HybridPredictor.magpie(g) for g in f], rtol=1e-12, atol=1e-9)
    assert np.allclose(physics, [1000 * design.predict_rom(g, 1273.15) for g in f], rtol=1e-12)
    assert np.allclose(misfit, [design.misfit_delta(g) for g in f], rtol=1e-12)
    assert np.allclose(rho, [design.density(g) for g in f], rtol=1e-12)


def test_merge_keeps_the_best_alloy_per_vec_step():
    class Fake:
        goals = {0.1: (-1.0, 4.101), 0.2: (-2.0, 4.102), 0.3: (-1.5, 4.2), 0.4: (-3.0, 4.3)}

        def evaluate(self, X, return_values_of):
            return np.array([self.goals[x[0]] for x in X])

    kept = design.merge(Fake(), [np.array([[0.1], [0.3]]), np.array([[0.2], [0.4]])])
    assert [x[0] for x in kept] == [0.2, 0.4]  # 0.1 loses its VEC step, 0.3 is beaten by a lower-VEC alloy
