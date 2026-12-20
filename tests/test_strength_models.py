import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import strength_models as sm  # noqa: E402


def test_hybrid_never_predicts_a_negative_strength():
    # every training alloy is 1000 MPa weaker than the theory says; the new one starts at 100 MPa
    X = np.arange(40.0).reshape(-1, 1)
    physics = np.full(40, 1500.0)
    out = sm.fit_predict("hybrid", X, physics - 1000.0, physics, X[:1], np.array([100.0]))
    assert out[0] == 0.0
