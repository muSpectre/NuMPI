#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
"""
``LinearConstraint`` on arrays of other array-API namespaces: multiplier,
tangent and projection agree with NumPy and stay in the namespace and on the
device of the weights (backends: see ArrayBackends).
"""

import numpy as np
import pytest

from NuMPI.Optimization import LinearConstraint


# ----------------------------------------------------------------------------

def test_linear_constraint_matches_numpy(be):
    rng = np.random.default_rng(7)
    a, g, y = rng.uniform(0.5, 1.5, 200), rng.normal(size=200), rng.normal(size=200)
    mask = rng.random(200) < 0.6
    zero_mask = rng.random(200) < 0.1
    reference = LinearConstraint(np.where(zero_mask, 0.0, a), 40.0)
    constraint = LinearConstraint(be.asarray(np.where(zero_mask, 0.0, a)), 40.0)

    assert constraint.multiplier(be.asarray(g)) == pytest.approx(reference.multiplier(g), rel=1e-13)
    assert constraint.multiplier(be.asarray(g), mask=be.asarray(mask)) == \
        pytest.approx(reference.multiplier(g, mask=mask), rel=1e-13)
    tangent = constraint.tangent(be.asarray(g), mask=be.asarray(mask))
    be.check(tangent)
    np.testing.assert_allclose(be.to_numpy(tangent), reference.tangent(g, mask=mask), atol=1e-13)
    projected = constraint.project(be.asarray(y), lo=0.0, hi=be.asarray(np.full(200, 0.5)),
                                   zero_mask=be.asarray(zero_mask))
    be.check(projected)
    np.testing.assert_allclose(be.to_numpy(projected),
                               reference.project(y, lo=0.0, hi=0.5, zero_mask=zero_mask), atol=1e-13)
