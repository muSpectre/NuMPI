#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
"""
``l_bfgs_subspace`` on arrays of other array-API namespaces.

Each test runs on the backends of the ``be`` fixture (see ArrayBackends):
numpy, array_api_strict on a second device (refuses every implicit host copy,
on the CPU in every CI run), and cupy on a GPU. The iteration must stay in the
namespace and on the device of ``x0``: ``fun`` gets such arrays, the result is
one, and only reduced scalars reach the host.

The problems are those of the NumPy tests (test_subspace_lbfgs.py), written
with the backend's namespace: a separable box problem, the Euclidean
projection onto a box and a hyperplane, the extended Rosenbrock function with
an upper bound, a compliance problem with a weighted volume constraint, and
the periodic contact problem with FFTs on the device.
"""

import numpy as np
import pytest

from NuMPI.Optimization import LinearConstraint, l_bfgs_subspace
from NuMPI.Testing.Assertions import assert_all_allclose, parallel_assert
from NuMPI.Tools import Reduction

from .ArrayBackends import backend
from .BoundConstrainedProblems import (compliance_data, compliance_minimiser, contact_problem,
                                       contact_reference)


# ----------------------------------------------------------------------------
# Problems in the namespace of a backend
# ----------------------------------------------------------------------------

def _quadratic(be, y, pnp):
    """0.5 ||x - y||^2; checks that every x is an array of the backend."""
    y = be.asarray(y)

    def fun_grad(x):
        be.check(x)
        diff = x - y
        return 0.5 * float(pnp.sum(diff * diff)), diff

    return fun_grad


def _compliance(be, c, eps, pnp):
    c = be.asarray(c)

    def fun_grad(x):
        be.check(x)
        return float(pnp.sum(c / (x + eps))), -c / (x + eps) ** 2

    return fun_grad


def _rosenbrock(be):
    """Extended Rosenbrock function on pairs (x1, x2) = reshape(x, (-1, 2))."""
    xp = be.xp

    def fun_grad(x):
        be.check(x)
        pairs = xp.reshape(x, (-1, 2))
        x1, x2 = pairs[:, 0], pairs[:, 1]
        valley = x2 - x1 ** 2
        energy = float(xp.sum(100 * valley ** 2 + (1 - x1) ** 2))
        grad = xp.stack([-400 * x1 * valley - 2 * (1 - x1), 200 * valley], axis=1)
        return energy, xp.reshape(grad, x.shape)

    return fun_grad


def _contact(be, n):
    """Pressure form of the contact problem with FFTs of the backend."""
    xp = be.xp
    q = 2 * np.pi * np.abs(np.fft.rfftfreq(n, d=1 / n))
    compliance = np.zeros_like(q)
    compliance[1:] = 2 / q[1:]
    compliance = be.asarray(compliance)
    *_, h = contact_problem(n)
    h = be.asarray(h)

    def fun_grad(p):
        be.check(p)
        Gp = xp.fft.irfft(compliance * xp.fft.rfft(p), n=n)
        return 0.5 * float(xp.sum(p * Gp)) + float(xp.sum(p * h)), Gp + h

    return fun_grad


# ----------------------------------------------------------------------------
# Serial
# ----------------------------------------------------------------------------

def test_box_matches_clip(be):
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    res = l_bfgs_subspace(_quadratic(be, y, Reduction()), be.asarray(np.zeros(300)),
                          bounds_lo=-0.5, bounds_hi=be.asarray(np.full(300, 0.7)), gtol=1e-12)
    assert res.success, res.message
    be.check(res.x)
    be.check(res.jac)
    np.testing.assert_allclose(be.to_numpy(res.x), np.clip(y, -0.5, 0.7), atol=1e-12)


def test_box_and_equality_matches_projection(be):
    rng = np.random.default_rng(2)
    y = rng.normal(size=400)
    expected = LinearConstraint(np.ones(400), 100.0).project(y, lo=0.0)
    constraint = LinearConstraint(be.asarray(np.ones(400)), 100.0)
    res = l_bfgs_subspace(_quadratic(be, y, Reduction()), be.asarray(np.full(400, 0.25)),
                          bounds_lo=0.0, linear_constraint=constraint, gtol=1e-12, maxiter=2000)
    assert res.success, res.message
    be.check(res.x)
    np.testing.assert_allclose(be.to_numpy(res.x), expected, atol=1e-10)


def test_minimiser_without_an_unknown_inside_the_box(be):
    """min c.x with sum(x) = 10 in [0, 1]^40, from a vertex that is not the
    minimiser: the multiplier comes from the unknowns on the bounds."""
    cost = be.asarray(np.arange(1.0, 41.0))
    pnp = Reduction()

    def fun_grad(x):
        be.check(x)
        return float(pnp.sum(cost * x)), cost

    minimiser = np.where(np.arange(40) < 10, 1.0, 0.0)
    constraint = LinearConstraint(be.asarray(np.ones(40)), 10.0)
    res = l_bfgs_subspace(fun_grad, be.asarray(minimiser[::-1].copy()), bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=constraint)
    assert res.success, res.message
    be.check(res.x)
    np.testing.assert_allclose(be.to_numpy(res.x), minimiser, atol=1e-12)


def test_rosenbrock_upper_bound(be):
    x0 = np.tile([-1.2, 1.0], 20)
    res = l_bfgs_subspace(_rosenbrock(be), be.asarray(x0), bounds_hi=0.5, gtol=1e-9, maxiter=5000)
    assert res.success, res.message
    be.check(res.x)
    np.testing.assert_allclose(be.to_numpy(res.x), np.tile([0.5, 0.25], 20), atol=1e-7)


def test_compliance_with_weighted_volume_constraint(be):
    n = 500
    c, a, volume, eps = compliance_data(n)
    res = l_bfgs_subspace(_compliance(be, c, eps, Reduction()), be.asarray(np.full(n, volume / a.sum())),
                          bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(be.asarray(a), volume),
                          gtol=1e-10, maxiter=5000)
    assert res.success, res.message
    be.check(res.x)
    np.testing.assert_allclose(be.to_numpy(res.x), compliance_minimiser(c, a, volume, eps), atol=1e-8)


def test_contact_with_mean_constraint(be):
    n, p_mean = 512, 0.2
    res = l_bfgs_subspace(_contact(be, n), be.asarray(np.full(n, p_mean)), bounds_lo=0.0,
                          linear_constraint=LinearConstraint(be.asarray(np.ones(n)), n * p_mean),
                          gtol=1e-11, maxiter=5000)
    assert res.success, res.message
    be.check(res.x)
    reference = contact_reference(p_mean, n)
    np.testing.assert_allclose(be.to_numpy(res.x), reference, atol=1e-8 * reference.max())


def test_zero_mask_and_precond(be):
    """Entries pinned to zero and a diagonal preconditioner, on the backend:
    the preconditioner gets and returns arrays of the backend."""
    rng = np.random.default_rng(13)
    y, w = rng.normal(size=200), 10 ** rng.uniform(-2, 2, size=200)
    zero = rng.random(200) < 0.2
    w_be = be.asarray(w)

    def fun_grad(x):
        be.check(x)
        diff = x - be.asarray(y)
        return 0.5 * float(Reduction().sum(w_be * diff * diff)), w_be * diff

    def precond(v):
        be.check(v)
        return v / w_be

    res = l_bfgs_subspace(fun_grad, be.asarray(np.ones(200)), bounds_lo=-0.5, zero_mask=be.asarray(zero),
                          gtol=1e-12, precond=precond)
    assert res.success, res.message
    be.check(res.x)
    assert res.nit <= 2
    np.testing.assert_allclose(be.to_numpy(res.x), np.where(zero, 0, np.maximum(y, -0.5)), atol=1e-12)


@pytest.mark.parametrize("inadmissible", [np.inf, np.nan])
def test_inadmissible_trial_point_rejected(be, inadmissible):
    """Minimise -sum(x) for x >= 0, where points with x > 1 are inadmissible:
    the objective returns a non-finite energy and a zero gradient there."""
    pnp = Reduction()

    def fun_grad(x):
        be.check(x)
        if float(pnp.max(x)) > 1.0:
            return inadmissible, be.xp.zeros_like(x)
        return -float(pnp.sum(x)), -be.xp.ones_like(x)

    res = l_bfgs_subspace(fun_grad, be.asarray(np.full(4, 0.5)), bounds_lo=0.0, gtol=1e-8, maxiter=50)
    assert not res.success and res.message == "LINE SEARCH FAILED"
    be.check(res.x)
    assert res.fun == -4.0
    np.testing.assert_array_equal(be.to_numpy(res.x), np.ones(4))


def test_preconditioned_contact(be):
    """Pressure control with the stiffness as preconditioner, FFTs on the
    backend."""
    n, p_mean = 512, 0.2
    q = 2 * np.pi * np.abs(np.fft.rfftfreq(n, d=1 / n))
    stiffness = be.asarray(0.5 * q)

    def apply_K(v):
        be.check(v)
        return be.xp.fft.irfft(stiffness * be.xp.fft.rfft(v), n=n)

    res = l_bfgs_subspace(_contact(be, n), be.asarray(np.full(n, p_mean)), bounds_lo=0.0,
                          linear_constraint=LinearConstraint(be.asarray(np.ones(n)), n * p_mean),
                          gtol=1e-11, maxiter=5000, precond=apply_K)
    assert res.success, res.message
    be.check(res.x)
    reference = contact_reference(p_mean, n)
    np.testing.assert_allclose(be.to_numpy(res.x), reference, atol=1e-8 * reference.max())


def test_matches_numpy(be):
    """The same run on NumPy and on the backend: same solution and nearly the
    same path (reductions on a GPU may sum in another order)."""
    n = 500
    c, a, volume, eps = compliance_data(n)
    results = []
    for b in (backend("numpy"), be):
        results.append(l_bfgs_subspace(
            _compliance(b, c, eps, Reduction()), b.asarray(np.full(n, volume / a.sum())),
            bounds_lo=0.0, bounds_hi=1.0, linear_constraint=LinearConstraint(b.asarray(a), volume),
            gtol=1e-10, maxiter=5000))
    reference, res = results
    assert res.success and reference.success
    assert abs(res.nit - reference.nit) <= 0.2 * reference.nit
    np.testing.assert_allclose(be.to_numpy(res.x), np.asarray(reference.x), atol=1e-9)


def test_constraint_on_another_namespace_rejected(be):
    if be.name == "numpy":
        pytest.skip("needs a second namespace")
    with pytest.raises(ValueError):
        l_bfgs_subspace(_quadratic(be, np.zeros(4), Reduction()), be.asarray(np.zeros(4)),
                        linear_constraint=LinearConstraint(np.ones(4), 1.0))


# ----------------------------------------------------------------------------
# MPI
# ----------------------------------------------------------------------------

def _distribute(global_arr, comm):
    return np.array_split(global_arr, comm.Get_size())[comm.Get_rank()]


def test_mpi_box_and_equality(be, comm):
    pnp = Reduction(comm)
    n = 300
    rng = np.random.default_rng(4)
    y = rng.normal(size=n)
    expected = LinearConstraint(np.ones(n), 50.0).project(y, lo=0.0)
    y_local = _distribute(y, comm)
    res = l_bfgs_subspace(_quadratic(be, y_local, pnp), be.asarray(np.full(len(y_local), 50.0 / n)),
                          bounds_lo=0.0,
                          linear_constraint=LinearConstraint(be.asarray(np.ones(len(y_local))), 50.0, pnp=pnp),
                          comm=comm, gtol=1e-12, maxiter=2000)
    parallel_assert(comm, res.success, res.message)
    be.check(res.x)
    assert_all_allclose(comm, be.to_numpy(res.x), _distribute(expected, comm), atol=1e-10)


def test_mpi_compliance_with_weighted_volume_constraint(be, comm):
    pnp = Reduction(comm)
    n = 500
    c, a, volume, eps = compliance_data(n)
    c_local, a_local = _distribute(c, comm), _distribute(a, comm)
    res = l_bfgs_subspace(_compliance(be, c_local, eps, pnp),
                          be.asarray(np.full(len(c_local), volume / a.sum())),
                          bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(be.asarray(a_local), volume, pnp=pnp),
                          comm=comm, gtol=1e-10, maxiter=5000)
    parallel_assert(comm, res.success, res.message)
    be.check(res.x)
    expected = _distribute(compliance_minimiser(c, a, volume, eps), comm)
    assert_all_allclose(comm, be.to_numpy(res.x), expected, atol=1e-8)
