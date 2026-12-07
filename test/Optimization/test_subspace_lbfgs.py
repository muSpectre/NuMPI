#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
"""
Tests for ``l_bfgs_subspace`` on NumPy arrays, serial and MPI-parallel.

Problems and their ground truths:

- separable quadratics with a box (and an equality): ``clip(y, lo, hi)`` and
  the Euclidean projection of ``LinearConstraint.project``;
- the extended Rosenbrock function of ``MinimizationProblems``, unbounded
  (minimum at x = 1) and with the upper bound x <= 0.5 (every pair at
  (0.5, 0.25));
- a nonlinear compliance-type objective ``sum c / (x + eps)`` with
  ``0 <= x <= 1`` and a weighted volume constraint ``<a, x> = V``, solved
  analytically up to a one-dimensional root search;
- a periodic contact problem (half-space Green's function, many active bounds
  that change during the iteration), with and without a mean constraint:
  the Polonsky-Keer constrained CG.

The MPI tests distribute each problem over the ranks of the ``comm`` fixture
and compare with the serial or analytic solution.
"""

import numpy as np
import pytest

import NuMPI.Optimization.SubspaceLBFGS as subspace_lbfgs
from NuMPI.Optimization import LinearConstraint, l_bfgs_subspace
from NuMPI.Testing.Assertions import assert_all_allclose, parallel_assert
from NuMPI.Tools import Reduction

import test.Optimization.MinimizationProblems as mp
from test.Optimization.BoundConstrainedProblems import (compliance_data, compliance_minimiser,
                                                        contact_operators, contact_problem,
                                                        contact_reference)
from test.Optimization.MPIMinimizationProblems import MPI_Objective_Interface


# ----------------------------------------------------------------------------
# Problems
# ----------------------------------------------------------------------------

def _weighted_quadratic(y, w):
    """0.5 * sum(w_i (x_i - y_i)^2), ill-conditioned for spread-out weights."""
    def fun_grad(x):
        diff = x - y
        return 0.5 * float(np.sum(w * diff * diff)), w * diff
    return fun_grad


def _compliance(c, eps, pnp=np):
    """sum(c / (x + eps)): convex and nonlinear for x > -eps."""
    def fun_grad(x):
        return float(pnp.sum(c / (x + eps))), -c / (x + eps) ** 2
    return fun_grad


# ----------------------------------------------------------------------------
# Separable quadratics
# ----------------------------------------------------------------------------

def test_unbounded_recovers_minimiser():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    w = 10 ** rng.uniform(-1, 1, size=200)
    res = l_bfgs_subspace(_weighted_quadratic(y, w), np.zeros(200), gtol=1e-12, maxiter=1000)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, y, atol=1e-10)


def test_box_matches_clip():
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    w = 10 ** rng.uniform(-2, 2, size=300)
    lo, hi = -0.5 * np.ones(300), 0.7
    res = l_bfgs_subspace(_weighted_quadratic(y, w), np.zeros(300), bounds_lo=lo, bounds_hi=hi,
                          gtol=1e-12, maxiter=5000)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, np.clip(y, lo, hi), atol=1e-10)


def test_initial_guess_outside_bounds_is_projected():
    y = np.linspace(-1, 1, 50)
    res = l_bfgs_subspace(_weighted_quadratic(y, np.ones(50)), 5 * np.ones(50),
                          bounds_lo=0.0, gtol=1e-12)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, np.maximum(y, 0), atol=1e-12)


def test_box_and_equality_matches_projection():
    """
    min 0.5 ||x - y||^2 s.t. x >= 0, sum(x) = V is the Euclidean projection
    of y onto that set, which LinearConstraint.project computes directly.
    """
    rng = np.random.default_rng(2)
    y = rng.normal(size=400)
    constraint = LinearConstraint(np.ones(400), 100.0)
    res = l_bfgs_subspace(_weighted_quadratic(y, np.ones(400)), np.ones(400) / 4, bounds_lo=0.0,
                          linear_constraint=constraint, gtol=1e-12, maxiter=2000)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, constraint.project(y, lo=0.0), atol=1e-10)
    assert abs(res.x.sum() - 100.0) < 1e-9


def test_separate_jac_callable():
    y = np.linspace(-1, 1, 64)
    res = l_bfgs_subspace(lambda x: 0.5 * float(np.sum((x - y) ** 2)), np.zeros(64),
                          jac=lambda x: x - y, bounds_lo=-0.25, bounds_hi=0.25, gtol=1e-12)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, np.clip(y, -0.25, 0.25), atol=1e-12)


def test_nd_x0_keeps_shape():
    y = np.linspace(-1, 1, 60).reshape(6, 10)
    res = l_bfgs_subspace(_weighted_quadratic(y, 1.0), np.zeros((6, 10)), bounds_lo=0.0, gtol=1e-12)
    assert res.success, res.message
    assert res.x.shape == (6, 10) and res.jac.shape == (6, 10)
    np.testing.assert_allclose(res.x, np.maximum(y, 0), atol=1e-12)


# ----------------------------------------------------------------------------
# Nonlinear problems
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("n", [10, 40])
def test_rosenbrock_unbounded(n):
    x0 = mp.Extended_Rosenbrock.startpoint(n)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,), gtol=1e-9, maxiter=5000)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, mp.Extended_Rosenbrock.xmin(n), atol=1e-7)


@pytest.mark.parametrize("n", [10, 40])
def test_rosenbrock_upper_bound(n):
    """With x <= 0.5 the pairs decouple, and each one ends at (0.5, 0.25):
    x1 on its bound, x2 = x1^2 in the valley."""
    x0 = mp.Extended_Rosenbrock.startpoint(n)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,), bounds_hi=0.5,
                          gtol=1e-9, maxiter=5000)
    assert res.success, res.message
    expected = np.tile([0.5, 0.25], n // 2).reshape(x0.shape)
    np.testing.assert_allclose(res.x, expected, atol=1e-7)


def test_compliance_with_weighted_volume_constraint():
    n = 500
    c, a, volume, eps = compliance_data(n)
    res = l_bfgs_subspace(_compliance(c, eps), np.full(n, volume / a.sum()), bounds_lo=0.0,
                          bounds_hi=1.0, linear_constraint=LinearConstraint(a, volume),
                          gtol=1e-10, maxiter=5000)
    assert res.success, res.message
    expected = compliance_minimiser(c, a, volume, eps)
    assert 0 < np.count_nonzero(expected == 0) and 0 < np.count_nonzero(expected == 1)
    np.testing.assert_allclose(res.x, expected, atol=1e-8)
    assert abs(a @ res.x - volume) < 1e-9 * volume


# ----------------------------------------------------------------------------
# Contact problem: many active bounds, changing active set
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("p_mean", [0.05, 0.5])
def test_contact_with_mean_constraint_matches_constrained_cg(p_mean):
    n = 512
    fun_grad_p, _, _, _ = contact_problem(n)
    res = l_bfgs_subspace(fun_grad_p, np.full(n, p_mean), bounds_lo=0.0,
                          linear_constraint=LinearConstraint(np.ones(n), n * p_mean),
                          gtol=1e-11, maxiter=5000)
    assert res.success, res.message
    reference = contact_reference(p_mean, n)
    assert 0 < np.count_nonzero(res.x) < n  # a real partial-contact problem
    assert abs(res.x.mean() - p_mean) < 1e-12 * max(1, p_mean)
    np.testing.assert_allclose(res.x, reference, atol=1e-8 * reference.max())


def test_contact_bounds_only_matches_constrained_cg():
    n, p_mean = 512, 0.2
    _, _, fun_grad_u, h = contact_problem(n)
    h0 = h - h.min()
    res = l_bfgs_subspace(fun_grad_u, np.zeros(n), args=(p_mean,), bounds_lo=-h0,
                          gtol=1e-11, maxiter=5000)
    assert res.success, res.message
    in_contact = res.x <= -h0
    pressure = np.where(in_contact, res.jac, 0)  # gradient = K u + p_mean
    reference = contact_reference(p_mean, n)
    np.testing.assert_allclose(pressure, reference, atol=1e-7 * reference.max())


# ----------------------------------------------------------------------------
# Options and errors
# ----------------------------------------------------------------------------

def test_zero_mask_pins_entries():
    rng = np.random.default_rng(8)
    y = rng.normal(size=200)
    zero = rng.random(200) < 0.2
    res = l_bfgs_subspace(_weighted_quadratic(y, 1.0), np.ones(200), bounds_lo=-0.5,
                          zero_mask=zero, gtol=1e-12)
    assert res.success, res.message
    assert np.all(res.x[zero] == 0)
    np.testing.assert_allclose(res.x, np.where(zero, 0, np.maximum(y, -0.5)), atol=1e-12)


def test_zero_mask_with_equality_matches_projection():
    rng = np.random.default_rng(9)
    y = rng.normal(size=300)
    zero = rng.random(300) < 0.2
    constraint = LinearConstraint(rng.uniform(0.5, 1.5, 300), 30.0)
    res = l_bfgs_subspace(_weighted_quadratic(y, 1.0), np.full(300, 0.1), bounds_lo=0.0, bounds_hi=1.0,
                          zero_mask=zero, linear_constraint=constraint, gtol=1e-12, maxiter=2000)
    assert res.success, res.message
    assert np.all(res.x[zero] == 0)
    np.testing.assert_allclose(res.x, constraint.project(y, lo=0.0, hi=1.0, zero_mask=zero), atol=1e-10)


def test_ftol_convergence():
    """gtol disabled: the relative energy change stops the iteration."""
    y = np.random.default_rng(10).normal(size=64)
    res = l_bfgs_subspace(_weighted_quadratic(y, 1.0), np.zeros(64), bounds_lo=0.0, gtol=0, ftol=1e-8)
    assert res.success, res.message
    assert res.message == "CONVERGENCE: REL_REDUCTION_OF_F_<=_FTOL"
    np.testing.assert_allclose(res.x, np.maximum(y, 0), atol=1e-3)


def test_xtol_convergence():
    """gtol and ftol disabled: the step length stops the iteration."""
    x0 = mp.Extended_Rosenbrock.startpoint(10)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,), gtol=0, xtol=1e-8,
                          maxiter=5000)
    assert res.success, res.message
    assert res.message == "CONVERGENCE: NORM_OF_VARIABLE_STEP_<=_XTOL"
    np.testing.assert_allclose(res.x, mp.Extended_Rosenbrock.xmin(10), atol=1e-6)


def test_precond_exact_inverse_hessian():
    """With M = A^-1 the first step lands on the solution (clipped to the box),
    however ill-conditioned A is."""
    rng = np.random.default_rng(11)
    y = rng.normal(size=300)
    w = 10 ** rng.uniform(-3, 3, size=300)
    calls = []

    def precond(v):
        calls.append(v.shape)
        return v / w

    res = l_bfgs_subspace(_weighted_quadratic(y, w), np.zeros(300), bounds_lo=-0.5, bounds_hi=0.7,
                          gtol=1e-10, precond=precond)
    assert res.success, res.message
    assert res.nit <= 2 and calls and all(shape == (300,) for shape in calls)
    np.testing.assert_allclose(res.x, np.clip(y, -0.5, 0.7), atol=1e-12)


def test_precond_receives_caller_shape():
    y = np.linspace(-1, 1, 60).reshape(6, 10)
    shapes = []

    def precond(v):
        shapes.append(v.shape)
        return v

    res = l_bfgs_subspace(_weighted_quadratic(y, 1.0), np.zeros((6, 10)), bounds_lo=0.0, gtol=1e-12,
                          precond=precond)
    assert res.success, res.message
    assert shapes and set(shapes) == {(6, 10)}


@pytest.mark.parametrize("form", ["pressure", "bounds_only"])
def test_precond_contact(form):
    """The stiffness preconditions the pressure form, the compliance (plus a
    stiffness for the mean) the displacement form: same solution, fewer
    iterations."""
    n, p_mean = 512, 0.2
    fun_grad_p, _, fun_grad_u, h = contact_problem(n)
    apply_K, apply_G, k_min = contact_operators(n)
    reference = contact_reference(p_mean, n)
    results = []
    calls = [0]

    def counted(operator):
        def precond(v):
            calls[0] += 1
            return operator(v)
        return precond

    for precond in (None, counted(apply_K if form == "pressure" else lambda v: apply_G(v) + v.mean() / k_min)):
        if form == "pressure":
            res = l_bfgs_subspace(fun_grad_p, np.full(n, p_mean), bounds_lo=0.0,
                                  linear_constraint=LinearConstraint(np.ones(n), n * p_mean),
                                  gtol=1e-11, maxiter=5000, precond=precond)
            pressure = res.x
        else:
            h0 = h - h.min()
            res = l_bfgs_subspace(fun_grad_u, np.zeros(n), args=(p_mean,), bounds_lo=-h0,
                                  gtol=1e-11, maxiter=5000, precond=precond)
            pressure = np.where(res.x <= -h0, res.jac, 0)
        assert res.success, res.message
        np.testing.assert_allclose(pressure, reference, atol=1e-7 * reference.max())
        results.append(res)
    plain, preconditioned = results
    assert preconditioned.nit < plain.nit
    # Twice per iteration, once more for the tangent to the equality; not
    # rerun when released entries get blocked
    assert calls[0] <= (3 if form == "pressure" else 2) * (preconditioned.nit + 1)


@pytest.mark.parametrize("seed", range(8))
def test_precond_with_equality_keeps_its_scaling(seed):
    """Weights over four decades, a box, entries pinned to zero and a
    weighted equality, with the exact inverse Hessian as preconditioner. Made
    tangent to the equality in the Euclidean metric, the preconditioned
    direction loses its scaling and the iteration stalls for most of these
    seeds; in the metric of the preconditioner it takes a few iterations."""
    rng = np.random.default_rng(seed)
    n = 300
    y, w, a = rng.normal(size=n), 10 ** rng.uniform(-2, 2, size=n), rng.uniform(0.5, 1.5, size=n)
    zero = rng.random(n) < 0.2
    options = dict(bounds_lo=0.0, bounds_hi=1.0, zero_mask=zero, linear_constraint=LinearConstraint(a, 30.0),
                   gtol=1e-12)
    reference = l_bfgs_subspace(_weighted_quadratic(y, w), np.full(n, 0.1), maxiter=5000, **options)
    assert reference.success, reference.message
    res = l_bfgs_subspace(_weighted_quadratic(y, w), np.full(n, 0.1), maxiter=100, precond=lambda v: v / w,
                          **options)
    assert res.success, res.message
    assert res.nit <= 30
    np.testing.assert_allclose(res.x, reference.x, atol=1e-9)


def test_direction_recomputed_if_zeroing_spoils_descent(monkeypatch):
    """Entries blocked at both bounds under an equality: zeroing them and
    re-tangenting the direction does not descend here, so the direction is
    recomputed on the smaller free set. Rare (found by a random search), and
    not reliably reached through l_bfgs_subspace, hence the direct call."""
    a = np.array([1.0, 3.0, 1.0, 2.0, 3.0])
    x = np.array([0.5, 1.0, 0.5, 0.0, 1.0])
    grad = np.array([-1.0, 1.0, -2.0, -1.0, -3.0])
    lo, hi = np.zeros(5), np.ones(5)
    history = subspace_lbfgs._History(None, np)
    for s, y in (([-1.0, -2.0, -1.0, -2.0, 2.0], [-17.0, -10.0, -1.0, -22.0, 22.0]),
                 ([-1.0, -1.0, 1.0, 2.0, -1.0], [-18.0, -39.0, 39.0, 44.0, 10.0])):
        history.add(np.array(s), np.array(y), maxcor=10)
    free, r = subspace_lbfgs._free_set_and_residual(x, grad, lo, hi, a, 0.0, np)[:2]

    two_loops = []
    two_loop = subspace_lbfgs._two_loop_free
    monkeypatch.setattr(subspace_lbfgs, "_two_loop_free", lambda *args: two_loops.append(1) or two_loop(*args))
    d, moving, slope = subspace_lbfgs._search_direction(x, grad, free, r, lo, hi, a, history, np)

    assert len(two_loops) == 2  # the first direction and one recomputation
    assert slope < 0 and slope == pytest.approx(grad @ d)
    np.testing.assert_array_equal(moving, free & np.array([True, True, True, True, False]))
    assert np.all(d[~moving] == 0)
    assert not np.any(((x <= lo) & (d < 0)) | ((x >= hi) & (d > 0)))  # nothing leaves the box
    assert abs(a @ d) < 1e-14  # tangent to the equality


# ---------------------------------------------------------------------------
# Equality with no weighted unknown strictly inside the box
# ---------------------------------------------------------------------------

_LINEAR_COST = np.arange(1.0, 41.0)
_LINEAR_MINIMISER = np.where(np.arange(40) < 10, 1.0, 0.0)


def _linear(x):
    return float(_LINEAR_COST @ x), _LINEAR_COST.copy()


@pytest.mark.parametrize("start", ["inside", "minimiser", "worst vertex", "other vertex"])
def test_minimiser_without_an_unknown_inside_the_box(start):
    """min c.x with sum(x) = 10 in [0, 1]^40: the minimiser has every unknown
    on a bound. The multiplier of the equality is the weighted mean of the
    gradient over the unknowns inside the box; where there are none, the
    unknowns on the bounds define it. The minimiser is recognised as one
    (it was "NO DESCENT DIRECTION"), and any other vertex is left (it was
    reported as converged)."""
    x0 = {"inside": np.full(40, 0.25), "minimiser": _LINEAR_MINIMISER,
          "worst vertex": _LINEAR_MINIMISER[::-1], "other vertex": np.roll(_LINEAR_MINIMISER, 7)}[start]
    res = l_bfgs_subspace(_linear, x0.copy(), bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(np.ones(40), 10.0))
    assert res.success and "PROJECTED_GRADIENT" in res.message, res.message
    assert res.max_grad == 0.0
    np.testing.assert_allclose(res.x, _LINEAR_MINIMISER, atol=1e-12)
    if start == "minimiser":
        assert res.nit == 0 and res.nfev == 1


def test_vertex_start_of_a_quadratic_is_left():
    """0.5 |x - t|^2 with sum(x) = 2 in [0, 1]^4 from the vertex (1, 1, 0, 0):
    it was returned as converged, with f = 10 where the minimum is 8."""
    target = np.array([2.0, 2.0, 3.0, 3.0])
    res = l_bfgs_subspace(lambda x: (0.5 * float(np.sum((x - target) ** 2)), x - target),
                          np.array([1.0, 1.0, 0.0, 0.0]), bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(np.ones(4), 2.0))
    assert res.success, res.message
    np.testing.assert_allclose(res.x, [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    assert res.fun == pytest.approx(8.0)


@pytest.mark.parametrize("seed", range(5))
def test_random_binary_start_with_volume_constraint(seed):
    """A 0/1 start design under a volume constraint, with a gradient that is
    negative everywhere (compliance-like): the solver did not leave it."""
    n = 200
    c, weights, _, eps = compliance_data(n, seed=seed)
    x0 = (np.random.default_rng(seed).random(n) < 0.4).astype(float)
    target = float(weights @ x0)  # the start is feasible as it is
    res = l_bfgs_subspace(_compliance(c, eps), x0.copy(), bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(weights, target), gtol=1e-8, maxiter=2000)
    assert res.success and res.nit > 0, res.message
    np.testing.assert_allclose(res.x, compliance_minimiser(c, weights, target, eps), atol=1e-6)


def test_free_unknowns_without_weight_keep_their_direction():
    """Weights (1, 1, 0, 0) with the weighted unknowns on their upper bound:
    the direction of the others is tangent to the equality as it is. It was
    set to zero ("NO DESCENT DIRECTION")."""
    centre = np.array([0.5, 0.5, 0.3, 0.7])
    res = l_bfgs_subspace(lambda x: (0.5 * float(np.sum((x - centre) ** 2)), x - centre),
                          np.array([1.0, 1.0, 0.0, 0.0]), bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(np.array([1.0, 1.0, 0.0, 0.0]), 2.0))
    assert res.success, res.message
    np.testing.assert_allclose(res.x, [1.0, 1.0, 0.3, 0.7], atol=1e-6)


def test_callback_can_stop_with_a_numpy_boolean():
    """A comparison of NumPy scalars is not the object True."""
    calls = []
    x0 = mp.Extended_Rosenbrock.startpoint(10)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,),
                          callback=lambda x: calls.append(1) or np.float64(len(calls)) >= 2)
    assert res.message == "STOPPED BY CALLBACK" and res.nit == 2


def test_callback_stop_reports_max_grad_of_the_returned_point():
    y = np.linspace(-1.0, 2.0, 50)
    w = np.logspace(0, 2, 50)
    res = l_bfgs_subspace(_weighted_quadratic(y, w), np.full(50, 0.5), bounds_lo=0.0, bounds_hi=1.0,
                          callback=lambda x: True)
    gradient = w * (res.x - y)
    pinned = ((res.x <= 0.0) & (gradient >= 0)) | ((res.x >= 1.0) & (gradient <= 0))
    assert res.nit == 1 and res.max_grad == pytest.approx(np.abs(gradient[~pinned]).max())


def test_maxiter_reported_as_failure():
    x0 = mp.Extended_Rosenbrock.startpoint(10)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,), gtol=1e-12, maxiter=3)
    assert not res.success
    assert res.nit == 3 and res.message == "NO CONVERGENCE: MAXITERATIONS REACHED"


def test_callback_can_stop():
    calls = []

    def callback(x):
        calls.append(x.copy())
        return len(calls) == 2

    x0 = mp.Extended_Rosenbrock.startpoint(10)
    res = l_bfgs_subspace(mp.Extended_Rosenbrock.f_grad, x0, args=(2,), callback=callback)
    assert res.success and res.message == "STOPPED BY CALLBACK"
    assert res.nit == 2 and len(calls) == 2
    np.testing.assert_array_equal(res.x, calls[-1])


def test_disp_prints_one_line_per_iteration(capsys):
    res = l_bfgs_subspace(_weighted_quadratic(np.ones(8), 1.0), np.zeros(8), gtol=1e-12, disp=True)
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].split()[:3] == ["iter", "f", "|r|inf_free"]
    assert len(lines) == res.nit + 2  # header and iterations 0 .. nit


@pytest.mark.parametrize("inadmissible", [np.inf, np.nan])
def test_inadmissible_trial_point_rejected(inadmissible):
    # Minimise -sum(x) for x >= 0; points with x > 1 are inadmissible and the
    # objective says so with a non-finite energy and a zero gradient
    def fun(x):
        if np.any(x > 1.0):
            return inadmissible, np.zeros_like(x)
        return -float(np.sum(x)), -np.ones_like(x)

    res = l_bfgs_subspace(fun, np.full(4, 0.5), bounds_lo=0.0, gtol=1e-8, maxiter=50)
    assert not res.success and res.message == "LINE SEARCH FAILED"
    assert res.fun == -4.0
    np.testing.assert_array_equal(res.x, np.ones(4))


def test_non_finite_initial_energy_rejected():
    with pytest.raises(ValueError, match="initial guess"):
        l_bfgs_subspace(lambda x: (np.inf, np.zeros_like(x)), np.zeros(3))


def test_comm_and_pnp_are_exclusive():
    with pytest.raises(ValueError):
        l_bfgs_subspace(lambda x: (0.0, x), np.zeros(3), comm=object(), pnp=np)


def test_constraint_of_wrong_length_rejected():
    with pytest.raises(ValueError):
        l_bfgs_subspace(_weighted_quadratic(np.zeros(4), 1.0), np.zeros(4),
                        linear_constraint=LinearConstraint(np.ones(5), 1.0))


# ----------------------------------------------------------------------------
# MPI
# ----------------------------------------------------------------------------

def _distribute(global_arr, comm):
    """This rank's slice of a global array (contiguous blocks)."""
    return np.array_split(global_arr, comm.Get_size())[comm.Get_rank()]


def _gathered(fun_grad_global, comm, n):
    """
    A distributed objective from a serial one: gathers ``x`` on every rank,
    evaluates the global energy and gradient, and returns this rank's slice of
    the gradient. Tests any serial problem (FFT, Rosenbrock, ...) under MPI.
    """
    counts = [len(block) for block in np.array_split(np.arange(n), comm.Get_size())]

    def fun_grad(x_local, *args):
        x_global = np.empty(n)
        comm.Allgatherv(np.ascontiguousarray(x_local, dtype=float), [x_global, counts])
        phi, grad = fun_grad_global(x_global, *args)
        return phi, _distribute(grad, comm)

    return fun_grad


@pytest.mark.parametrize("bounded", [False, True])
def test_mpi_rosenbrock(comm, bounded):
    n = 40
    objective = MPI_Objective_Interface(mp.Extended_Rosenbrock, nb_domain_grid_pts=n, comm=comm)
    x0 = objective.startpoint()
    res = l_bfgs_subspace(objective.f_grad, x0, args=(2,), bounds_hi=0.5 if bounded else None,
                          comm=comm, gtol=1e-9, maxiter=5000)
    parallel_assert(comm, res.success, res.message)
    if bounded:
        expected = np.tile([0.5, 0.25], n // 2).reshape(-1, 1)[objective.subdomain_slices]
    else:
        expected = objective.xmin()
    assert_all_allclose(comm, res.x, expected, atol=1e-7)


def test_mpi_compliance_with_weighted_volume_constraint(comm):
    pnp = Reduction(comm)
    n = 500
    c, a, volume, eps = compliance_data(n)
    c_local, a_local = _distribute(c, comm), _distribute(a, comm)
    res = l_bfgs_subspace(_compliance(c_local, eps, pnp), np.full(len(c_local), volume / a.sum()),
                          bounds_lo=0.0, bounds_hi=1.0,
                          linear_constraint=LinearConstraint(a_local, volume, pnp=pnp),
                          comm=comm, gtol=1e-10, maxiter=5000)
    parallel_assert(comm, res.success, res.message)
    expected = _distribute(compliance_minimiser(c, a, volume, eps), comm)
    assert_all_allclose(comm, res.x, expected, atol=1e-8)


def test_mpi_contact_with_mean_constraint(comm):
    pnp = Reduction(comm)
    n, p_mean = 512, 0.2
    fun_grad_p, _, _, _ = contact_problem(n)
    n_local = len(_distribute(np.zeros(n), comm))
    res = l_bfgs_subspace(_gathered(fun_grad_p, comm, n), np.full(n_local, p_mean), bounds_lo=0.0,
                          linear_constraint=LinearConstraint(np.ones(n_local), n * p_mean, pnp=pnp),
                          comm=comm, gtol=1e-11, maxiter=5000)
    parallel_assert(comm, res.success, res.message)
    reference = contact_reference(p_mean, n)
    assert_all_allclose(comm, res.x, _distribute(reference, comm), atol=1e-8 * reference.max())


def test_mpi_contact_bounds_only(comm):
    n, p_mean = 512, 0.2
    _, _, fun_grad_u, h = contact_problem(n)
    h0 = _distribute(h - h.min(), comm)
    res = l_bfgs_subspace(_gathered(fun_grad_u, comm, n), np.zeros(len(h0)), args=(p_mean,),
                          bounds_lo=-h0, comm=comm, gtol=1e-11, maxiter=5000)
    parallel_assert(comm, res.success, res.message)
    pressure = np.where(res.x <= -h0, res.jac, 0)
    reference = contact_reference(p_mean, n)
    assert_all_allclose(comm, pressure, _distribute(reference, comm), atol=1e-7 * reference.max())


def test_mpi_zero_mask_and_precond(comm):
    """Distributed weighted quadratic with a box, entries pinned to zero, a
    weighted equality and the exact (diagonal) inverse Hessian as
    preconditioner: the Euclidean projection in the metric of the weights."""
    pnp = Reduction(comm)
    n = 300
    rng = np.random.default_rng(12)
    y, w, a = rng.normal(size=n), 10 ** rng.uniform(-2, 2, size=n), rng.uniform(0.5, 1.5, size=n)
    zero = rng.random(n) < 0.2
    serial = l_bfgs_subspace(_weighted_quadratic(y, w), np.full(n, 0.1), bounds_lo=0.0, bounds_hi=1.0,
                             zero_mask=zero, linear_constraint=LinearConstraint(a, 30.0),
                             gtol=1e-12, maxiter=5000)
    assert serial.success, serial.message

    y_l, w_l, a_l, zero_l = (_distribute(v, comm) for v in (y, w, a, zero))

    def fun_grad(x):
        diff = x - y_l
        return 0.5 * float(pnp.sum(w_l * diff * diff)), w_l * diff

    res = l_bfgs_subspace(fun_grad, np.full(len(y_l), 0.1), bounds_lo=0.0, bounds_hi=1.0,
                          zero_mask=zero_l, linear_constraint=LinearConstraint(a_l, 30.0, pnp=pnp),
                          comm=comm, gtol=1e-12, maxiter=5000, precond=lambda v: v / w_l)
    parallel_assert(comm, res.success, res.message)
    parallel_assert(comm, np.all(res.x[zero_l] == 0))
    assert_all_allclose(comm, res.x, _distribute(serial.x, comm), atol=1e-9)


def test_mpi_constraint_on_other_ranks_rejected(comm):
    """A constraint that reduces over a single rank enforces <a, x> = V per
    rank, not globally: the solver refuses it when it runs on several ranks."""
    if comm.Get_size() == 1:
        pytest.skip("needs more than one rank")
    with pytest.raises(ValueError):
        l_bfgs_subspace(_weighted_quadratic(np.zeros(4), 1.0), np.zeros(4), bounds_lo=0.0,
                        linear_constraint=LinearConstraint(np.ones(4), 1.0), comm=comm)
