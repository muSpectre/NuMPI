#
# Copyright 2026 Lars Pastewka
#
# ### MIT license
#

import numpy as np
import pytest

from NuMPI.Optimization import l_bfgs_subspace, tr_newton_bounded
from NuMPI.Testing.Assertions import assert_all_allclose, parallel_assert
from NuMPI.Tools import Reduction

# ----------------------------------------------------------------------------
# Analytic ground truths.
#
# Convex quadratic 0.5 sum(w_i (x_i - y_i)^2) on a box: minimiser is
# clip(y, lo, hi), and hessp is the diagonal map v -> w*v.
#
# Indefinite diagonal quadratic 0.5 sum(d_i x_i^2) - g_i x_i on [-1, 1]:
# for d_i > 0 the minimiser is clip(g_i/d_i, -1, 1); for d_i < 0 the
# one-dimensional problem is concave, so the minimiser sits at the box
# endpoint sign(g_i) (f(1) - f(-1) = -2 g_i). This exercises the Steihaug
# negative-curvature exit and the free-set handling together.
# ----------------------------------------------------------------------------


def _quad(y, w=1.0):
    def fun_grad(x):
        d = x - y
        return 0.5 * float(np.sum(w * d * d)), w * d

    def hessp(x, v):
        return w * v

    return fun_grad, hessp


def _indefinite(diag, g):
    def fun_grad(x):
        return float(np.sum(0.5 * diag * x * x - g * x)), diag * x - g

    def hessp(x, v):
        return diag * v

    return fun_grad, hessp


def _indefinite_minimiser(diag, g):
    x = np.where(diag > 0, np.clip(g / np.where(diag > 0, diag, 1.0), -1, 1),
                 np.sign(g))
    # d_i < 0 and g_i == 0: both endpoints tie; pick +1 (any is optimal).
    x = np.where((diag < 0) & (g == 0), 1.0, x)
    return x


def _flat_quadratic(lam):
    """Very flat convex quadratic 0.5 lam |x|^2, paired with a *zero* Hessian
    model.

    The zero model has no curvature for Steihaug to work against, so every
    subproblem exits through the negative-curvature branch with a step that
    runs all the way to the trust-region boundary -- however small the
    gradient. Pinning delta at delta_max then keeps every accepted step
    boundary-limited for the whole run.
    """
    def fun_grad(x):
        return 0.5 * lam * float(x @ x), lam * x

    def hessp(x, v):
        return np.zeros_like(v)

    return fun_grad, hessp


def test_unbounded_quadratic():
    """Convex quadratic without bounds: exact Newton model, so the first
    interior Steihaug solve is the Newton step and convergence is immediate."""
    rng = np.random.default_rng(0)
    N = 64
    y = rng.normal(size=N)
    fun_grad, hessp = _quad(y)

    res = tr_newton_bounded(fun_grad, np.zeros(N), hessp, jac=True,
                            gtol=1e-10, delta_max=10.0)

    assert res.success, res.message
    np.testing.assert_allclose(res.x, y, atol=1e-8)
    # Quadratic + exact Hessian: a handful of outer iterations at most (the
    # radius may need to grow from delta0 first).
    assert res.nit <= 10


def _ill_conditioned_quadratic(scale, N=64):
    """``scale * 0.5 sum(w_i (x_i - y_i)^2)`` with spread curvatures, so the
    Steihaug CG needs several iterations and its tolerance matters."""
    rng = np.random.default_rng(3)
    w = np.logspace(0, 3, N)
    y = rng.normal(size=N)
    hessps = []

    def fun_grad(x):
        d = x - y
        return scale * 0.5 * float(np.sum(w * d * d)), scale * w * d

    def hessp(x, v, tol=None):
        hessps.append(tol)
        return scale * w * v

    return fun_grad, hessp, hessps, y


def test_forcing_does_not_depend_on_objective_units():
    """Scaling the objective (and so gradient and Hessian) by a constant must
    not change the iterates: the default Steihaug tolerance is relative to
    the first projected gradient. On ||g|| itself, a 1e-6 scale demanded a
    near-exact subproblem from the first iteration and took more products.
    The scale is a power of two, so that the scaled arithmetic is exact."""
    results = []
    for scale in (1.0, 2.0**-20):
        fun_grad, hessp, hessps, y = _ill_conditioned_quadratic(scale)
        res = tr_newton_bounded(fun_grad, np.zeros_like(y), hessp, jac=True,
                                gtol=1e-8 * scale, delta_max=100.0)
        assert res.success, res.message
        np.testing.assert_allclose(res.x, y, atol=1e-6)
        results.append((res.nit, res.nb_hessp, res.x))
    (nit_a, nh_a, x_a), (nit_b, nh_b, x_b) = results
    assert (nit_a, nh_a) == (nit_b, nh_b)
    np.testing.assert_allclose(x_a, x_b, rtol=1e-10, atol=1e-12)


def test_hessp_tol_passes_the_steihaug_tolerance():
    fun_grad, hessp, hessps, y = _ill_conditioned_quadratic(1.0)
    res = tr_newton_bounded(fun_grad, np.zeros_like(y), hessp, jac=True,
                            gtol=1e-8, delta_max=100.0, hessp_tol=True)
    assert res.success, res.message
    assert len(hessps) == res.nb_hessp
    # The first subproblem is solved to 0.5, then the forcing tightens
    assert hessps[0] == 0.5
    assert all(0.0 <= t <= 0.5 for t in hessps)
    assert min(hessps) < 0.5
    # Without the option, hessp is called without a tolerance
    fun_grad, hessp, hessps, y = _ill_conditioned_quadratic(1.0)
    tr_newton_bounded(fun_grad, np.zeros_like(y), hessp, jac=True,
                      gtol=1e-8, delta_max=100.0)
    assert set(hessps) == {None}


def test_box_matches_clip():
    """Box-constrained ill-conditioned quadratic: minimiser is clip(y)."""
    rng = np.random.default_rng(1)
    N = 128
    y = rng.normal(size=N) * 0.6 + 0.3
    w = np.exp(rng.uniform(0, 6, size=N))  # condition number ~ e^6
    lo, hi = 0.0, 1.0
    fun_grad, hessp = _quad(y, w)

    res = tr_newton_bounded(fun_grad, np.full(N, 0.5), hessp, jac=True,
                            bounds_lo=lo, bounds_hi=hi, gtol=1e-10)

    assert res.success, res.message
    np.testing.assert_allclose(res.x, np.clip(y, lo, hi), atol=1e-8)
    assert res.x.min() >= lo - 1e-12
    assert res.x.max() <= hi + 1e-12


def test_negative_curvature():
    """Indefinite quadratic on [-1, 1]: concave directions must be driven to
    the box boundary through the Steihaug negative-curvature exit."""
    rng = np.random.default_rng(2)
    N = 96
    diag = rng.uniform(-1.0, 2.0, size=N)
    diag[np.abs(diag) < 0.1] = 0.5  # keep away from singular
    g = rng.normal(size=N)
    fun_grad, hessp = _indefinite(diag, g)

    res = tr_newton_bounded(fun_grad, np.zeros(N), hessp, jac=True,
                            bounds_lo=-1.0, bounds_hi=1.0, gtol=1e-8,
                            maxiter=500)

    assert res.success, res.message
    np.testing.assert_allclose(res.x, _indefinite_minimiser(diag, g),
                               atol=1e-6)


def test_agrees_with_lbfgs():
    """Same box quadratic through both bounded optimizers -> same minimiser
    (they share feasible set and convergence measure). The quadratic is
    ill-conditioned, so L-BFGS gets a tolerance it can actually meet; the
    Newton model lets the trust region converge much tighter."""
    rng = np.random.default_rng(3)
    N = 64
    y = rng.normal(size=N) * 0.7
    w = np.exp(rng.uniform(0, 2, size=N))
    fun_grad, hessp = _quad(y, w)
    x_true = np.clip(y, -0.5, 0.5)

    res_tr = tr_newton_bounded(fun_grad, np.zeros(N), hessp, jac=True,
                               bounds_lo=-0.5, bounds_hi=0.5, gtol=1e-10)
    res_lb = l_bfgs_subspace(fun_grad, np.zeros(N), jac=True,
                             bounds_lo=-0.5, bounds_hi=0.5, gtol=1e-5)

    assert res_tr.success, res_tr.message
    assert res_lb.success, res_lb.message
    np.testing.assert_allclose(res_tr.x, x_true, atol=1e-8)
    np.testing.assert_allclose(res_lb.x, x_true, atol=1e-4)
    np.testing.assert_allclose(res_tr.x, res_lb.x, atol=1e-4)


def test_zero_mask():
    """Pinned indices stay exactly zero."""
    rng = np.random.default_rng(4)
    N = 64
    y = rng.normal(size=N)
    mask = np.zeros(N, dtype=bool)
    mask[::3] = True
    fun_grad, hessp = _quad(y)

    res = tr_newton_bounded(fun_grad, np.zeros(N), hessp, jac=True,
                            zero_mask=mask, gtol=1e-10, delta_max=10.0)

    assert res.success, res.message
    np.testing.assert_allclose(res.x[mask], 0.0, atol=0.0)
    np.testing.assert_allclose(res.x[~mask], y[~mask], atol=1e-8)


def test_nd_x0():
    """n-D x0 round-trips: iterate/gradient keep the caller's shape."""
    rng = np.random.default_rng(5)
    shape = (8, 8)
    y = rng.normal(size=shape)
    fun_grad, hessp = _quad(y)

    res = tr_newton_bounded(fun_grad, np.zeros(shape), hessp, jac=True,
                            gtol=1e-10, delta_max=10.0)

    assert res.success, res.message
    assert res.x.shape == shape
    assert res.jac.shape == shape
    np.testing.assert_allclose(res.x, y, atol=1e-8)


def test_accuracy_hooks_rescue_noisy_objective():
    """Synthetic 'truncated inner solve': the objective carries a
    deterministic O(noise_amp) perturbation, `fun_error` reports the bound
    and `request_accuracy` tightens it. The hooks must (a) be exercised and
    (b) let the run converge to the true minimiser despite an initial noise
    level far above gtol."""
    rng = np.random.default_rng(6)
    N = 64
    y = rng.normal(size=N) * 0.4
    w = np.exp(rng.uniform(0, 2, size=N))

    state = {"amp": 1e-1, "requests": 0}

    def fun_grad(x):
        d = x - y
        f = 0.5 * float(np.sum(w * d * d))
        # Deterministic pseudo-noise, O(amp) in f and in the gradient --
        # mimics the error of a truncated state solve.
        f_noise = state["amp"] * np.sin(1e3 * float(np.sum(x)))
        g_noise = state["amp"] * np.sin(1e3 * x + 1.0)
        return f + f_noise, w * d + g_noise

    def hessp(x, v):
        return w * v

    def fun_error():
        return state["amp"]

    def request_accuracy(target):
        state["requests"] += 1
        state["amp"] = min(state["amp"], 0.5 * target)

    res = tr_newton_bounded(
        fun_grad, np.zeros(N), hessp, jac=True,
        bounds_lo=-1.0, bounds_hi=1.0, gtol=1e-6, maxiter=500,
        fun_error=fun_error, request_accuracy=request_accuracy,
    )

    assert state["requests"] > 0  # the control loop actually fired
    assert res.success, res.message
    x_true = np.clip(y, -1.0, 1.0)
    np.testing.assert_allclose(res.x, x_true, atol=1e-4)


def test_accuracy_hooks_stop_retrying_at_floor():
    """A caller that cannot improve its accuracy (e.g. the attainable
    residual of a single-precision solve) must not be asked over and over:
    after one fruitless request per iteration the driver proceeds with the
    best available accuracy instead of burning max_accuracy_retries
    re-evaluation rounds."""
    rng = np.random.default_rng(8)
    N = 32
    y = rng.normal(size=N) * 0.3

    state = {"requests": 0, "evals": 0}
    floor = 1e-3  # irreducible noise level

    def fun_grad(x):
        state["evals"] += 1
        d = x - y
        f = 0.5 * float(np.sum(d * d))
        return f + floor * np.sin(1e3 * float(np.sum(x))), d

    def hessp(x, v):
        return v

    def fun_error():
        return floor  # never improves

    def request_accuracy(target):
        state["requests"] += 1  # honoured but futile

    res = tr_newton_bounded(
        fun_grad, np.zeros(N), hessp, jac=True, gtol=1e-6, maxiter=50,
        delta_max=10.0,
        fun_error=fun_error, request_accuracy=request_accuracy,
    )

    # At most one futile request per outer iteration (the stagnation break),
    # not max_accuracy_retries of them.
    assert state["requests"] <= res.nit + 1
    # And the run terminates (converged or not) rather than looping.
    assert res.nit <= 50


def test_callback_and_histories():
    """Callback fires per accepted iterate; diagnostics are recorded."""
    rng = np.random.default_rng(7)
    N = 32
    y = rng.normal(size=N)
    fun_grad, hessp = _quad(y)

    iterates = []
    res = tr_newton_bounded(fun_grad, np.zeros(N), hessp, jac=True,
                            gtol=1e-10, delta_max=10.0,
                            callback=lambda x: iterates.append(x.copy()))

    assert res.success
    assert len(iterates) >= 1
    assert len(res.delta_history) == len(res.rho_history)
    assert res.nb_hessp > 0


@pytest.mark.parametrize("stop", [True, np.True_])
def test_callback_can_stop(stop):
    """Returning True, also as a NumPy boolean, stops the run; max_grad is
    that of the returned point."""
    rng = np.random.default_rng(2)
    y, w = rng.normal(size=60), 10.0 ** rng.uniform(-2, 0, 60)
    fun_grad, hessp = _quad(y, w)
    calls = []

    def callback(x):
        calls.append(x.copy())
        return stop if len(calls) == 2 else None

    res = tr_newton_bounded(fun_grad, np.zeros(60), hessp, bounds_lo=-0.5, bounds_hi=0.5,
                            delta0=1e-2, gtol=1e-12, callback=callback)
    assert res.success and res.message == "STOPPED BY CALLBACK"
    assert len(calls) == 2
    np.testing.assert_array_equal(res.x, calls[-1])
    gradient = w * (res.x - y)
    pinned = ((res.x <= -0.5) & (gradient >= 0)) | ((res.x >= 0.5) & (gradient <= 0))
    assert res.max_grad == pytest.approx(np.abs(gradient[~pinned]).max())


def test_step_inside_the_box_costs_no_hessian_product():
    """Without bounds no step is clipped, so with one product per subproblem
    there is one product per iteration. (x + s) - x is not s in floating
    point, so comparing the steps took every trial point for a clipped one
    and spent a second product on it."""
    rng = np.random.default_rng(3)
    y, w = rng.normal(size=80), 10.0 ** rng.uniform(-3, 0, 80)
    fun_grad, hessp = _quad(y, w)
    res = tr_newton_bounded(fun_grad, np.zeros(80), hessp, gtol=1e-14, inner_maxiter=1, maxiter=25)
    assert res.nit == 25
    assert res.nb_hessp == len(res.delta_history) == 25


@pytest.mark.parametrize("when", ["always", "once"])
def test_non_finite_hessian_product_ends_the_run(when):
    """NaN from hessp: no test of the subproblem is true for it, which ran
    it to its last iteration, on every outer iteration."""
    fun_grad, _ = _quad(np.full(50, 0.2))
    calls = []

    def hessp(x, v):
        calls.append(None)
        return np.full_like(v, np.nan) if when == "always" or len(calls) == 1 else v

    res = tr_newton_bounded(fun_grad, np.full(50, 0.5), hessp, bounds_lo=0.0, bounds_hi=1.0, maxiter=7)
    assert not res.success and "Hessian-vector product is not finite" in res.message
    assert len(calls) == 1 and res.nb_hessp == 1
    assert np.all(np.isfinite(res.x))


def test_non_finite_gradient_ends_the_run():
    calls = []

    def hessp(x, v):
        calls.append(None)
        return v

    res = tr_newton_bounded(lambda x: (1.0, np.full_like(x, np.nan)), np.full(20, 0.5), hessp,
                            bounds_lo=0.0, bounds_hi=1.0)
    assert not res.success and "projected gradient is not finite" in res.message
    assert not calls


def test_non_finite_initial_energy_rejected():
    fun_grad, hessp = _quad(np.zeros(5))
    with pytest.raises(ValueError, match="must be finite"):
        tr_newton_bounded(lambda x: (np.inf, x), np.ones(5), hessp)


@pytest.mark.parametrize("inadmissible", [np.inf, np.nan, -np.inf])
def test_inadmissible_trial_point_rejected(inadmissible):
    """An objective that is not finite outside |x| < 1.5: such trial points
    are rejected and the radius shrinks, also for nan and -inf."""
    y = np.full(10, 1.2)

    def fun_grad(x):
        if np.any(np.abs(x) >= 1.5):
            return inadmissible, np.zeros_like(x)
        return 0.5 * float(np.sum((x - y) ** 2)), x - y

    res = tr_newton_bounded(fun_grad, np.zeros(10), lambda x, v: 0.01 * v, delta0=10.0, gtol=1e-8,
                            maxiter=500)
    assert res.success, res.message
    np.testing.assert_allclose(res.x, y, atol=1e-6)


def test_unknowns_as_small_as_round_off_are_not_on_the_bound():
    """An unknown is on a bound where it equals it. Within an absolute
    distance of 1e-12, a problem in units that make its unknowns that small
    was converged wherever it started."""
    fun_grad = (lambda x: (0.5e24 * float(np.sum((x - 3e-13) ** 2)), 1e24 * (x - 3e-13)))
    res = tr_newton_bounded(fun_grad, np.full(4, 1e-12), lambda x, v: 1e24 * v, bounds_lo=0.0,
                            bounds_hi=1.0, delta0=1e-12, gtol=1e-3)
    assert res.success and res.nit > 0, res.message
    np.testing.assert_allclose(res.x, 3e-13, rtol=1e-9)


def test_stationary_start_with_zero_tolerance():
    """max_grad == gtol == 0 is convergence."""
    fun_grad, hessp = _quad(np.full(10, 0.2))
    res = tr_newton_bounded(fun_grad, np.full(10, 0.2), hessp, gtol=0.0)
    assert res.success and res.nit == 0


def test_converges_when_steps_stay_boundary_limited():
    """A run whose every step is trust-region-limited must still stop on the
    gradient tolerance.

    Guards the unconditional convergence test. Gating it on the previous step
    having been interior -- on the grounds that a boundary-limited step means
    the model "wanted to go further" -- fails here: with ~zero curvature along
    the gradient every step ends on the boundary no matter how small the
    gradient is, so such a condition can never be discharged. A run that
    cannot stop burns its whole iteration budget and returns nit == maxiter
    with an answer that depends on maxiter, which the assertions below rule
    out.
    """
    N, lam, delta_max, x_start = 8, 1e-6, 0.1, 2.0
    fun_grad, hessp = _flat_quadratic(lam)
    # |g|inf = lam * x crosses gtol at x = 1.2, while the minimiser (x = 0) is
    # still eight boundary-limited steps away -- so a run that fails to notice
    # convergence has plenty of budget left to burn.
    gtol = 1.25e-6
    budgets = (20, 60, 200)

    runs = [
        tr_newton_bounded(fun_grad, np.full(N, x_start), hessp, jac=True,
                          bounds_lo=-10.0, bounds_hi=10.0, gtol=gtol,
                          maxiter=maxiter, delta0=delta_max,
                          delta_max=delta_max)
        for maxiter in budgets
    ]

    for res, maxiter in zip(runs, budgets):
        assert res.success, res.message
        assert float(np.max(np.abs(res.jac))) < gtol
        # Stop when converged, not when the budget runs out.
        assert res.nit < maxiter, (
            f"maxiter={maxiter}: ran the full budget (nit={res.nit}) although "
            f"|g|inf={float(np.max(np.abs(res.jac))):.3e} < gtol={gtol:.3e}"
        )
        # Every accepted step moved exactly one trust-region radius, i.e. the
        # run really did stay boundary-limited throughout (without this the
        # test could silently stop exercising the path it is guarding).
        np.testing.assert_allclose(res.x, x_start - res.nit * delta_max,
                                   atol=1e-12)
        np.testing.assert_allclose(res.delta_history, delta_max, atol=1e-12)

    # The result must not depend on the iteration budget.
    for res in runs[1:]:
        assert res.nit == runs[0].nit
        np.testing.assert_array_equal(res.x, runs[0].x)


# ----------------------------------------------------------------------------
# MPI-aware tests: per-rank slices, globally reduced scalar f.
# ----------------------------------------------------------------------------


def _distribute(global_arr, comm):
    size = comm.Get_size()
    rank = comm.Get_rank()
    return np.array_split(global_arr, size)[rank]


def test_mpi_box(comm):
    """Distributed box-constrained quadratic; oracle is the local slice of
    clip(y, lo, hi)."""
    pnp = Reduction(comm)
    N_global = 256
    rng = np.random.default_rng(0)
    y_global = rng.normal(size=N_global) * 0.6 + 0.3
    w_global = np.exp(rng.uniform(0, 4, size=N_global))
    lo, hi = 0.0, 1.0

    y = _distribute(y_global, comm)
    w = _distribute(w_global, comm)

    def fun_grad(x):
        d = x - y
        return pnp.sum(0.5 * w * d * d).item(), w * d

    def hessp(x, v):
        return w * v

    res = tr_newton_bounded(fun_grad, np.full_like(y, 0.5), hessp, jac=True,
                            bounds_lo=lo, bounds_hi=hi, comm=comm,
                            gtol=1e-10)

    parallel_assert(comm, res.success, res.message)
    assert_all_allclose(comm, res.x, np.clip(y, lo, hi), atol=1e-8)


def test_mpi_negative_curvature(comm):
    """Distributed indefinite quadratic on [-1, 1]."""
    pnp = Reduction(comm)
    N_global = 192
    rng = np.random.default_rng(1)
    diag_global = rng.uniform(-1.0, 2.0, size=N_global)
    diag_global[np.abs(diag_global) < 0.1] = 0.5
    g_global = rng.normal(size=N_global)

    diag = _distribute(diag_global, comm)
    g = _distribute(g_global, comm)

    def fun_grad(x):
        return pnp.sum(0.5 * diag * x * x - g * x).item(), diag * x - g

    def hessp(x, v):
        return diag * v

    res = tr_newton_bounded(fun_grad, np.zeros_like(g), hessp, jac=True,
                            bounds_lo=-1.0, bounds_hi=1.0, comm=comm,
                            gtol=1e-8, maxiter=500)

    parallel_assert(comm, res.success, res.message)
    assert_all_allclose(comm, res.x, _indefinite_minimiser(diag, g),
                        atol=1e-6)
