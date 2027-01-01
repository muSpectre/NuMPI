#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""
Bound-constrained L-BFGS that works in the free subspace.

Problem::

    min f(x)   subject to   lo <= x <= hi   and, optionally,   <a, x> = target

Written for problems where many unknowns sit on a bound at the solution and
that set (the *active set*) keeps changing while the solver iterates. The
typical example is contact mechanics: the contact pressure is zero away from
contact, the gap is zero inside it, and contact patches appear, grow and
merge during the iteration.

``l_bfgs_bounded`` and ``l_bfgs_projected`` compute the L-BFGS direction for
all unknowns, clip the trial point to the feasible set, and test the Armijo
condition against the decrease predicted for the *unclipped* step. With
hundreds of unknowns clipped, the step taken is not the step predicted, so the
line search keeps halving; and their curvature pairs are differences of masked
gradients, which jump whenever an unknown changes status. On such problems
they stall. This solver differs in five points:

1. **Direction in the free subspace.** An unknown that sits on a bound with
   the projected gradient pushing it into that bound is *pinned*: its
   component of the search direction is exactly zero, and the two-loop
   recursion only sees the free components of the gradient and of the stored
   pairs. A released unknown (on a bound, but free) whose direction points
   back out of the box is pinned as well: its component is set to zero,
   without rerunning the recursion.
2. **Curvature pairs from the raw gradient.** ``y = grad_new - grad_old`` is
   the plain gradient difference (``y = A s`` exactly for a quadratic). It is
   restricted to the free unknowns only when it is used.
3. **Armijo test on the step actually taken.** The trial point is projected
   onto the feasible set, and the predicted decrease is
   ``<grad, x_try - x>`` for the projected step, not ``alpha <grad, d>``.
   With an equality constraint the slope uses the tangential part of the
   gradient, ``grad - mu a``, which is free of the projection's tolerance.
4. **Pinned unknowns stay put.** The projection that restores the equality
   after a step only moves the unknowns the step moves. Shifting the pinned
   ones as well would pull them off their bounds, and the next iteration
   would push them back: a cycle that otherwise appears as soon as unknowns
   sit on both a lower and an upper bound.
5. **Armijo test that survives roundoff.** Close to the solution the energy
   decrease falls below the floating-point resolution of the energy. Then the
   gradient-based (approximate) Armijo condition of Hager & Zhang is used,
   which is exact for quadratics.

Stopping the step at the first bound it reaches (a feasible-direction method)
is not a good alternative to point 3: it adds at most one unknown to the
active set per iteration, and a contact problem needs hundreds of them.

The optional linear equality is handled as in the Polonsky-Keer constrained
CG: its multiplier is the ``a``-weighted mean of the gradient over the free
unknowns, and the search direction is made tangent to the constraint within
the free subspace; with a preconditioner ``M``, in the metric of ``P M P``
(the projection of a constraint preconditioner), since a Euclidean projection
undoes the scaling of a preconditioner that varies along the constraint. The
projection onto the feasible set is ``LinearConstraint.project``.

Convergence is measured by the infinity norm of the projected gradient over
the free unknowns (the "free KKT residual"), the same measure as
``l_bfgs_bounded``; ``ftol`` and ``xtol`` add the relative energy change and
the step length as optional stopping criteria. ``zero_mask`` pins unknowns to
zero, and ``precond`` replaces the identity as the initial inverse Hessian of
the two-loop recursion, both as in ``l_bfgs_bounded``.

MPI: ``x``, the gradient, the bounds and ``linear_constraint.a`` are local
slices; scalars (energy, tolerances, multipliers) are global; every reduction
goes through ``pnp``.

Arrays: the iteration runs in the array namespace and on the device of ``x0``
(NumPy, CuPy, ...). The iterate, the gradient, the bounds, the masks and the
curvature pairs stay there, ``fun`` gets and returns such arrays, and only
reduced scalars reach the host.

References
----------
W. W. Hager and H. Zhang, SIAM J. Optim. 16, 170 (2005): approximate Wolfe
conditions.
I. A. Polonsky and L. M. Keer, Wear 231, 206 (1999): constrained CG with a
mean constraint.
"""

import logging
import math

import numpy as np
from array_api_compat import array_namespace
from array_api_compat import device as array_device

from ..Tools import Reduction
from ..Tools.Reduction import same_reduction_group
from .Result import OptimizeResult

_log = logging.getLogger(__name__)

# Relative size of an energy change that is treated as roundoff in the
# sufficient-decrease test (see _sufficient_decrease).
_ENERGY_ROUNDOFF = 1e-10


def l_bfgs_subspace(
    fun,
    x0,
    args=(),
    jac=None,
    bounds_lo=None,
    bounds_hi=None,
    zero_mask=None,
    linear_constraint=None,
    gtol=1e-5,
    ftol=0.0,
    xtol=0.0,
    maxiter=500,
    maxcor=10,
    c1=1e-4,
    max_halvings=40,
    comm=None,
    pnp=None,
    callback=None,
    disp=False,
    precond=None,
):
    """
    Bound-constrained L-BFGS with the search direction restricted to the free
    unknowns, optionally with one linear equality constraint.

    Parameters
    ----------
    fun : callable
        Objective. If ``jac`` is ``None`` or ``True``, ``fun(x, *args)`` returns
        ``(energy, gradient)``. If ``jac`` is callable, ``fun`` returns only the
        energy and ``jac(x, *args)`` the gradient. The energy must be globally
        reduced (the same on every rank); the gradient is local. A point at
        which the energy (or the slope of the gradient along the step) is not
        finite, e.g. ``inf`` for an inadmissible state, is never accepted: the
        line search shortens the step instead. The (projected) initial guess
        must have a finite energy.
    x0 : array
        Initial guess, an array of any array-API namespace (NumPy, CuPy, ...).
        It is projected onto the feasible set first.
    args : tuple, optional
        Extra arguments for ``fun`` and ``jac``.
    jac : None, bool or callable, optional
        See ``fun``.
    bounds_lo, bounds_hi : float or array, optional
        Box bounds; ``None`` means unbounded on that side.
    zero_mask : array of bool, optional
        Unknowns pinned to ``x = 0`` (e.g. contact nodes), the local slice. They
        are treated as the bounds ``0 <= x <= 0``: pinned in every iteration,
        and left out of the projection onto the equality.
    linear_constraint : LinearConstraint, optional
        The equality ``<a, x> = target``; ``None`` for a pure box constraint.
        Its weights ``a`` must be in the namespace and on the device of
        ``x0``, and its reduction must cover the same ranks as ``comm``.
    gtol : float, optional
        Stop when the infinity norm of the free KKT residual is below
        ``gtol``. Default 1e-5.
    ftol : float, optional
        Stop when an accepted step changes the energy by less than
        ``ftol * max(1, |f_old|, |f_new|)``. Default 0 (off).
    xtol : float, optional
        Stop when an accepted quasi-Newton step changes no unknown by more than
        ``xtol``. Steps taken without curvature history (the first one, and
        the steepest-descent restarts) are not tested. Default 0 (off).
    maxiter : int, optional
        Maximum number of iterations. Default 500.
    maxcor : int, optional
        Number of ``(s, y)`` pairs kept. Default 10.
    c1 : float, optional
        Armijo sufficient-decrease constant. Default 1e-4.
    max_halvings : int, optional
        Maximum number of step halvings per line search. Default 40.
    comm, pnp : MPI.Comm or Reduction, optional
        MPI communicator or a ready reduction wrapper. Pass one, not both;
        without either, the reductions are serial.
    callback : callable, optional
        ``callback(x)`` after every accepted step; returning ``True`` stops
        the iteration.
    disp : bool, optional
        Print one line per iteration.
    precond : callable, optional
        ``precond(v)`` applies a symmetric positive definite preconditioner M
        (an approximate inverse Hessian) to ``v``, an array of the shape of
        ``x0`` (the local slice; under MPI the operator must act consistently
        across ranks, e.g. through a distributed FFT), and returns an array of
        the same shape. It becomes the initial inverse Hessian ``gamma P M P``
        of the two-loop recursion, with ``P`` the mask of the free unknowns and
        ``gamma = <s, y> / <y, P M P y>`` from the newest pair; without history
        the direction is ``-P M P r``, taken at unit length. With a
        ``linear_constraint`` the direction is made tangent to it in the metric
        of ``P M P``. It is applied twice per iteration, three times with a
        ``linear_constraint`` (more only in the rare case that the direction is
        recomputed, see ``_search_direction``). Default ``None``: the scaled
        identity.

    Returns
    -------
    OptimizeResult
        ``x``, ``fun``, ``jac`` (raw gradient), ``nit``, ``nfev`` (energy and
        gradient evaluations), ``success``, ``message`` and ``max_grad`` (final
        free KKT residual). When ``ftol`` or ``xtol`` stops the iteration, the
        result is the iterate after the step that met the criterion.
    """
    if comm is not None and pnp is not None:
        raise ValueError("Pass either comm or pnp, not both.")
    if pnp is None:
        # Reduction also reduces arrays of other namespaces, on their device
        pnp = Reduction(comm)

    if not hasattr(x0, "shape"):
        x0 = np.asarray(x0, dtype=float)
    xp = array_namespace(x0)
    shape = tuple(x0.shape)
    fun_grad = _objective(fun, jac, args, shape, xp)
    x = xp.reshape(xp.asarray(x0, dtype=xp.float64, copy=True), (-1,))
    lo = _bound(bounds_lo, -np.inf, x)
    hi = _bound(bounds_hi, np.inf, x)
    if zero_mask is not None:
        # Entries pinned to zero are the bounds 0 <= x <= 0: always pinned,
        # and fixed in the projection, so their weights in <a, x> do not matter
        zero = xp.astype(xp.reshape(xp.asarray(zero_mask, device=array_device(x)), (-1,)), xp.bool)
        lo = xp.where(zero, 0.0, lo)
        hi = xp.where(zero, 0.0, hi)
    a = None if linear_constraint is None else _constraint_weights(linear_constraint, x, pnp)
    precond_flat = None if precond is None else _flat_operator(precond, shape, xp)

    def project_trial(y, moving):
        """
        Feasible trial point of the line search for ``y = x + alpha d``.

        The direction is zero on the pinned entries and tangent to the
        equality, so clipping to the box is all it takes unless an entry
        crossed a bound with an equality present. Only then is the equality
        restored, and by the entries the step moves alone: shifting the pinned
        ones as well would pull entries off their bounds, and the next
        iteration would push them back.
        """
        y_box = xp.clip(y, lo, hi)
        if linear_constraint is None or _count(y_box != y, pnp) == 0:
            return y_box
        lo_y, hi_y = xp.where(moving, lo, x), xp.where(moving, hi, x)
        return xp.reshape(linear_constraint.project(y_box, lo=lo_y, hi=hi_y), (-1,))

    # Feasible start: the box, and the equality if there is one
    x = xp.clip(x, lo, hi)
    if linear_constraint is not None:
        x = xp.reshape(linear_constraint.project(x, lo=lo, hi=hi), (-1,))
    phi, grad = fun_grad(x)
    nfev = 1
    if not math.isfinite(phi):
        # The line search compares against this energy: every trial would pass
        # (or fail) the decrease test regardless of where it lands
        raise ValueError(f"The energy at the (projected) initial guess is {phi}; it must be finite.")
    history = _History(precond_flat, pnp)  # curvature pairs from raw gradients
    alpha = None  # length of the last accepted step, for disp only

    if disp and _is_root(comm):
        print(f"{'iter':<6}{'f':<16}{'|r|inf_free':<14}{'alpha':<11}{'free':<9}{'nfev':<6}")

    for iteration in range(maxiter + 1):
        # ------------------------------------------------------------------
        # 1. Free set and free KKT residual at the current iterate.
        # ------------------------------------------------------------------
        free, r, mu, r_norm = _free_set_and_residual(x, grad, lo, hi, a, gtol, pnp)

        if disp and _is_root(comm):
            alpha_str = "-" if alpha is None else f"{alpha:.2e}"
            print(f"{iteration:<6}{phi:<16.8e}{r_norm:<14.4e}{alpha_str:<11}"
                  f"{_count(free, pnp):<9}{nfev:<6}")
        if r_norm <= gtol:
            return _result(True, x, phi, grad, iteration, nfev, r_norm, shape,
                           "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_GTOL")
        if iteration == maxiter:
            break

        # ------------------------------------------------------------------
        # 2. Search direction in the free subspace. A direction that does not
        #    descend means the curvature history is stale: drop it and use
        #    steepest descent.
        # ------------------------------------------------------------------
        d, moving, slope = _search_direction(x, grad, free, r, lo, hi, a, history, pnp)
        if slope >= 0 and history:
            _log.debug("iteration %d: L-BFGS direction does not descend, history dropped", iteration)
            history.clear()
            d, moving, slope = _search_direction(x, grad, free, r, lo, hi, a, history, pnp)
        if slope >= 0:
            return _result(False, x, phi, grad, iteration, nfev, r_norm, shape,
                           "NO DESCENT DIRECTION")

        # ------------------------------------------------------------------
        # 3. Line search. Without curvature information (and without a
        #    preconditioner, which gives the step its length) the first trial
        #    is a steepest-descent step of unit length, as in L-BFGS-B. If the
        #    quasi-Newton direction fails (typically because the active set
        #    just changed a lot), retry once with steepest descent.
        # ------------------------------------------------------------------
        quasi_newton_step = bool(history)
        alpha_init = _initial_step(d, quasi_newton_step or precond is not None, pnp)
        x_new, phi_new, grad_new, alpha, nb_eval = _line_search(
            fun_grad, x, phi, grad, d, alpha_init, lambda y: project_trial(y, moving),
            a, mu, c1, max_halvings, pnp)
        nfev += nb_eval
        if x_new is None and history:
            _log.debug("iteration %d: line search failed, retrying with steepest descent", iteration)
            history.clear()
            quasi_newton_step = False
            d, moving, slope = _search_direction(x, grad, free, r, lo, hi, a, history, pnp)
            x_new, phi_new, grad_new, alpha, nb_eval = _line_search(
                fun_grad, x, phi, grad, d, _initial_step(d, precond is not None, pnp),
                lambda y: project_trial(y, moving), a, mu, c1, max_halvings, pnp)
            nfev += nb_eval
        if x_new is None:
            _log.info("line search did not converge")
            return _result(False, x, phi, grad, iteration, nfev, r_norm, shape,
                           "LINE SEARCH FAILED")

        # ------------------------------------------------------------------
        # 4. Optional stopping criteria on the step just taken (evaluated
        #    here, so that the previous iterate need not be kept), and the new
        #    curvature pair from the raw gradient difference. Pairs with
        #    non-positive curvature are skipped (impossible for a convex
        #    quadratic, possible in general).
        # ------------------------------------------------------------------
        message = None
        if xtol > 0 and quasi_newton_step and float(pnp.max(xp.abs(x_new - x))) < xtol:
            message = "CONVERGENCE: NORM_OF_VARIABLE_STEP_<=_XTOL"
        elif ftol > 0 and abs(phi_new - phi) < ftol * max(1.0, abs(phi_new), abs(phi)):
            message = "CONVERGENCE: REL_REDUCTION_OF_F_<=_FTOL"
        history.add(x_new - x, grad_new - grad, maxcor)
        x, phi, grad = x_new, phi_new, grad_new

        if callback is not None and _stop_requested(callback(xp.reshape(x, shape))):
            message = "STOPPED BY CALLBACK"
        if message is not None:
            # max_grad of the point that is returned
            r_norm = _free_set_and_residual(x, grad, lo, hi, a, gtol, pnp)[3]
            return _result(True, x, phi, grad, iteration + 1, nfev, r_norm, shape, message)

    return _result(False, x, phi, grad, maxiter, nfev, r_norm, shape,
                   "NO CONVERGENCE: MAXITERATIONS REACHED")


# ---------------------------------------------------------------------------
# Free set and residual
# ---------------------------------------------------------------------------

def _stop_requested(answer):
    """True if a callback returned True, as a ``bool`` or a NumPy boolean (the
    result of a comparison of NumPy scalars); any other value, ``None``
    included, lets the run continue."""
    return isinstance(answer, (bool, np.bool_)) and bool(answer)


def _multiplier(grad, mask, a, pnp, default=0.0):
    """
    Multiplier of the equality ``<a, x> = target``: the ``a``-weighted mean
    of the gradient over ``mask``. Zero without a constraint, and ``default``
    if ``mask`` holds no unknown with a nonzero weight.
    """
    if a is None:
        return 0.0
    xp = array_namespace(grad)
    den = float(pnp.sum(xp.where(mask, a * a, 0.0)))
    if den == 0.0:
        return default
    return float(pnp.sum(xp.where(mask, a * grad, 0.0))) / den


def _pushed_into_box(r, at_lo, at_hi):
    """Mask of the unknowns that the projected gradient ``r`` does not pin:
    those inside the box, and those on a bound that ``r`` pushes off it."""
    return ~((at_lo & (r >= 0)) | (at_hi & (r <= 0)))


def _multiplier_on_bounds(grad, at_lo, at_hi, a, pnp):
    """
    Multiplier of the equality when no unknown with a weight is strictly
    inside the box, so that none of them defines it.

    An unknown on a bound is stationary for the multiplier ``mu`` if
    ``grad - mu a`` does not push it into the box. With ``V(mu)`` the unknowns
    for which it does, ``Phi(mu) = sum_V a (grad - mu a)`` is continuous,
    piecewise linear and decreasing in ``mu``. Where it vanishes, either ``V``
    is empty and the point is stationary for ``mu``, or the unknowns pushed in
    from the two sides balance and ``mu`` is their own multiplier: they are
    the ones to release. Safeguarded Newton steps find the root; each costs
    two global sums.
    """
    xp = array_namespace(grad)
    weight = float(pnp.sum(a * a))
    if weight == 0.0:
        return 0.0
    mu = float(pnp.sum(a * grad)) / weight
    mu_lo, mu_hi = -math.inf, math.inf
    for _ in range(100):
        r = grad - mu * a
        pushed = _pushed_into_box(r, at_lo, at_hi)
        den = float(pnp.sum(xp.where(pushed, a * a, 0.0)))
        if den == 0.0:
            return mu  # nothing is pushed into the box
        phi = float(pnp.sum(xp.where(pushed, a * r, 0.0)))
        if phi > 0.0:
            mu_lo = mu
        elif phi < 0.0:
            mu_hi = mu
        else:
            return mu
        # the Newton step is the multiplier of the unknowns in V
        mu_new = mu + phi / den
        if not mu_lo < mu_new < mu_hi:
            mu_new = 0.5 * (mu_lo + mu_hi)
        if mu_new == mu or not math.isfinite(mu_new):
            return mu
        mu = mu_new
    return mu


def _free_set_and_residual(x, grad, lo, hi, a, gtol, pnp):
    """
    The unknowns that may move, and the projected gradient on them.

    An unknown is pinned if it sits on a bound and the projected gradient
    pushes it further into that bound. Every other unknown is free, including
    unknowns on a bound whose projected gradient points back into the box:
    these are released. With an equality constraint the projected gradient is
    ``grad - mu a``. The multiplier ``mu`` that decides on the pinned
    unknowns comes from the unknowns strictly inside the box or, if none of
    them has a weight, from those on the bounds
    (:func:`_multiplier_on_bounds`).

    The residual takes its multiplier from the free set. Where it vanishes
    (to ``gtol``), that multiplier decides on the pinned unknowns once more:
    one that it pushes into the box by more than ``gtol`` is not stationary
    and is released.

    Returns ``(free, r, mu, r_norm)``: the mask, the projected gradient
    (zero on the pinned unknowns), its multiplier and its largest absolute
    entry.
    """
    xp = array_namespace(grad)
    at_lo = x <= lo
    at_hi = x >= hi
    mu = _multiplier(grad, ~(at_lo | at_hi), a, pnp, default=None)
    if mu is None:
        mu = _multiplier_on_bounds(grad, at_lo, at_hi, a, pnp)
    free = _pushed_into_box(grad if a is None else grad - mu * a, at_lo, at_hi)
    while True:
        # Without a free unknown that has a weight, the multiplier that chose
        # the free set stands
        r, mu = _free_residual(grad, free, a, pnp, default=mu)
        r_norm = float(pnp.max(xp.abs(r)))
        if a is None or r_norm > gtol:
            return free, r, mu, r_norm
        r_all = grad - mu * a
        released = ~free & _pushed_into_box(r_all, at_lo, at_hi)
        if float(pnp.max(xp.where(released, xp.abs(r_all), 0.0))) <= gtol:
            return free, r, mu, r_norm
        free = free | released


def _free_residual(grad, free, a, pnp, default=0.0):
    """Projected gradient on the free unknowns (zero on the pinned ones), and
    the multiplier ``mu`` of the equality it is projected with (``default``
    if no free unknown has a weight)."""
    mu = _multiplier(grad, free, a, pnp, default=default)
    r = grad if a is None else grad - mu * a
    return array_namespace(grad).where(free, r, 0.0), mu


def _count(mask, pnp):
    """Global number of ``True`` entries of a boolean mask."""
    xp = array_namespace(mask)
    return int(pnp.sum(xp.astype(mask, xp.float64)))


# ---------------------------------------------------------------------------
# Search direction
# ---------------------------------------------------------------------------

def _positive_curvature(s, y, pnp):
    """True if ``<s, y>`` is clearly positive, so the pair can enter L-BFGS."""
    sy = float(pnp.sum(s * y))
    return sy > 1e-12 * math.sqrt(float(pnp.sum(s * s)) * float(pnp.sum(y * y)))


def _free_curvature(s, y, free, pnp):
    """``(<s, y>, <y, y>)`` over the free entries, or ``None`` if the free part
    of the pair has no clearly positive curvature. Only temporary arrays."""
    xp = array_namespace(s)
    sy = float(pnp.sum(xp.where(free, s * y, 0.0)))
    ss = float(pnp.sum(xp.where(free, s * s, 0.0)))
    yy = float(pnp.sum(xp.where(free, y * y, 0.0)))
    if sy <= 1e-12 * math.sqrt(ss * yy):
        return None
    return sy, yy


class _History:
    """
    The L-BFGS memory: curvature pairs ``(s, y)`` from raw gradients, newest
    first, and the flat preconditioner ``M`` (or ``None``) that serves as the
    initial inverse Hessian.
    """

    def __init__(self, precond, pnp):
        self.s, self.y = [], []
        self.precond = precond
        self.pnp = pnp

    def __bool__(self):
        return bool(self.s)

    def add(self, s, y, maxcor):
        """Store the pair if its curvature is positive (always for a convex
        quadratic; not in general)."""
        if not _positive_curvature(s, y, self.pnp):
            return
        self.s.insert(0, s)
        self.y.insert(0, y)
        del self.s[maxcor:], self.y[maxcor:]

    def clear(self):
        self.s.clear()
        self.y.clear()

    def initial_scaling(self, free):
        """
        ``gamma = <s, y> / <y, H0 y>`` of the newest pair whose free part has
        positive curvature, from the free parts and with ``H0 = P M P`` (or the
        identity); ``None`` if there is no such pair. The scaling has to come
        from the free entries: on the pinned ones ``y`` is dominated by the
        change of the bound's multiplier (e.g. a contact pressure), which says
        nothing about the curvature the step sees.
        """
        xp = array_namespace(free)
        for s, y in zip(self.s, self.y):
            curvature = _free_curvature(s, y, free, self.pnp)
            if curvature is not None:
                if self.precond is None:
                    return curvature[0] / curvature[1]
                y_free = xp.where(free, y, 0.0)
                H0_y = _masked_operator(self.precond, free)(y_free)
                return curvature[0] / float(self.pnp.sum(y_free * H0_y))
        return None


def _two_loop_free(q, free, history, gamma, pnp):
    """
    Two-loop recursion restricted to the free unknowns.

    Returns ``-H q``, where ``H`` is the L-BFGS inverse-Hessian approximation
    built from the free parts of the stored pairs, with the initial matrix
    ``gamma P M P``. Without a preconditioner it is ``gamma I`` with
    ``gamma = <s, y> / <y, y>`` from the free part of the newest usable pair;
    with one, ``gamma`` is passed in (``None`` without usable pairs, which
    gives ``-P M P q``). Pairs whose free part has no positive curvature are
    left out.

    ``q`` is kept zero on the pinned entries, so the inner products with the
    stored pairs need no masking; masked copies of the pairs are never kept,
    so the recursion needs no memory beyond a few temporary arrays.
    """
    xp = array_namespace(q)
    q = xp.where(free, q, 0.0)
    used = []  # (index, rho, alpha) of the pairs used, newest first
    for k, (s, y) in enumerate(zip(history.s, history.y)):
        curvature = _free_curvature(s, y, free, pnp)
        if curvature is None:
            continue
        sy, yy = curvature
        if history.precond is None and not used:
            gamma = sy / yy  # from the newest usable pair
        rho = 1.0 / sy
        alpha = rho * float(pnp.sum(s * q))
        q = q - alpha * xp.where(free, y, 0.0)
        used.append((k, rho, alpha))
    if history.precond is not None:
        q = _masked_operator(history.precond, free)(q)
    if gamma is not None:
        q = gamma * q
    for k, rho, alpha in reversed(used):
        beta = rho * float(pnp.sum(history.y[k] * q))
        q = q + (alpha - beta) * xp.where(free, history.s[k], 0.0)
    return -q


def _tangent(d, free, a, pnp, precond=None):
    """
    Remove the component of ``d`` along the constraint within the free
    unknowns, so that a step along ``d`` keeps ``<a, x>`` unchanged.

    Without ``precond``: the Euclidean projection,
    ``d - <a_F, d> / <a_F, a_F> a_F``. With it: the projection in the metric
    of ``P M P``, ``d - <a_F, d> / <a_F, P M P a_F> P M P a_F``, the step of a
    constraint preconditioner. For ``d = -P M P r`` this is ``-P M P (r - nu a)``
    with ``nu`` such that the step keeps the constraint. A Euclidean projection
    would shift ``d`` along ``a`` by the same amount wherever ``M`` scales the
    step down, and undo the preconditioning (the iteration can stall).
    Falls back to the Euclidean projection if ``M`` is not positive along
    ``a_F``.
    """
    if a is None:
        return d
    xp = array_namespace(d)
    a_free = xp.where(free, a, 0.0)
    shift = a_free if precond is None else _masked_operator(precond, free)(a_free)
    den = float(pnp.sum(a_free * shift))
    if den <= 0.0 and precond is not None:
        return _tangent(d, free, a, pnp)
    if den == 0.0:
        return d  # no free unknown has a weight: tangent as it is
    return d - (float(pnp.sum(a_free * d)) / den) * shift


def _search_direction(x, grad, free, r, lo, hi, a, history, pnp):
    """
    L-BFGS direction in the free subspace (preconditioned steepest descent if
    the history is empty), tangent to the equality constraint. ``r`` is the
    projected gradient on ``free``.

    A released unknown (on a bound, but free) can get a direction that points
    out of the box. Such unknowns are pinned as well: their components are
    set to zero and the direction is made tangent again, which can block
    further unknowns (repeated until none is). The two-loop recursion is not
    rerun for the smaller free set: with a non-local preconditioner each rerun
    spreads the direction over the whole domain and blocks a few more released
    unknowns, so the number of reruns grows with the grid, while the zeroed
    direction serves as well.

    Without an equality the zeroed direction descends whenever the full one
    does: each zeroed component pointed out of the box against a gradient
    pushing into it, so it contributed a positive slope. With an equality,
    unknowns blocked at both bounds can spoil this through the re-tangenting.
    Only then is the direction recomputed on the smaller free set, as often
    as entries get blocked; that loop ends, since every pass removes unknowns
    from the free set and unknowns strictly inside the box can never point
    out of it.

    With a preconditioner and an equality, the direction is made tangent in
    the metric of ``P M P`` (see ``_tangent``). With curvature pairs in the
    history this need not descend; then the caller drops the history, and
    ``-P M P (r - nu a)`` does. Zeroing the blocked unknowns re-tangents in the
    Euclidean metric: a small correction that needs no further application of
    the preconditioner.

    Returns the direction ``d``, the mask of the unknowns it moves (the free
    set without the blocked unknowns) and the slope ``<grad, d>``. Since ``d``
    is zero on pinned unknowns and tangent to ``a``, the slope equals that of
    the projected gradient on the unknowns it moves.
    """
    xp = array_namespace(x)
    # With a preconditioner, the scaling of the initial inverse Hessian is
    # taken from the free set before any entry is blocked: one application of
    # the preconditioner per direction. Without one, the two-loop recursion
    # takes it from the pair it uses anyway.
    gamma = None if history.precond is None else history.initial_scaling(free)
    d = _two_loop_free(r, free, history, gamma, pnp)
    d = xp.where(free, _tangent(d, free, a, pnp, history.precond), 0.0)
    zeroed = False
    while True:
        blocked = _blocked(x, d, free, lo, hi)
        if _count(blocked, pnp) == 0:
            break
        zeroed = True
        free = free & ~blocked
        d = xp.where(free, _tangent(xp.where(free, d, 0.0), free, a, pnp), 0.0)
    slope = float(pnp.sum(grad * d))
    if slope < 0 or not zeroed:
        return d, free, slope

    _log.debug("zeroing the blocked unknowns spoils descent: direction recomputed")
    while True:
        r = _free_residual(grad, free, a, pnp)[0]
        d = _two_loop_free(r, free, history, gamma, pnp)
        d = xp.where(free, _tangent(d, free, a, pnp, history.precond), 0.0)
        blocked = _blocked(x, d, free, lo, hi)
        if _count(blocked, pnp) == 0:
            return d, free, float(pnp.sum(grad * d))
        free = free & ~blocked


def _blocked(x, d, free, lo, hi):
    """Free unknowns on a bound whose direction points out of the box."""
    return free & (((x <= lo) & (d < 0)) | ((x >= hi) & (d > 0)))


def _masked_operator(operator, mask):
    """``v -> P M P v`` with ``P`` the 0/1 mask: the preconditioner acting on
    the free unknowns only."""
    xp = array_namespace(mask)

    def masked(v):
        return xp.where(mask, operator(xp.where(mask, v, 0.0)), 0.0)

    return masked


# ---------------------------------------------------------------------------
# Line search
# ---------------------------------------------------------------------------

def _initial_step(d, scaled, pnp):
    """First trial step length: 1 for a direction with a natural length (from
    curvature history or a preconditioner), else the step that moves ``x`` by
    a unit length."""
    return 1.0 if scaled else 1.0 / math.sqrt(float(pnp.sum(d * d)))


def _sufficient_decrease(phi, phi_try, slope, slope_try, c1):
    """
    Armijo test for the step ``s = x_try - x``, with ``slope = <grad, s>`` and
    ``slope_try = <grad_try, s>``.

    Near the solution the energy decrease drops below the floating-point
    resolution of the energy, and the plain test
    ``phi_try <= phi + c1 slope`` starts to fail at random. Once the energy
    change is that small, the approximate Armijo condition of Hager & Zhang
    (2005) is used instead, which needs only gradients::

        slope_try <= (2 c1 - 1) slope

    For a quadratic along the segment, ``phi_try - phi = (slope + slope_try)/2``,
    so this is the Armijo condition itself, just free of cancellation.

    A trial point with a non-finite energy or slope is rejected first. An
    objective may return ``inf`` for an inadmissible point, typically with a
    zero gradient, and the round-off test would then read ``inf <= inf`` and
    accept it.
    """
    if not (math.isfinite(phi_try) and math.isfinite(slope_try)):
        return False
    if phi_try <= phi + c1 * slope:
        return True
    energy_at_roundoff = abs(phi_try - phi) <= _ENERGY_ROUNDOFF * max(abs(phi), abs(phi_try))
    return energy_at_roundoff and slope_try <= (2 * c1 - 1) * slope


def _line_search(fun_grad, x, phi, grad, d, alpha_init, project, a, mu, c1, max_halvings, pnp):
    """
    Backtracking Armijo line search along the projected path
    ``x_try = project(x + alpha d)``.

    The decrease is predicted for the projected step ``s = x_try - x``. With an
    equality constraint, the slopes are taken with the tangential part of the
    gradient, ``<grad - mu a, s>``: both points satisfy ``<a, x> = target``
    only up to the tolerance of the projection, and near the solution ``mu``
    times that error would swamp the true slope. A step whose projection no
    longer points downhill is shortened without evaluating the energy.

    Returns ``(x_new, phi_new, grad_new, alpha, nfev)``; the first three are
    ``None`` if no step was accepted.
    """
    def slope_along(g, step):
        tangential = g if a is None else g - mu * a
        return float(pnp.sum(tangential * step))

    alpha = alpha_init
    nfev = 0
    for _ in range(max_halvings):
        x_try = project(x + alpha * d)
        step = x_try - x
        slope = slope_along(grad, step)
        if slope < 0:
            phi_try, grad_try = fun_grad(x_try)
            nfev += 1
            if _sufficient_decrease(phi, phi_try, slope, slope_along(grad_try, step), c1):
                return x_try, phi_try, grad_try, alpha, nfev
        alpha *= 0.5
    return None, None, None, alpha, nfev


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _objective(fun, jac, args, shape, xp):
    """Wrap ``fun`` and ``jac`` into ``x (flat) -> (energy, gradient (flat))``;
    ``fun`` and ``jac`` see ``x`` in the caller's shape."""
    def flat(g):
        return xp.reshape(xp.asarray(g), (-1,))

    if jac is None or jac is True:
        def fun_grad(x):
            phi, g = fun(xp.reshape(x, shape), *args)
            return float(phi), flat(g)
    elif callable(jac):
        def fun_grad(x):
            xr = xp.reshape(x, shape)
            return float(fun(xr, *args)), flat(jac(xr, *args))
    else:
        raise NotImplementedError("Numerical evaluation of the gradient is not implemented")
    return fun_grad


def _flat_operator(operator, shape, xp):
    """Wrap ``operator`` (acting on arrays of the caller's ``shape``) into an
    operator on flat arrays."""
    def flat(v):
        return xp.reshape(xp.asarray(operator(xp.reshape(v, shape))), (-1,))

    return flat


def _bound(value, default, x):
    """Bound as a flat float64 array like ``x`` (same namespace, device and
    length); ``None`` becomes ``default``."""
    xp = array_namespace(x)
    bound = xp.asarray(default if value is None else value, dtype=xp.float64, device=array_device(x))
    if bound.ndim > 0:
        bound = xp.reshape(bound, (-1,))
    return xp.asarray(xp.broadcast_to(bound, x.shape), copy=True)


def _constraint_weights(linear_constraint, x, pnp):
    """The weights of the equality, after checking that they live with ``x``
    and that the constraint reduces over the same ranks as the solver."""
    if not same_reduction_group(linear_constraint.pnp, pnp):
        raise ValueError(
            "The LinearConstraint's reduction does not reduce over the same MPI ranks as "
            "l_bfgs_subspace. Build the constraint with the same communicator, e.g. "
            "LinearConstraint(a, target, pnp=Reduction(comm)).")
    a = linear_constraint.a
    try:
        same_namespace = array_namespace(a, x) is array_namespace(x)
    except TypeError:
        same_namespace = False
    if not same_namespace or array_device(a) != array_device(x):
        raise ValueError("linear_constraint.a must be an array of the namespace and on the "
                         "device of x0")
    if a.shape != x.shape:
        raise ValueError(f"linear_constraint.a has shape {a.shape}, x0 has {x.shape} entries")
    return a


def _result(success, x, phi, grad, nit, nfev, r_norm, shape, message):
    """OptimizeResult in the caller's array shape."""
    xp = array_namespace(x)
    return OptimizeResult({
        "success": bool(success),
        "x": xp.reshape(x, shape),
        "fun": phi,
        "jac": xp.reshape(grad, shape),
        "nit": int(nit),
        "nfev": int(nfev),
        "message": message,
        "max_grad": float(r_norm),
    })


def _is_root(comm):
    return comm is None or comm.rank == 0
