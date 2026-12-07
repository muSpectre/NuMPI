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
Deprecated: ``l_bfgs_projected`` is now ``l_bfgs_subspace`` with a
``linear_constraint``.

``l_bfgs_projected`` computed its search direction for all unknowns and
projected the trial point onto the equality by moving every unknown, pinned
ones included. With unknowns on both bounds it needed thousands of evaluations
or did not converge. :func:`~NuMPI.Optimization.l_bfgs_subspace` solves the
same problem and replaces it. This module keeps the old name as a thin
wrapper.
"""

import warnings

from array_api_compat import array_namespace
from array_api_compat import device as array_device

from .SubspaceLBFGS import l_bfgs_subspace


def l_bfgs_projected(
    fun,
    x0,
    linear_constraint,
    args=(),
    jac=None,
    bounds_lo=None,
    bounds_hi=None,
    zero_mask=None,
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
):
    """
    L-BFGS for one linear equality ``<a, x> = target`` and optional box bounds.
    Deprecated: call :func:`~NuMPI.Optimization.l_bfgs_subspace` with
    ``linear_constraint=...`` instead, which this function does.

    What changes for callers of the former implementation:

    - The iterates differ; the minimiser found is the same (for a non-convex
      objective it may be another local minimum).
    - When ``ftol`` or ``xtol`` stops the iteration, the result is the iterate
      after the step that met the criterion, not the one before it.
    - A failed line search is reported with the message
      ``"LINE SEARCH FAILED"``, a direction that does not descend with
      ``"NO DESCENT DIRECTION"``, a stop by the callback with
      ``"STOPPED BY CALLBACK"``.
    - ``gtol`` is met with ``<=``, and ``xtol`` is not tested on a step
      without curvature pairs.
    - A start with a non-finite energy raises ``ValueError``.
    - The result has the number of evaluations ``nfev``.
    - The constraint's reduction must cover the same ranks as ``comm``.
    - ``multiplier`` in the result is taken over the unknowns strictly inside
      the box, as before.

    Parameters and return value are those of
    :func:`~NuMPI.Optimization.l_bfgs_subspace`; ``linear_constraint`` is
    required here.
    """
    warnings.warn(
        "l_bfgs_projected is deprecated and will be removed in a future release; "
        "use l_bfgs_subspace(..., linear_constraint=...).",
        DeprecationWarning,
        stacklevel=2,
    )
    if linear_constraint is None:
        raise ValueError("l_bfgs_projected needs a linear_constraint; for a pure box "
                         "constraint use l_bfgs_subspace.")
    if comm is not None and pnp is not None:
        # the exception type of the former implementation
        raise RuntimeError("Pass either comm or pnp, not both.")
    result = l_bfgs_subspace(
        fun,
        x0,
        args=args,
        jac=jac,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        zero_mask=zero_mask,
        linear_constraint=linear_constraint,
        gtol=gtol,
        ftol=ftol,
        xtol=xtol,
        maxiter=maxiter,
        maxcor=maxcor,
        c1=c1,
        max_halvings=max_halvings,
        comm=comm,
        pnp=pnp,
        callback=callback,
        disp=disp,
    )
    result["multiplier"] = _multiplier(result, linear_constraint, bounds_lo, bounds_hi, zero_mask)
    return result


def _multiplier(result, linear_constraint, bounds_lo, bounds_hi, zero_mask):
    """Multiplier of the equality at the solution, as the former implementation
    returned it: the ``a``-weighted mean of the gradient over the unknowns
    strictly inside the box."""
    x = result.x
    xp = array_namespace(x)

    def bound(value):
        """A bound in the shape of ``x``: a scalar, or an array of the shape of
        ``x0`` or flat, as the solver accepts it."""
        value = xp.asarray(value, dtype=x.dtype, device=array_device(x))
        return value if value.ndim == 0 else xp.reshape(value, x.shape)

    inside = xp.ones(x.shape, dtype=xp.bool)
    if zero_mask is not None:
        inside = inside & ~xp.reshape(xp.asarray(zero_mask, dtype=xp.bool, device=array_device(x)), x.shape)
    if bounds_lo is not None:
        inside = inside & (x > bound(bounds_lo))
    if bounds_hi is not None:
        inside = inside & (x < bound(bounds_hi))
    return linear_constraint.multiplier(result.jac, mask=inside)
