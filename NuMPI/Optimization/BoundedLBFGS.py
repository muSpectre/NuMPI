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
Deprecated: ``l_bfgs_bounded`` is now ``l_bfgs_subspace``.

``l_bfgs_bounded`` computed its search direction for all unknowns and tested
the Armijo condition against the decrease predicted for the unclipped step. On
problems with many active bounds it needed several evaluations per iteration
and could stall. :func:`~NuMPI.Optimization.l_bfgs_subspace` solves the same
problem with the same arguments (plus a preconditioner and a linear equality)
and replaces it. This module keeps the old name as a thin wrapper.
"""

import warnings

from .SubspaceLBFGS import l_bfgs_subspace


def l_bfgs_bounded(
    fun,
    x0,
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
    Bound-constrained L-BFGS. Deprecated: call
    :func:`~NuMPI.Optimization.l_bfgs_subspace` instead, which this function
    does with the same arguments.

    What changes for callers of the former implementation:

    - The iterates differ; the minimiser found is the same (for a non-convex
      objective it may be another local minimum).
    - When ``ftol`` or ``xtol`` stops the iteration, the result is the iterate
      after the step that met the criterion, not the one before it.
    - A failed line search is reported with the message
      ``"LINE SEARCH FAILED"``, a direction that does not descend with
      ``"NO DESCENT DIRECTION"``.
    - ``x0`` may be an array of any array-API namespace; the result is in that
      namespace.

    Parameters and return value are those of
    :func:`~NuMPI.Optimization.l_bfgs_subspace`.
    """
    warnings.warn(
        "l_bfgs_bounded is deprecated and will be removed in a future release; "
        "use l_bfgs_subspace, which takes the same arguments.",
        DeprecationWarning,
        stacklevel=2,
    )
    if comm is not None and pnp is not None:
        # the exception type of the former implementation
        raise RuntimeError("Pass either comm or pnp, not both.")
    return l_bfgs_subspace(
        fun,
        x0,
        args=args,
        jac=jac,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        zero_mask=zero_mask,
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
