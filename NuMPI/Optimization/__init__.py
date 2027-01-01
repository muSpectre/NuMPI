#
# Copyright 2018, 2020 Antoine Sanner
#           2019, 2026 Lars Pastewka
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
MPI-parallel optimization routines.

Public entry points
-------------------
- ``l_bfgs``            : unconstrained L-BFGS with a Wolfe line search.
- ``l_bfgs_subspace``   : bound-constrained L-BFGS, optionally with one
                          linear equality and a preconditioner. The search
                          direction lives in the free subspace, the curvature
                          pairs come from the raw gradient, and the line
                          search tests the step actually taken.
- ``l_bfgs_qc_projected`` : projected L-BFGS on quadratic equality
                          constraints and optional box bounds (Armijo
                          backtracking along a restoration arc).
- ``l_bfgs_bounded``    : deprecated; calls ``l_bfgs_subspace``.
- ``l_bfgs_projected``  : deprecated; calls ``l_bfgs_subspace`` with a
                          ``linear_constraint``.
- ``tr_newton_bounded`` : bound-constrained trust-region Newton-CG
                          (Steihaug-Toint truncated CG on the free subspace,
                          matrix-free ``hessp``). Same feasible set and
                          convergence measure as ``l_bfgs_subspace``. Optional
                          ``fun_error``/``request_accuracy`` hooks enforce the
                          inexact-trust-region condition
                          ``|f_err| <= eta_f * pred`` for objectives evaluated
                          by truncated inner solves -- robust where a
                          noise-drowned line search stalls.
- ``constrained_conjugate_gradients`` : bound-constrained CG (Bugnicourt
                          et al. 2018), optionally with a linear equality
                          via the ``linear_constraint`` kwarg, or the
                          ``mean_val`` shortcut for uniform weights. Does
                          *not* restart the conjugate direction when the
                          active set changes.
- ``constrained_conjugate_gradients_with_restart`` : bound-constrained CG
                          (Polonsky & Keer 1999) that restarts the conjugate
                          direction to steepest descent whenever the active
                          (contact) set changes. Supports an optional
                          ``mean_val`` equality constraint.
- ``LinearConstraint``  : utility encapsulating a single affine constraint
                          ``<a, x> = target`` with multiplier / tangent /
                          Euclidean-projection operations.
- ``QuadraticConstraint`` : quadratic equality constraints
                          ``x^T B_j x / 2 + <a_j, x> = target_j`` with joint
                          multiplier / tangent / restoration operations.
- ``BilinearConstraint`` : the quadratic constraint
                          ``sum_i w_i g_i h_i = target`` of two fields, with
                          the exact Euclidean projection onto the feasible set.

MPI contract (all optimizers)
-----------------------------
Arrays are **distributed**: each rank holds a slice of the global ``x``,
gradient, bounds, ``LinearConstraint.a``, and any other ``N``-length data.
Scalars are **global**: energies, tolerances, and multipliers have the same
value on every rank.

The single load-bearing requirement on the caller is that the objective
function return a **globally reduced** scalar energy:

    def fun(x):
        local = 0.5 * np.sum((x - y_local) ** 2)   # local contribution
        return pnp.sum(local).item(), (x - y_local)   # scalar REDUCED, grad local

where ``pnp = Reduction(comm)``. Returning a per-rank local energy leads to
silently divergent trajectories across ranks (line-search acceptance tests
disagree and different ranks end up at different iterates).

``callback(x)`` receives the *local* slice. Gather yourself if you need the
global state for I/O.

See the MPI conventions in the documentation for a fuller treatment and a
worked example: https://muspectre.github.io/NuMPI/optimization/#mpi-conventions
"""


from .BoundedLBFGS import l_bfgs_bounded  # noqa F401
from .BoundedTRNewtonCG import tr_newton_bounded  # noqa F401
from .CCGWithoutRestart import constrained_conjugate_gradients  # noqa F401
from .CCGWithRestart import constrained_conjugate_gradients_with_restart  # noqa F401
from .LBFGS import l_bfgs  # noqa F401
from .LinearConstraint import LinearConstraint  # noqa F401
from .ProjectedLBFGS import l_bfgs_projected  # noqa F401
from .QCProjectedLBFGS import l_bfgs_qc_projected  # noqa F401
from .QuadraticConstraint import BilinearConstraint  # noqa F401
from .QuadraticConstraint import QuadraticConstraint  # noqa F401
from .SubspaceLBFGS import l_bfgs_subspace  # noqa F401
