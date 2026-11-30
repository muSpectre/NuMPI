#
# Copyright 2026 Lars Pastewka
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
Linear equality constraint utility for constrained optimisation.

Encapsulates a single affine constraint ``<a, x> = target`` together with the
three operations that appear repeatedly in projected-gradient / projected-
quasi-Newton optimisers:

- the Lagrange multiplier ``lambda = <a, grad> / <a, a>`` (closed-form for
  linear equalities),
- the tangent projection of a gradient, ``grad - lambda * a``,
- the Euclidean projection of a point onto the feasible set
  ``F = {x : <a, x> = target, lo <= x <= hi}`` (optionally with a subset of
  indices pinned to zero).

All reductions go through a ``pnp`` object (``NuMPI.Tools.Reduction`` in MPI
mode, ``numpy`` in serial) so the utility is MPI-safe without any
communication code of its own.

The weights may be an array of any array-API namespace (NumPy, CuPy, ...);
every operation then stays in that namespace and on that device, and only
reduced scalars reach the host.
"""

import numpy as np
from array_api_compat import array_namespace, is_numpy_array
from array_api_compat import device as array_device

from ..Tools import Reduction


class LinearConstraint:
    r"""
    Single linear equality constraint :math:`\langle a, x \rangle = V^\star`.

    The feasible set (when bounds are supplied to :meth:`project`) is

    .. math::
        F = \bigl\{ x : \langle a, x \rangle = V^\star,\ \mathrm{lo}_i \le x_i \le \mathrm{hi}_i \bigr\}.

    The Euclidean projection :math:`\Pi_F(y)` has the closed form
    :math:`x_i = \mathrm{clip}(y_i - \mu\, a_i,\ \mathrm{lo}_i,\ \mathrm{hi}_i)`
    where the multiplier :math:`\mu` is the unique root of
    :math:`\Phi(\mu) = \sum_i a_i \cdot \mathrm{clip}(y_i - \mu\, a_i,\ \mathrm{lo}_i,\ \mathrm{hi}_i) - V^\star = 0`.
    Under the assumption :math:`a \ge 0` (which holds for volume-like weights
    derived from a non-negative density field), :math:`\Phi` is non-increasing
    in :math:`\mu`, so a simple bracket-and-bisect procedure finds :math:`\mu`
    in a bounded number of MPI reductions.

    Parameters
    ----------
    a : array_like
        Weight vector. Must be non-negative. In MPI-parallel use this is the
        *local* per-rank slice of the global weight vector (same convention
        as ``x`` for the solvers in ``NuMPI.Optimization``).
    target : float
        The right-hand side :math:`V^\star`. **Global** (the same value on
        every rank).
    pnp : module-like, optional
        Reduction wrapper exposing ``sum``. Use ``NuMPI.Tools.Reduction(comm)``
        for MPI parallel runs so that ``<a, a>``, ``<a, grad>`` and the bisection's
        ``Phi(mu)`` sum are taken across ranks; defaults to ``numpy`` for
        serial execution with NumPy weights, and to ``Reduction()`` for weights
        of another array namespace (e.g. CuPy). See the MPI conventions in the
        documentation:
        https://muspectre.github.io/NuMPI/optimization/#mpi-conventions
    """

    def __init__(self, a, target, pnp=None):
        if is_numpy_array(a) or not hasattr(a, "shape"):
            # NumPy arrays, lists and scalars: a contiguous float64 NumPy array
            self.a = np.ascontiguousarray(np.asarray(a).ravel(), dtype=float)
        else:
            # Arrays of another namespace (CuPy, ...) stay where they are
            xp = array_namespace(a)
            self.a = xp.reshape(xp.asarray(a, dtype=xp.float64), (-1,))
        if pnp is None:
            # Reduction also reduces arrays of other namespaces, on their device
            pnp = np if is_numpy_array(self.a) else Reduction()
        self.pnp = pnp
        self._xp = array_namespace(self.a)
        self.target = float(target)
        self.aTa = float(pnp.sum(self.a * self.a))
        if self.aTa <= 0.0:
            raise ValueError(
                "LinearConstraint: weight vector a is identically zero on all ranks"
            )

    @property
    def size(self):
        """Length of the local portion of the weight vector."""
        return self.a.size

    def _flat(self, v):
        """``v`` as a flat array in the namespace and on the device of ``a``."""
        xp = self._xp
        return xp.reshape(xp.asarray(v, device=array_device(self.a)), (-1,))

    # ------------------------------------------------------------------
    # Closed-form multiplier and tangent projection of a gradient.
    # ------------------------------------------------------------------

    def multiplier(self, grad, mask=None):
        r"""
        Exact Lagrange multiplier for the linear equality constraint.

        .. math::
            \lambda = \langle a, \mathrm{grad}\rangle / \langle a, a\rangle

        If ``mask`` is a Boolean array, the multiplier is computed with the
        sums restricted to ``mask == True`` (useful when interacting with an
        active-set bound constraint: you typically want :math:`\lambda` taken
        over the *free* indices only).

        Parameters
        ----------
        grad : array_like
        mask : array_like of bool, optional
            Indices to include. ``None`` uses all indices.

        Returns
        -------
        float
        """
        xp = self._xp
        g = self._flat(grad)
        if mask is None:
            num = float(self.pnp.sum(self.a * g))
            return num / self.aTa
        m = xp.astype(self._flat(mask), xp.bool)
        den = float(self.pnp.sum(xp.where(m, self.a * self.a, 0.0)))
        if den == 0.0:
            return 0.0
        num = float(self.pnp.sum(xp.where(m, self.a * g, 0.0)))
        return num / den

    def tangent(self, grad, mask=None):
        r"""
        Remove the component of ``grad`` along ``a``: returns
        ``grad - multiplier(grad, mask) * a``.

        The output satisfies :math:`\langle a_{\mathrm{mask}}, \mathrm{out}_{\mathrm{mask}}\rangle = 0`
        (or the unrestricted form when ``mask is None``).
        """
        xp = self._xp
        mu = self.multiplier(grad, mask=mask)
        g = xp.asarray(grad, device=array_device(self.a))
        return g - mu * xp.reshape(self.a, g.shape)

    # ------------------------------------------------------------------
    # Feasibility projection.
    # ------------------------------------------------------------------

    def project(self, y, lo=None, hi=None, zero_mask=None,
                tol=1e-14, max_iter=60):
        r"""
        Project ``y`` onto the feasible polytope.

        The feasible set is

        .. math::
            F = \{x : \langle a, x\rangle = V^\star,\
                 \mathrm{lo} \le x \le \mathrm{hi},\
                 x_{\mathrm{zero\_mask}} = 0\}.

        Uses bisection on the multiplier :math:`\mu`:
        ``x_i = clip(y_i - mu * a_i, lo_i, hi_i)``, with :math:`\mu` chosen so
        :math:`\langle a, x\rangle = V^\star`.

        Parameters
        ----------
        y : array_like
            The point to project. May violate the bounds or the equality.
        lo, hi : float or array_like, optional
            Lower and upper bounds. ``None`` is treated as :math:`-\infty` or
            :math:`+\infty` respectively.
        zero_mask : array_like of bool, optional
            Indices pinned to ``x = 0`` (e.g. solid-solid contact). Such
            indices are held at zero and do not participate in the linear
            constraint (assumes ``a_i = 0`` at those indices, which is the
            usual case since volume-like weights vanish there).
        tol : float, optional
            Bisection stops early once ``|Phi(mu)| < tol``. Default 1e-14.
        max_iter : int, optional
            Maximum bisection iterations. 60 is sufficient to squeeze any
            practical bracket below Float64 precision.

        Returns
        -------
        ndarray
            Projected point, reshaped to the original shape of ``y``.
        """
        xp = self._xp
        dev = array_device(self.a)
        shape = tuple(xp.asarray(y, device=dev).shape)
        y_flat = xp.astype(self._flat(y), xp.float64)
        a = self.a
        pnp = self.pnp
        target = self.target

        def bound(value, default):
            """A bound as a flat float64 array of the length of ``y``."""
            b = xp.asarray(default if value is None else value, dtype=xp.float64, device=dev)
            return xp.broadcast_to(xp.reshape(b, (-1,)) if b.ndim > 0 else b, y_flat.shape)

        lo_arr = bound(lo, -np.inf)
        hi_arr = bound(hi, np.inf)
        if zero_mask is not None:
            zero_mask = xp.astype(self._flat(zero_mask), xp.bool)

        def Phi(mu):
            u = xp.clip(y_flat - mu * a, lo_arr, hi_arr)
            if zero_mask is not None:
                u = xp.where(zero_mask, 0.0, u)
            return float(pnp.sum(a * u)) - target

        # Bracket: Phi(-infty) >= 0, Phi(+infty) <= 0 (a >= 0 makes Phi non-
        # increasing in mu). Starting bracket [-1, 1]; expand geometrically
        # until it straddles zero.
        mu_lo, mu_hi = -1.0, 1.0
        Phi_lo = Phi(mu_lo)
        while Phi_lo < 0.0:
            mu_lo *= 2.0
            if abs(mu_lo) > 1e20:
                raise RuntimeError(
                    "LinearConstraint.project: cannot bracket lower end of mu "
                    "(is the target below Sum(a * lo)?)"
                )
            Phi_lo = Phi(mu_lo)
        Phi_hi = Phi(mu_hi)
        while Phi_hi > 0.0:
            mu_hi *= 2.0
            if abs(mu_hi) > 1e20:
                raise RuntimeError(
                    "LinearConstraint.project: cannot bracket upper end of mu "
                    "(is the target above Sum(a * hi)?)"
                )
            Phi_hi = Phi(mu_hi)

        mu = 0.5 * (mu_lo + mu_hi)
        for _ in range(max_iter):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            Phi_mid = Phi(mu_mid)
            if abs(Phi_mid) < tol:
                # Use mu_mid itself — the bracket average can straddle the
                # root and land far from it when the root is hit exactly
                # (e.g. if Phi(0) == 0 on the first iteration).
                mu = mu_mid
                break
            if Phi_mid > 0.0:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid
            mu = 0.5 * (mu_lo + mu_hi)

        x = xp.clip(y_flat - mu * a, lo_arr, hi_arr)
        if zero_mask is not None:
            x = xp.where(zero_mask, 0.0, x)
        return xp.reshape(x, shape)
