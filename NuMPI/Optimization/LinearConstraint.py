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

import math
import warnings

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
    derived from a non-negative density field), :math:`\Phi` is piecewise
    linear and non-increasing in :math:`\mu`, so safeguarded Newton steps find
    :math:`\mu` exactly, in a few passes over the data and as many MPI
    reductions.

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
        for MPI parallel runs so that ``<a, a>``, ``<a, grad>`` and the sums of
        the projection are taken across ranks; defaults to ``numpy`` for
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

        The projection is ``x_i = clip(y_i - mu * a_i, lo_i, hi_i)``, with the
        multiplier :math:`\mu` the root of
        :math:`\Phi(\mu) = \langle a, x(\mu)\rangle - V^\star`. ``Phi`` is
        piecewise linear: its slope is :math:`-\sum a_i^2` over the entries
        strictly between their bounds, and it changes where an entry reaches a
        bound. A Newton step from :math:`\mu` is therefore exact as soon as no
        entry reaches or leaves a bound on the way, which is checked; otherwise
        it is repeated from the new point. Steps that leave the bracket of the
        root, or that do not halve :math:`|\Phi|`, are replaced by bisection,
        and the bracket is expanded geometrically while every entry sits on a
        bound. Each step costs one pass over the data and two or three global
        sums, independent of the scale of :math:`\mu`.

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
            Also stop once ``|Phi(mu)| <= tol * max(|target|, <|a|, |x|>)``,
            i.e. relative to the size of the terms of the constraint. Default
            1e-14. Usually a Newton step lands on the root (to roundoff)
            first.
        max_iter : int, optional
            Maximum number of steps, a safeguard. Default 60. A
            ``RuntimeWarning`` is issued if they do not suffice to meet the
            constraint to a relative ``1e-8``.

        Returns
        -------
        ndarray
            Projected point, reshaped to the original shape of ``y``.

        Raises
        ------
        RuntimeError
            If the root cannot be bracketed: the target lies below
            ``Sum(a * lo)`` or above ``Sum(a * hi)``.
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

        def clipped(mu):
            u = xp.clip(y_flat - mu * a, lo_arr, hi_arr)
            return u if zero_mask is None else xp.where(zero_mask, 0.0, u)

        def phi_and_slope(mu):
            """``Phi(mu)`` and its slope on the piece right of ``mu``."""
            z = y_flat - mu * a
            between = (z > lo_arr) & (z < hi_arr)
            if zero_mask is not None:
                between = between & ~zero_mask
            phi = float(pnp.sum(a * clipped(mu))) - target
            return phi, -float(pnp.sum(xp.where(between, a * a, 0.0)))

        def same_piece(mu1, mu2):
            """True if no entry reaches or leaves a bound between ``mu1`` and
            ``mu2``: then ``Phi`` is linear in between. ``y_i - mu a_i`` is
            monotonic in ``mu``, so comparing the side of the bounds (below,
            between, above) at both ends suffices."""
            def side(mu):
                z = y_flat - mu * a
                return xp.astype(z > lo_arr, xp.int8) + xp.astype(z >= hi_arr, xp.int8)

            changed = side(mu1) != side(mu2)
            if zero_mask is not None:
                changed = changed & ~zero_mask
            return float(pnp.sum(xp.astype(changed, xp.float64))) == 0.0

        # Bracket of the root: Phi(mu_lo) > 0 > Phi(mu_hi) (Phi is non-increasing)
        mu, mu_lo, mu_hi = 0.0, -math.inf, math.inf
        mu_prev, phi_prev, newton = None, math.inf, False
        # The size of the terms of the constraint: an absolute tolerance
        # would accept any point for a problem whose target is that small
        scale = max(abs(target), float(pnp.sum(xp.abs(a * clipped(mu)))))
        for _ in range(max_iter):
            phi, slope = phi_and_slope(mu)
            if abs(phi) <= tol * scale or (newton and same_piece(mu_prev, mu)):
                break
            # A Newton step that did not halve |Phi| is not trusted twice in a row
            slow = newton and abs(phi) > 0.5 * abs(phi_prev)
            if phi > 0.0:
                mu_lo = mu
            else:
                mu_hi = mu
            bracketed = math.isfinite(mu_lo) and math.isfinite(mu_hi)
            mu_prev, phi_prev = mu, phi
            mu_newton = mu - phi / slope if slope < 0.0 else math.nan
            if mu_lo < mu_newton < mu_hi and not (slow and bracketed):
                mu, newton = mu_newton, True
            elif bracketed:
                mu, newton = 0.5 * (mu_lo + mu_hi), False
            else:
                # Every entry on a bound and the root on the open side: expand
                mu, newton = mu + (2.0 if phi > 0.0 else -2.0) * max(abs(mu), 1.0), False
                if abs(mu) > 1e20:
                    raise RuntimeError(
                        "LinearConstraint.project: cannot bracket the multiplier "
                        f"(is the target {'below Sum(a * lo)' if phi > 0.0 else 'above Sum(a * hi)'}?)"
                    )
            if mu == mu_prev:
                break  # the bracket has shrunk to roundoff
        else:
            phi = float(pnp.sum(a * clipped(mu))) - target
            if abs(phi) > 1e-8 * scale:
                warnings.warn(
                    f"LinearConstraint.project: the constraint is violated by {phi:g} "
                    f"after {max_iter} steps (terms of size {scale:g})",
                    RuntimeWarning, stacklevel=2)

        return xp.reshape(clipped(mu), shape)
