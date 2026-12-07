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
Shared helpers of the bound-constrained solvers: the gradient on the free
entries and the mask of the free entries.
"""

from array_api_compat import array_namespace
from array_api_compat import device as array_device


def _kkt_residual(grad, x, lo, hi, zero_mask=None, tol_box=1e-12):
    """
    Box-active-masked gradient. Components where ``x`` sits on an active box
    face *and* ``grad`` points into that face are zeroed (complementary
    slackness satisfied, no improvement possible). Indices in ``zero_mask``
    are always zeroed.

    The first argument may be either a raw gradient (bound-constrained case)
    or a tangent-projected gradient (linear-equality + box case); the mask
    logic is the same.
    """
    # In the arrays' own namespace (numpy, cupy, ...), so that a device
    # gradient stays on the device
    xp = array_namespace(grad, x)
    r = xp.asarray(grad, copy=True)
    if zero_mask is not None:
        r = xp.where(zero_mask, 0.0, r)
    if lo is not None:
        r = xp.where((x <= lo + tol_box) & (grad >= 0.0), 0.0, r)
    if hi is not None:
        r = xp.where((x >= hi - tol_box) & (grad <= 0.0), 0.0, r)
    return r


def _free_mask(grad, x, lo, hi, zero_mask=None, tol_box=1e-12):
    """Boolean mask of the *free* variables: not pinned, and not sitting on an
    active box face with the gradient pointing further into it (the complement
    of the components :func:`_kkt_residual` zeroes)."""
    xp = array_namespace(x)
    free = xp.ones(x.shape, dtype=xp.bool, device=array_device(x))
    if zero_mask is not None:
        free &= ~zero_mask
    if lo is not None:
        free &= ~((x <= lo + tol_box) & (grad >= 0.0))
    if hi is not None:
        free &= ~((x >= hi - tol_box) & (grad <= 0.0))
    return free
