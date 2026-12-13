#
# Copyright 2018, 2020 Antoine Sanner
#           2019 Lars Pastewka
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

import math

import numpy as np
from array_api_compat import (
    array_namespace,
    device,
    is_array_api_obj,
    is_cupy_array,
    is_numpy_array,
)

from .. import MPI


def get_dtype_info(dtype):
    """
    Get the machine limits for integer or floating point types.

    Parameters
    ----------
    dtype : numpy.dtype
        The data type to get information about.

    Returns
    -------
    info : numpy.iinfo or numpy.finfo
        Object containing machine limits for the given dtype.
        For integer types, returns numpy.iinfo.
        For floating point types, returns numpy.finfo.

    Raises
    ------
    ValueError
        If the dtype is neither integer nor floating point.
    """
    if dtype.kind == "i":
        return np.iinfo(dtype)
    if dtype.kind == "f":
        return np.finfo(dtype)
    raise ValueError(
        f"Unsupported dtype kind '{dtype.kind}': expected 'i' (integer) or 'f' (float)"
    )


# Communicators that are not mpi4py's (e.g. muGrid's ``Communicator``, which
# does not need mpi4py) are driven through a small duck-typed protocol:
#
#   comm.allreduce(array, op)  op in "sum" | "max" | "min"; returns an array of
#                              the same shape and dtype on every rank
#   comm.compare(other)        "identical" | "congruent" | "similar" | "unequal"
#   comm.size, comm.rank
#
# A communicator with mpi4py's buffer method ``Allreduce`` takes the mpi4py
# path instead; this is how the two are told apart.

# dtypes every protocol communicator reduces; others are reduced in a wider
# type of the same kind and cast back
_PROTOCOL_DTYPES = {
    np.dtype(t)
    for t in (
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
        np.int32,
        np.int64,
        np.uint32,
    )
}


def _is_mpi4py_like(comm):
    """Whether ``comm`` is driven through mpi4py's buffer interface (mpi4py
    itself and NuMPI's MPI stub)."""
    return hasattr(comm, "Allreduce")


def comm_size(comm):
    """Number of ranks of an mpi4py-like or protocol communicator."""
    return comm.Get_size() if hasattr(comm, "Get_size") else comm.size


def _is_numpy_input(a):
    """NumPy arrays and scalars, and anything else that is not an array of
    another array-API namespace (Python numbers, lists), take the NumPy path
    of :class:`Reduction`.


    Decided by array-api-compat, which knows the libraries whose arrays do
    not carry ``__array_namespace__`` themselves -- cupy's among them -- and
    whose arrays, handed to NumPy, would otherwise silently be reduced
    through ``__array_function__`` and then reach MPI as device buffers."""
    return is_numpy_array(a) or not is_array_api_obj(a)


def _reduced_axes(ndim, axis):
    """The axes that `axis` (None, an int or a tuple, possibly negative)
    reduces, as a tuple of non-negative ints."""
    if axis is None:
        return tuple(range(ndim))
    return tuple(a % ndim for a in (axis if isinstance(axis, tuple) else (axis,)))


def _local_reduction(npop, arr, *args, **kwargs):
    """
    The local part of a reduction of a non-NumPy array.

    Reduces this rank's arr (a CuPy, or other array-API, array) with the
    function of its own namespace that corresponds to npop, on the array's
    device. The result stays there; :meth:Reduction._allreduce then combines
    it across ranks. NumPy input never comes here: it is reduced by npop
    itself, with all of NumPy's arguments.

    The NumPy-style arguments are translated to the array API:

    - axis given positionally (pnp.sum(x, 0)) becomes the keyword the
      array API requires.
    - Only axis, keepdims and, for np.sum, dtype are accepted;
      NumPy-only arguments such as where, out and initial raise.
    - A max/min over an axis of length 0 (a rank owning no data)
      would raise in the array API. It returns instead the identity of the
      reduction (the dtype's lowest value for max, highest for min),
      which leaves the combined result unchanged, in the shape the reduction
      would have had, so that every rank sends Allreduce the same shape.

    Parameters
    ----------
    npop : callable
        np.sum, np.max, np.min, np.any or np.all, naming
        the reduction.
    arr : array
        Local data, an array of a non-NumPy array-API namespace.
    *args
        At most one: axis.
    **kwargs
        axis, keepdims, and dtype for np.sum.

    Returns
    -------
    array
        The local result, in the namespace and on the device of arr:
        0-d for a full reduction, otherwise the shape of the reduction along
        axis.

    Raises
    ------
    NotImplementedError
        For another npop, for more than one positional argument, for axis
        given both positionally and as a keyword, or for other keywords.
    """
    # old cupy array stack trace =
    # cupy.sum → float() -> np.asarray -> Allreduce into np.zeros_like(...) -> 0-d np.ndarray
    # new = cupy.sum -> 0-d cupy array
    xp = array_namespace(arr)
    ops = {
        np.sum: xp.sum,
        np.max: xp.max,
        np.min: xp.min,
        np.any: xp.any,
        np.all: xp.all,
    }
    if npop not in ops:
        raise NotImplementedError(
            f"{getattr(npop, '__name__', npop)} of non-NumPy arrays"
        )
    # NumPy accepts `axis` as a positional argument, the array API accepts it
    # only as a keyword
    if args:
        if len(args) > 1 or "axis" in kwargs:
            raise NotImplementedError(
                "reductions of non-NumPy arrays take only `axis` positionally"
            )
        kwargs["axis"] = args[0]
    allowed = {"axis", "keepdims"} | ({"dtype"} if npop is np.sum else set())
    if set(kwargs) - allowed:
        raise NotImplementedError(
            f"reductions of non-NumPy arrays do not support "
            f"{sorted(set(kwargs) - allowed)}"
        )

    axis = kwargs.get("axis")
    keepdims = kwargs.get("keepdims", False)
    axes = _reduced_axes(arr.ndim, axis)
    if npop in (np.max, np.min) and any(arr.shape[a] == 0 for a in axes):
        # Reducing over an empty axis contributes the identity of max/min,
        # which is what the dtype extremes passed as `initial` give on the
        # NumPy path
        info = (
            xp.finfo(arr.dtype)
            if xp.isdtype(arr.dtype, "real floating")
            else xp.iinfo(arr.dtype)
        )
        identity = info.min if npop is np.max else info.max
        if keepdims:
            shape = tuple(1 if i in axes else n for i, n in enumerate(arr.shape))
        else:
            shape = tuple(n for i, n in enumerate(arr.shape) if i not in axes)
        return xp.full(shape, identity, dtype=arr.dtype, device=device(arr))

    return ops[npop](arr, **kwargs)


def _protocol_allreduce(comm, local, op):
    """Reduce ``local`` (array or scalar) with a protocol communicator,
    returning an array of the local result's shape and dtype."""
    local = np.asarray(local)
    dtype = local.dtype
    if dtype == np.bool_:
        # any/all: logical or/and are max/min on 0/1
        work = local.astype(np.int32)
    elif dtype in _PROTOCOL_DTYPES:
        work = local
    elif dtype.kind in "iub":
        work = local.astype(np.int64)
    elif dtype.kind == "c":
        work = local.astype(np.complex128)
    else:
        work = local.astype(np.float64)
    # Sent flat: a 0-d array (the common scalar sum) is a one-element buffer
    flat = np.ascontiguousarray(work).reshape(-1)
    result = np.asarray(comm.allreduce(flat, op))
    return result.astype(dtype, copy=False).reshape(local.shape)


def _to_numpy(x):
    """A device array copied to the host

    CuPy arrays and arrays on non-CPU device of other namespaces (eg
    array_api_strict's Device("device1")) refuse np.asarray, CuPy
    copies with .get(), the others through DLPack"""
    if is_cupy_array(x):
        return x.get()
    try:
        return np.from_dlpack(x)
    except (TypeError, BufferError, RuntimeError):
        return np.asarray(x)


def _host_compat(result):
    """What a reduction of a non-NumPy array returned before results could
    stay on the device: a NumPy array of the widest type of its kind (the
    reduction used to pass through a Python bool/int/complex/float)."""
    kind = result.dtype.kind
    if kind in "iu":
        return result.astype(np.int64)  # int()
    if kind == "c":
        return result.astype(np.complex128)
    if kind == "f":
        return result.astype(np.float64)  # float()
    return result


class Reduction:
    """
    MPI-parallel reduction operations for numpy arrays.

    This class provides a unified interface for performing reduction operations
    (sum, max, min, mean, dot product, etc.) that work transparently in both
    serial and MPI-parallel contexts. Each method performs a local numpy
    operation followed by an MPI Allreduce to combine results across all
    processes.

    When used in serial mode (no MPI communicator provided), it uses
    MPI.COMM_SELF which effectively performs no communication, making the
    code work identically in serial and parallel contexts.

    Parameters
    ----------
    comm : MPI.Comm or communicator, optional
        MPI communicator. If None, uses MPI.COMM_SELF for serial operation.
        Besides mpi4py communicators, any communicator implementing
        ``allreduce(array, op)`` with ``op`` one of ``"sum"``, ``"max"``,
        ``"min"`` (and ``compare``, ``size``, ``rank``) is accepted, such as
        muGrid's ``Communicator``, which does not need mpi4py.

    Attributes
    ----------
    comm : MPI.Comm
        The MPI communicator used for collective operations.

    Examples
    --------
    Serial usage (no MPI):

    >>> import numpy as np
    >>> from NuMPI.Tools import Reduction
    >>> pnp = Reduction()
    >>> arr = np.array([1.0, 2.0, 3.0])
    >>> pnp.sum(arr)
    array(6.)

    Parallel usage (with MPI):

    >>> from mpi4py import MPI
    >>> comm = MPI.COMM_WORLD
    >>> pnp = Reduction(comm)
    >>> local_arr = np.array([1.0, 2.0])  # each process has different data
    >>> global_sum = pnp.sum(local_arr)   # sum across all processes
    """

    def __init__(self, comm=None, return_device=False, device_aware=False):
        """
        Initialize a Reduction instance.

        Parameters
        ----------
        comm : MPI.Comm, optional
            MPI communicator for collective operations. If None, defaults to
            MPI.COMM_SELF which performs no inter-process communication,
            enabling the same code to run in serial mode.
        return_device: optional
            Only relevant when using non-Numpy arrays. When true,
            results stay on the device (GPU). When False,
            results are copied to host (CPU) via _host_compat
        device_aware: optional
            True: MPI is CUDA-aware; device buffers are passed to Allreduce without copying them to the host.
            Only for CuPy and mpi4py communicators.
        """
        if comm is None:
            self.comm = MPI.COMM_SELF
        else:
            self.comm = comm
        self.return_device = return_device
        self.device_aware = device_aware
        self._serial = comm_size(self.comm) == 1

    def _op(self, npop, npargs, mpiop, *args, **kwargs):
        """
        Perform a generic MPI-parallel reduction operation.

        This is an internal method that handles the pattern of:
        1. Apply a numpy reduction function locally
        2. Combine results across all processes using MPI Allreduce

        Parameters
        ----------
        npop : callable
            Numpy reduction function (e.g., np.sum, np.dot).
        npargs : tuple
            Positional arguments passed to the numpy function. Typically
            contains the array(s) to be reduced.
        mpiop : str
            Reduction: ``"sum"``, ``"max"`` or ``"min"`` (``MPI.SUM``,
            ``MPI.MAX``, ``MPI.MIN`` for mpi4py communicators).
        *args : tuple
            Additional positional arguments passed to npop.
        **kwargs : dict
            Keyword arguments passed to npop (e.g., axis, keepdims).

        Returns
        -------
        result : np.ndarray
            Result of the global reduction operation, available on all processes.
        """
        local_result = npop(*npargs, *args, **kwargs)
        return self._allreduce(local_result, mpiop)

    def _allreduce(self, local, mpiop):
        """Combine the local results of all ranks."""
        if _is_numpy_input(local):
            return self._allreduce_host(local, mpiop)
        if self._serial:
            result = local  # nothing to combine
        elif self.device_aware and _is_mpi4py_like(self.comm):
            result = self._allreduce_device(local, mpiop)
        else:
            host = self._allreduce_host(_to_numpy(local), mpiop)
            if not self.return_device:
                return _host_compat(host)  # skip copying back
            result = array_namespace(local).asarray(host, device=device(local))
        return result if self.return_device else _host_compat(_to_numpy(result))

    def _allreduce_host(self, local, mpiop):
        """Former _op body: an Allreduce of host buffers via NumPy."""
        if not _is_mpi4py_like(self.comm):
            return _protocol_allreduce(self.comm, local, mpiop)
        result = np.zeros_like(local)
        mpitype = MPI._typedict[local.dtype.char]
        self.comm.Allreduce(
            [local, mpitype], [result, mpitype], op=getattr(MPI, mpiop.upper())
        )
        return result

    def _allreduce_device(self, local, mpiop):
        """An Allreduce of device buffers through CUDA-aware MPI."""
        if not is_cupy_array(local):
            raise NotImplementedError(
                "device-aware reductions are implemented for CuPy only"
            )
        import cupy

        local = cupy.ascontiguousarray(local)
        result = cupy.empty_like(local)
        # MPI does not know CuPy's streams: the kernel writing `local` must
        # have finished before MPI reads it
        cupy.cuda.get_current_stream().synchronize()
        mpitype = MPI._typedict[local.dtype.char]
        self.comm.Allreduce(
            [local, mpitype], [result, mpitype], op=getattr(MPI, mpiop.upper())
        )
        return result

    def _op1(self, npop, arr, mpiop, *args, **kwargs):
        """
        Perform a generic MPI-parallel reduction on a single array.

        This is a convenience wrapper around `_op` for operations that take
        a single array argument. It also handles special cases for masked
        arrays where the `initial` parameter is not supported.

        Parameters
        ----------
        npop : callable
            Numpy reduction function (e.g., np.sum, np.max, np.min).
        arr : array_like
            Numpy array containing the local data to be reduced.
        mpiop : str
            Reduction: ``"sum"``, ``"max"`` or ``"min"``.
        *args : tuple
            Additional positional arguments passed to npop.
        **kwargs : dict
            Keyword arguments passed to npop. The `initial` keyword is
            handled specially for masked arrays.

        Returns
        -------
        result : np.ndarray
            Result of the global reduction operation.

        Notes
        -----
        For masked arrays with an `initial` value, the masked values are
        filled with the initial value before reduction, since numpy's
        max/min on masked arrays do not support the `initial` parameter.
        """
        if "initial" in kwargs and isinstance(arr, np.ma.MaskedArray):
            # Max/min on masked array do not support `initial`
            arr = arr.filled(kwargs["initial"])
            del kwargs["initial"]
        if not _is_numpy_input(arr):
            return self._allreduce(_local_reduction(npop, arr, *args, **kwargs), mpiop)
        return self._op(npop, (arr,), mpiop, *args, **kwargs)

    def sum(self, arr, *args, **kwargs):
        """
        Compute the global sum of a distributed array.

        Sums all elements across all MPI processes. Each process contributes
        its local sum, and the global sum is returned to all processes.

        Parameters
        ----------
        arr : array_like
            Numpy array containing the local data to be summed.
        *args : tuple
            Additional positional arguments passed to numpy.sum.
        **kwargs : dict
            Keyword arguments passed to numpy.sum (e.g., axis, keepdims).

        Returns
        -------
        result : np.ndarray
            Global sum of all elements across all processes.
        """
        return self._op1(np.sum, arr, "sum", *args, **kwargs)

    def max(self, arr, *args, **kwargs):
        """
        Compute the global maximum of a distributed array.

        Finds the maximum value across all elements on all MPI processes.

        Parameters
        ----------
        arr : array_like
            Numpy array containing the local data.
        *args : tuple
            Additional positional arguments passed to numpy.max.
        **kwargs : dict
            Keyword arguments passed to numpy.max (e.g., axis, keepdims).

        Returns
        -------
        result : np.ndarray
            Global maximum value across all processes.

        Notes
        -----
        Uses an initial value of dtype.min to handle empty local arrays
        correctly (an empty array contributes the smallest possible value).
        """
        if _is_numpy_input(arr):
            kwargs["initial"] = get_dtype_info(arr.dtype).min
        return self._op1(np.max, arr, "max", *args, **kwargs)

    def min(self, arr, *args, **kwargs):
        """
        Compute the global minimum of a distributed array.

        Finds the minimum value across all elements on all MPI processes.

        Parameters
        ----------
        arr : array_like
            Numpy array containing the local data.
        *args : tuple
            Additional positional arguments passed to numpy.min.
        **kwargs : dict
            Keyword arguments passed to numpy.min (e.g., axis, keepdims).

        Returns
        -------
        result : np.ndarray
            Global minimum value across all processes.

        Notes
        -----
        Uses an initial value of dtype.max to handle empty local arrays
        correctly (an empty array contributes the largest possible value).
        """
        if _is_numpy_input(arr):
            kwargs["initial"] = get_dtype_info(arr.dtype).max
        return self._op1(np.min, arr, "min", *args, **kwargs)

    def mean(self, arr, *args, **kwargs):
        """
        Compute the global arithmetic mean of a distributed array.

        Calculates the mean across all elements on all MPI processes by
        computing the global sum divided by the global count.

        Parameters
        ----------
        arr : array_like
            Numpy array containing the local data.
        *args : tuple
            Additional positional arguments passed to the underlying sum.
        **kwargs : dict
            Keyword arguments passed to the underlying sum.

        Returns
        -------
        result : np.ndarray
            Global arithmetic mean across all processes.

        Notes
        -----
        This correctly handles unequal data distribution across processes
        by computing sum(arr) / sum(ones_like(arr)) rather than averaging
        local means.
        """
        if not _is_numpy_input(arr):
            axis = args[0] if args else kwargs.get("axis")
            count = math.prod(arr.shape[a] for a in _reduced_axes(arr.ndim, axis))
            return self.sum(arr, *args, **kwargs) / float(
                self.sum(np.asarray(float(count)))
            )
        return self.sum(arr, *args, **kwargs) / self.sum(
            np.ones_like(arr), *args, **kwargs
        )

    def dot(self, a, b, *args, **kwargs):
        """
        Compute the global scalar (dot) product of two distributed arrays.

        Computes the dot product a · b across all MPI processes. Each process
        computes its local dot product, then results are summed globally.

        Parameters
        ----------
        a : array_like
            First input array (local portion on this process).
        b : array_like
            Second input array (local portion on this process). Must have
            the same shape as `a`.

        Returns
        -------
        result : np.ndarray
            The global scalar product of a and b, summed across all processes.
            Returns a scalar (0-d array).

        Notes
        -----
        For distributed arrays where each process holds a portion of the full
        arrays, this computes the mathematically correct global dot product
        by summing local contributions.
        """
        if not (_is_numpy_input(a) and _is_numpy_input(b)):
            if args or kwargs:
                raise NotImplementedError(
                    "dot of non-NumPy arrays takes no further arguments"
                )
            xp = array_namespace(a, b)  # raises for mixed NumPy/CuPy input
            local = (
                xp.sum(a * b)
                if a.ndim == 1 and b.ndim == 1
                else xp.tensordot(a, b, axes=1)
            )  # same result as np.dot
            return self._allreduce(local, "sum")
        return self._op(np.dot, (a, b), "sum", *args, **kwargs)

    def any(self, arr, *args, **kwargs):
        """
        Test whether any element is True across all MPI processes.

        Performs a global logical OR operation: returns True if any element
        in any process's local array evaluates to True.

        Parameters
        ----------
        arr : array_like
            Input array. Will be cast to bool for the test.
        *args : tuple
            Additional positional arguments passed to numpy.any.
        **kwargs : dict
            Keyword arguments passed to numpy.any (e.g., axis).

        Returns
        -------
        result : np.ndarray
            Boolean result. True if any element across all processes is True.

        Notes
        -----
        Reduced as the maximum of 0/1 (int32), which every communicator
        supports, rather than as a logical OR.
        """
        return self._logical(np.any, arr, "max", *args, **kwargs)

    def all(self, arr, *args, **kwargs):
        """
        Test whether all elements are True across all MPI processes.

        Performs a global logical AND operation: returns True only if all
        elements in all processes' local arrays evaluate to True.

        Parameters
        ----------
        arr : array_like
            Input array. Will be cast to bool for the test.
        *args : tuple
            Additional positional arguments passed to numpy.all.
        **kwargs : dict
            Keyword arguments passed to numpy.all (e.g., axis).

        Returns
        -------
        result : np.ndarray
            Boolean result. True only if all elements across all processes
            are True.

        Notes
        -----
        Reduced as the minimum of 0/1 (int32), which every communicator
        supports, rather than as a logical AND.
        """
        return self._logical(np.all, arr, "min", *args, **kwargs)

    def _logical(self, npop, arr, op, *args, **kwargs):
        """``any``/``all``: the local test as 0/1 in int32, reduced with
        ``op`` ("max" or "min") and returned as bool."""

        def local(a, *args, **kwargs):
            if not _is_numpy_input(a):
                xp = array_namespace(a)
                return xp.astype(_local_reduction(npop, a, *args, **kwargs), xp.int32)
            return np.asarray(npop(a, *args, **kwargs)).astype(np.int32)

        return self._op(local, (arr,), op, *args, **kwargs).astype(bool)


def _comm_of(pnp):
    """
    Underlying communicator of a reduction wrapper.

    A plain ``numpy`` reduction (the serial fallback) has no communicator and
    is mapped to ``MPI.COMM_SELF``, i.e. a single-rank group, which is exactly
    its reduction semantics.
    """
    if pnp is np:
        return MPI.COMM_SELF
    comm = getattr(pnp, "comm", None)
    return MPI.COMM_SELF if comm is None else comm


def same_reduction_group(pnp_a, pnp_b):
    """
    Return ``True`` if two reduction wrappers reduce over the same group of
    MPI ranks.

    Comparing the wrapper objects directly (``pnp_a is pnp_b`` or ``==``) is
    *not* a reliable check: a solver handed a bare ``comm`` builds its own
    ``Reduction(comm)`` internally, so even correct usage produces two distinct
    ``Reduction`` instances wrapping the same communicator. Correctness depends
    only on the communicator's process group, not on object identity, so we
    compare the communicators with ``MPI.Comm.Compare`` and accept ``IDENT`` /
    ``CONGRUENT`` (identical group membership); communicators that are not
    mpi4py's are compared with their own ``compare``, which reports
    ``"identical"`` / ``"congruent"`` alike.

    A ``numpy`` reduction is treated as a single-rank communicator; if both
    sides reduce over a single rank they are trivially compatible. This also
    covers the serial MPI stub, which is always size 1 and has no ``Compare``.

    Parameters
    ----------
    pnp_a, pnp_b : module-like
        Reduction wrappers to compare (``Reduction`` instances or ``numpy``).

    Returns
    -------
    bool
    """
    comm_a = _comm_of(pnp_a)
    comm_b = _comm_of(pnp_b)
    # Same communicator object: unambiguously compatible.
    if comm_a is comm_b:
        return True
    # Both reduce over a single rank (numpy and/or the serial stub): the
    # reduction is the identity, so the group is immaterial.
    if comm_size(comm_a) == 1 and comm_size(comm_b) == 1:
        return True
    # A protocol communicator (e.g. muGrid's) compares itself, also with an
    # mpi4py communicator over the same MPI library.
    for comm, other in ((comm_a, comm_b), (comm_b, comm_a)):
        if not _is_mpi4py_like(comm) and hasattr(comm, "compare"):
            return comm.compare(other) in ("identical", "congruent")
    # Real mpi4py: compare process groups. `Comm.Compare` is a local
    # operation, so this is safe to call outside a collective context.
    comm_cls = getattr(MPI, "Comm", None)
    compare = getattr(comm_cls, "Compare", None)
    if compare is None:
        # MPI stub exposes no `Comm`/`Compare`; every stub communicator is size
        # 1 and is handled above. Fall back to a conservative size comparison.
        return comm_size(comm_a) == comm_size(comm_b)
    return compare(comm_a, comm_b) in (MPI.IDENT, MPI.CONGRUENT)
