"""
Reduction on NumPy and CuPy arrays.

* NumPy input must behave exactly as before the device-aware changes,
  whatever `return_device` and `device_aware` are set to.
* CuPy input with the default settings must give the same values, shapes and
  host types as the same data as NumPy arrays (dtypes widened to the widest
  type of their kind, as before).
* CuPy input with `return_device=True` must stay a CuPy array, keeping its
  dtype and device.

Run serially with ``pytest`` and in parallel with
``mpirun -n 2 python -m pytest test/Tools/test_reduction_namespaces.py``.
The CuPy cases skip without a GPU, unless NUMPI_REQUIRE_CUPY is set.
The `device_aware=True` cases additionally need NUMPI_CUDA_AWARE_MPI=1.
"""

import os

import numpy as np
import numpy.ma as ma
import pytest

from NuMPI.Tools import Reduction


@pytest.fixture
def cp():
    """The cupy module, or a skip if there is no usable GPU."""
    try:
        import cupy

        cupy.zeros(1)  # raises without a usable GPU
        return cupy
    except Exception as err:
        if os.environ.get("NUMPI_REQUIRE_CUPY"):
            raise
        pytest.skip(f"cupy unavailable: {err}")


def _local(comm, shape=(3, 4), dtype=np.float64):
    """Rank-dependent local data, the same on every run."""
    return _data(comm.rank, shape, dtype)


def _data(rank, shape=(3, 4), dtype=np.float64):
    """The local data of `rank`, so a test can rebuild every rank's part."""
    rng = np.random.default_rng(rank)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-10, 10, size=shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return (rng.standard_normal(shape)
                + 1j * rng.standard_normal(shape)).astype(dtype)
    return rng.standard_normal(shape).astype(dtype)


# (method, positional args, keyword args). Every rank holds a (3, 4) array
# so every result has the same shape on all ranks.
CASES = [
    ("sum", (), {}),
    ("sum", (), {"axis": 0}),
    ("sum", (), {"axis": 1}),
    ("sum", (), {"axis": -1, "keepdims": True}),
    ("sum", (), {"axis": (0, 1)}),
    ("sum", (0,), {}),  # positional axis
    ("max", (), {}),
    ("max", (), {"axis": 0}),
    ("max", (), {"axis": 1, "keepdims": True}),
    ("min", (), {}),
    ("min", (), {"axis": 0}),
    ("mean", (), {}),
    ("mean", (), {"axis": 0}),
    ("mean", (1,), {}),
]


def _id(case):
    method, args, kwargs = case
    return f"{method}-{args}-{kwargs}"


# ---------------------------------------------------------------------------
# NumPy input is unchanged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("return_device", [False, True])
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_numpy_ignores_new_flags(comm, case, return_device):
    """New constructor flags do not change results for NumPy input"""
    method, args, kwargs = case
    a = _local(comm)
    expected = getattr(Reduction(comm), method)(a, *args, **kwargs)
    result = getattr(Reduction(comm, return_device=return_device),
                     method)(a, *args, **kwargs)
    assert type(result) is type(expected)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32,
                                   np.int64, np.complex64])
def test_numpy_keeps_dtype(comm, dtype):
    """The NumPy path does not widen: float32 stays float32."""
    pnp = Reduction(comm)
    a = _local(comm, dtype=dtype)
    assert pnp.sum(a).dtype == np.sum(a).dtype
    assert pnp.sum(a, axis=0).dtype == np.sum(a, axis=0).dtype


def test_numpy_any_all(comm):
    """Regression: `any`/`all` of NumPy arrays (NumPy branch of
    `_logical` must still return the local test)."""
    pnp = Reduction(comm)
    only_rank0 = np.array([comm.rank == 0])
    assert pnp.any(only_rank0)
    assert pnp.all(only_rank0) == (comm.size == 1)
    assert not pnp.any(np.zeros(3, dtype=bool))
    assert pnp.all(np.ones(3, dtype=bool))
    # With an axis
    m = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(pnp.all(m, axis=0), [True, False])


def test_numpy_masked_mean(comm):
    """`mean` of masked arrays counts only unmasked entries."""
    pnp = Reduction(comm)
    a = ma.masked_array([1.0, 2.0, 100.0], mask=[False, False, True])
    assert float(pnp.mean(a)) == pytest.approx(1.5)


def test_numpy_dot_is_matrix_product(comm):
    """np.dot semantics on 2-D NumPy input are kept."""
    pnp = Reduction(comm)
    a = _local(comm, shape=(2, 3))
    b = _local(comm, shape=(3, 2))
    expected = sum(np.dot(_data(r, (2, 3)), _data(r, (3, 2)))
                   for r in range(comm.size))
    result = pnp.dot(a, b)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# CuPy input, default settings: same as NumPy, on the host
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=_id)
def test_cupy_matches_numpy(comm, cp, case):
    """The same data as CuPy and as NumPy arrays reduce to same host
    result."""
    method, args, kwargs = case
    pnp = Reduction(comm)
    a = _local(comm)
    expected = getattr(pnp, method)(a, *args, **kwargs)
    result = getattr(pnp, method)(cp.asarray(a), *args, **kwargs)
    assert isinstance(result, (np.ndarray, np.generic))
    assert np.shape(result) == np.shape(expected)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("dtype, host_dtype", [
    (np.float32, np.float64),
    (np.float64, np.float64),
    (np.int32, np.int64),
    (np.int64, np.int64),
    (np.complex64, np.complex128),
])
def test_cupy_default_widens_dtype(comm, cp, dtype, host_dtype):
    """As before change: host results of widest type of their kind."""
    pnp = Reduction(comm)
    a = cp.asarray(_local(comm, dtype=dtype))
    assert pnp.sum(a).dtype == host_dtype
    assert pnp.sum(a, axis=0).dtype == host_dtype
    if not np.issubdtype(dtype, np.complexfloating):
        assert pnp.max(a).dtype == host_dtype


def test_cupy_any_all(comm, cp):
    pnp = Reduction(comm)
    only_rank0 = cp.asarray([comm.rank == 0])
    assert pnp.any(only_rank0)
    assert pnp.all(only_rank0) == (comm.size == 1)
    m = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(pnp.all(cp.asarray(m), axis=0),
                                  pnp.all(m, axis=0))
    np.testing.assert_array_equal(pnp.any(cp.asarray(m), axis=1),
                                  pnp.any(m, axis=1))


@pytest.mark.parametrize("shapes", [((5,), (5,)), ((1, 5), (5, 1))])
def test_cupy_dot_matches_numpy(comm, cp, shapes):
    pnp = Reduction(comm)
    a = _local(comm, shape=shapes[0])
    b = _local(comm, shape=shapes[1]) + 1.0
    np.testing.assert_allclose(pnp.dot(cp.asarray(a), cp.asarray(b)),
                               pnp.dot(a, b), rtol=1e-12)


def test_cupy_empty_rank(comm, cp):
    """Rank 0 owns empty (0, 4) slab; it must not change max/min/sum,
    for full reductions && along empty axis."""
    pnp = Reduction(comm)
    shape = (0, 4) if comm.rank == 0 else (2, 4)
    a = _local(comm, shape=shape)
    for method in ("max", "min", "sum"):
        for kwargs in ({}, {"axis": 0}, {"axis": 0, "keepdims": True}):
            expected = getattr(pnp, method)(a, **kwargs)
            result = getattr(pnp, method)(cp.asarray(a), **kwargs)
            assert np.shape(result) == np.shape(expected), (method, kwargs)
            np.testing.assert_allclose(result, expected, rtol=1e-12,
                                       err_msg=f"{method} {kwargs}")


def test_cupy_unsupported_arguments_raise(comm, cp):
    pnp = Reduction(comm)
    a = cp.ones(3)
    with pytest.raises(NotImplementedError):
        pnp.sum(a, where=cp.asarray([True, False, True]))
    with pytest.raises(NotImplementedError):
        pnp.max(a, out=cp.empty(()))
    with pytest.raises(TypeError):  # mixed namespaces
        pnp.dot(a, np.ones(3))


# ---------------------------------------------------------------------------
# CuPy input, return_device=True: stays on the device
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=_id)
def test_cupy_return_device(comm, cp, case):
    method, args, kwargs = case
    a = _local(comm)
    expected = getattr(Reduction(comm), method)(a, *args, **kwargs)
    x = cp.asarray(a)
    result = getattr(Reduction(comm, return_device=True),
                     method)(x, *args, **kwargs)
    assert isinstance(result, cp.ndarray)
    assert result.device == x.device
    assert result.shape == np.shape(expected)
    np.testing.assert_allclose(result.get(), expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_cupy_return_device_keeps_dtype(comm, cp, dtype):
    """The result has the dtype of the local reduction, not widened one.
    (sum of small integers promotes to default integer, as in NumPy
    and the array API, max keeps input dtype.)"""
    pnp = Reduction(comm, return_device=True)
    a = cp.asarray(_local(comm, dtype=dtype))
    assert pnp.sum(a).dtype == cp.sum(a).dtype
    assert pnp.max(a, axis=0).dtype == a.dtype


# ---------------------------------------------------------------------------
# CuPy input, device_aware=True: needs a CUDA-aware MPI
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("NUMPI_CUDA_AWARE_MPI"),
                    reason="set NUMPI_CUDA_AWARE_MPI=1 with a CUDA-aware MPI")
@pytest.mark.parametrize("return_device", [False, True])
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_cupy_device_aware(comm, cp, case, return_device):
    method, args, kwargs = case
    a = _local(comm)
    expected = getattr(Reduction(comm), method)(a, *args, **kwargs)
    pnp = Reduction(comm, return_device=return_device, device_aware=True)
    result = getattr(pnp, method)(cp.asarray(a), *args, **kwargs)
    if return_device:
        assert isinstance(result, cp.ndarray)
        result = result.get()
    np.testing.assert_allclose(result, expected, rtol=1e-12)
