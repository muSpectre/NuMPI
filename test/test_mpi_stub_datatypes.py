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
Tests of the datatypes and the file I/O of the MPI stub: that a datatype
describes the same elements as an element-by-element construction of it, in
few chunks, and that reading and writing neither loops over the elements nor
copies the data.
"""

import io
import itertools
import time
import tracemalloc

import numpy as np
import pytest

import NuMPI
from NuMPI import MPIStub
from NuMPI.IO.NPY import load_npy, save_npy

#: Reading and writing through `NuMPI.IO` uses the stub only without mpi4py
stub_only = pytest.mark.skipif(NuMPI._has_mpi4py, reason="Tests the I/O of the MPI stub")


def elements(datatype):
    """Positions of all elements a datatype covers, in the order of the file"""
    return np.concatenate(
        [np.arange(p, p + n) for p, n in datatype.iterate_chunks()] or [np.arange(0)]
    )


def reference_subarray(base, sizes, subsizes, starts, order):
    """Element-by-element construction of the subarray datatype"""
    extent = base._upper_bound - base._lower_bound
    if order is MPIStub.ORDER_F:
        strides = np.multiply.accumulate([1, *sizes])[:-1]
    else:
        strides = np.flip(np.multiply.accumulate(np.flip([*sizes, 1]))[:-1])
    positions = []
    for indices in np.ndindex(*subsizes):
        offset = int(np.dot(np.asarray(starts) + indices, strides)) * extent
        for p, n in base.iterate_chunks():
            positions += list(range(p + offset, p + offset + n))
    return np.sort(np.array(positions, dtype=np.int64))


def base_types():
    double = MPIStub.BasicDatatype("f8")
    return {
        "elementary": double,
        "dense": double.Create_contiguous(3),
        # Covers the elements 1 and 2 of every 4: not dense
        "sparse": MPIStub.Datatype(np.dtype("f8"), [1], [2], 0, 4),
    }


@pytest.mark.parametrize("base", ["elementary", "dense", "sparse"])
@pytest.mark.parametrize("order", [MPIStub.ORDER_C, MPIStub.ORDER_F])
@pytest.mark.parametrize(
    "sizes,subsizes,starts",
    [
        ((7,), (7,), (0,)),
        ((7,), (3,), (2,)),
        ((5, 6), (5, 6), (0, 0)),
        ((5, 6), (2, 6), (3, 0)),
        ((5, 6), (5, 2), (0, 3)),
        ((5, 6), (2, 3), (1, 2)),
        ((5, 6), (1, 1), (4, 5)),
        ((3, 4, 5), (3, 4, 5), (0, 0, 0)),
        ((3, 4, 5), (2, 4, 5), (1, 0, 0)),
        ((3, 4, 5), (3, 2, 5), (0, 1, 0)),
        ((3, 4, 5), (3, 4, 2), (0, 0, 3)),
        ((3, 4, 5), (2, 2, 2), (1, 1, 1)),
    ],
)
def test_subarray_covers_the_same_elements(base, order, sizes, subsizes, starts):
    base = base_types()[base]
    subarray = base.Create_subarray(sizes, subsizes, starts, order)
    np.testing.assert_array_equal(
        elements(subarray), reference_subarray(base, sizes, subsizes, starts, order)
    )
    extent = base._upper_bound - base._lower_bound
    assert subarray._upper_bound - subarray._lower_bound == np.prod(sizes) * extent


def test_empty_subarray():
    double = MPIStub.BasicDatatype("f8")
    empty = double.Create_subarray((4, 4), (0, 4), (0, 0), MPIStub.ORDER_C)
    assert list(empty.iterate_chunks()) == []


@pytest.mark.parametrize("base", ["elementary", "dense", "sparse"])
def test_contiguous_and_vector_cover_the_same_elements(base):
    base = base_types()[base]
    extent = base._upper_bound - base._lower_bound
    own = elements(base)

    contiguous = base.Create_contiguous(5)
    np.testing.assert_array_equal(
        elements(contiguous), np.concatenate([own + i * extent for i in range(5)])
    )
    assert contiguous._upper_bound - contiguous._lower_bound == 5 * extent

    vector = base.Create_vector(3, 2, 4)
    np.testing.assert_array_equal(
        elements(vector),
        np.concatenate(
            [own + (i * 4 + j) * extent for i, j in itertools.product(range(3), range(2))]
        ),
    )


def test_unsorted_chunks_are_sorted_and_merged():
    datatype = MPIStub.Datatype(np.dtype("f8"), [6, 0, 2, 4], [1, 2, 2, 2])
    assert list(datatype.iterate_chunks()) == [(0, 7)]
    datatype = MPIStub.Datatype(np.dtype("f8"), [8, 0, 2], [1, 2, 2])
    assert list(datatype.iterate_chunks()) == [(0, 4), (8, 1)]


def test_number_of_chunks():
    """A whole array is one chunk, a block of it one chunk per row: never one
    per element, which is what makes reading a large array affordable"""
    double = MPIStub.BasicDatatype("f8")
    n = 2000
    for order in [MPIStub.ORDER_C, MPIStub.ORDER_F]:
        whole = double.Create_subarray((n, n), (n, n), (0, 0), order)
        assert list(whole.iterate_chunks()) == [(0, n * n)]
        # With three components per grid point
        whole = double.Create_contiguous(3).Create_subarray((n, n), (n, n), (0, 0), order)
        assert list(whole.iterate_chunks()) == [(0, 3 * n * n)]

    # Rows 100 to 399 in full: contiguous in C order
    slab = double.Create_subarray((n, n), (300, n), (100, 0), MPIStub.ORDER_C)
    assert list(slab.iterate_chunks()) == [(100 * n, 300 * n)]
    # A block that is not: one chunk per row
    block = double.Create_subarray((n, n), (300, 500), (100, 200), MPIStub.ORDER_C)
    chunks = list(block.iterate_chunks())
    assert len(chunks) == 300
    assert chunks[0] == (100 * n + 200, 500)
    assert chunks[-1] == (399 * n + 200, 500)
    # In Fortran order the first index is the contiguous one
    block = double.Create_subarray((n, n), (300, 500), (100, 200), MPIStub.ORDER_F)
    chunks = list(block.iterate_chunks())
    assert len(chunks) == 500
    assert chunks[0] == (200 * n + 100, 300)


@pytest.mark.parametrize("fortran_order", [False, True])
@pytest.mark.parametrize("dtype", ["<f8", ">f8", "<f4", "<i2", "<c16"])
def test_partial_read_equals_numpy_slice(tmp_path, fortran_order, dtype):
    rng = np.random.default_rng(1)
    data = rng.integers(-1000, 1000, (23, 17)).astype(dtype)
    if fortran_order:
        data = np.asfortranarray(data)
    fn = tmp_path / "data.npy"
    np.save(fn, data)

    loaded = load_npy(str(fn))
    assert loaded.dtype == data.dtype
    np.testing.assert_array_equal(loaded, data)
    for location, shape in [((0, 0), (23, 17)), ((5, 0), (7, 17)), ((0, 3), (23, 4)),
                            ((5, 3), (7, 4)), ((22, 16), (1, 1))]:
        loaded = load_npy(str(fn), subdomain_locations=location, nb_subdomain_grid_pts=shape)
        np.testing.assert_array_equal(
            loaded,
            data[location[0]:location[0] + shape[0], location[1]:location[1] + shape[1]],
        )


@pytest.mark.parametrize("fortran_order", [False, True])
def test_write_equals_numpy_load(tmp_path, fortran_order):
    rng = np.random.default_rng(2)
    data = rng.random((23, 17))
    if fortran_order:
        data = np.asfortranarray(data)
    fn = tmp_path / "data.npy"
    # Every process writes a file of its own (under `mpirun`, too)
    save_npy(str(fn), data, comm=NuMPI.MPI.COMM_SELF)
    np.testing.assert_array_equal(np.load(fn), data)

    # An array that is not contiguous in memory
    save_npy(str(fn), np.ascontiguousarray(data[::2, ::3]), comm=NuMPI.MPI.COMM_SELF)
    np.testing.assert_array_equal(np.load(fn), data[::2, ::3])


class _NoReadinto:
    """A file-like object with `read`, `seek` and `tell` only"""

    def __init__(self, data):
        self._file = io.BytesIO(data)
        self.read, self.seek, self.tell = self._file.read, self._file.seek, self._file.tell
        self.close = self._file.close


@stub_only
def test_read_from_stream_without_readinto(tmp_path):
    data = np.random.default_rng(3).random((23, 17))
    buffer = io.BytesIO()
    np.save(buffer, data)
    np.testing.assert_array_equal(load_npy(_NoReadinto(buffer.getvalue())), data)
    np.testing.assert_array_equal(
        load_npy(_NoReadinto(buffer.getvalue()), subdomain_locations=(5, 3),
                 nb_subdomain_grid_pts=(7, 4)),
        data[5:12, 3:7],
    )


def test_read_into_noncontiguous_buffer(tmp_path):
    data = np.arange(40, dtype=float)
    fn = tmp_path / "raw"
    data.tofile(fn)
    file = MPIStub.File.Open(MPIStub.COMM_SELF, str(fn))
    buf = np.zeros((40, 2))
    file.Read(buf[:, 0])
    np.testing.assert_array_equal(buf[:, 0], data)
    np.testing.assert_array_equal(buf[:, 1], 0)
    file.Close()


@stub_only
def test_large_array_is_read_without_copies_or_loops(tmp_path):
    """
    Reading an array of 16 million elements: the stub used to describe it as
    one chunk per element, built in a Python loop (a minute and 25 times the
    memory of the data), and to copy the data twice on the way to the array.
    """
    n = 4000
    data = np.arange(n * n, dtype=float).reshape(n, n)
    fn = tmp_path / "large.npy"
    np.save(fn, data)
    nbytes = data.nbytes

    tracemalloc.start()
    start = time.perf_counter()
    loaded = load_npy(str(fn))
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert loaded[0, 0] == 0 and loaded[-1, -1] == n * n - 1
    np.testing.assert_array_equal(loaded[::397, ::401], data[::397, ::401])
    # The array itself, and little else
    assert peak < 1.2 * nbytes, f"peak of {peak / nbytes:.1f} times the data"
    # Generous: the old construction took a minute here
    assert elapsed < 10

    # A block of it, and writing
    tracemalloc.start()
    block = load_npy(str(fn), subdomain_locations=(1000, 500), nb_subdomain_grid_pts=(2000, 3000))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.testing.assert_array_equal(block[::97, ::101], data[1000:3000, 500:3500][::97, ::101])
    assert peak < 1.2 * block.nbytes

    del loaded, block
    tracemalloc.start()
    save_npy(str(tmp_path / "written.npy"), data)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 0.2 * nbytes, f"writing copied {peak / nbytes:.1f} times the data"
    np.testing.assert_array_equal(
        np.load(tmp_path / "written.npy", mmap_mode="r")[::397, ::401], data[::397, ::401]
    )


def test_mean_allocates_no_array_of_ones():
    """The mean divides by the number of elements; counting them through the
    sum of an array of ones took as much memory as the data"""
    from NuMPI.Tools import Reduction

    reduction = Reduction(MPIStub.COMM_SELF)
    data = np.random.default_rng(4).random((2000, 2000))
    tracemalloc.start()
    mean = reduction.mean(data)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert mean == pytest.approx(data.mean())
    assert peak < 0.1 * data.nbytes

    # Masked elements do not count
    masked = np.ma.masked_array(data, mask=data > 0.5)
    assert reduction.mean(masked) == pytest.approx(data[data <= 0.5].mean())
    assert reduction.mean(np.arange(10)) == 4.5
    # Along an axis, as before
    np.testing.assert_allclose(reduction.mean(data, axis=0), data.mean(axis=0))


def test_set_size_of_a_file_opened_for_writing(tmp_path):
    """An existing file opened with MODE_WRONLY is in append mode, where
    writes ignore the position"""
    from NuMPI import MPIStub
    fn = str(tmp_path / "size.bin")
    with open(fn, "wb") as f:
        f.write(b"abc")
    file = MPIStub.File.Open(MPIStub.COMM_SELF, fn, MPIStub.MODE_WRONLY)
    file.Set_size(100)
    assert file.Get_size() == 100
    file.Set_size(2)
    assert file.Get_size() == 2
    file.Close()
    with open(fn, "rb") as f:
        assert f.read() == b"ab"
