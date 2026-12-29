#
# Copyright 2018, 2020 Antoine Sanner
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


"""
Tests of the reader and writer for the NetCDF classic format
"""

import io
import os
import shutil
import struct

import numpy as np
import pytest

from NuMPI.IO import MPIFileTypeError
from NuMPI.IO.NetCDF3 import (NetCDF3File, NotNetCDFError, TruncatedFileError,
                              VariableHeader, build_header, nc_type_of,
                              parse_header)

try:
    import netCDF4
except ImportError:
    netCDF4 = None

needs_netcdf4 = pytest.mark.skipif(
    netCDF4 is None, reason="netCDF4 is not installed")

FORMATS = {1: "NETCDF3_CLASSIC", 2: "NETCDF3_64BIT_OFFSET",
           5: "NETCDF3_64BIT_DATA"}


def slab(comm, nb_rows):
    """First row and number of rows of this process, for slabs along the
    first axis. With more processes than rows, some slabs are empty."""
    step = max(1, nb_rows // comm.size)
    start = min(comm.rank * step, nb_rows)
    stop = nb_rows if comm.rank == comm.size - 1 else min(start + step, nb_rows)
    return start, stop - start


@pytest.fixture
def filename(comm, request):
    """A file name shared by all processes, removed after the test"""
    fn = f"{request.node.name.replace('[', '_').replace(']', '')}.nc"
    yield fn
    comm.Barrier()
    if comm.rank == 0 and os.path.exists(fn):
        os.remove(fn)


def write_example(fn, comm, version, heights, mask):
    nx, ny = heights.shape
    start, nb_rows = slab(comm, nx)
    with NetCDF3File(fn, "w", comm=comm, version=version) as nc:
        nc.create_dimension("x", nx)
        nc.create_dimension("y", ny)
        var = nc.create_variable(
            "heights", "f8", ("x", "y"),
            attributes={"unit": "µm", "length": 1.5, "count": 3,
                        "list": [1.0, 2.0], "typed": np.float32(0.5)})
        # An odd number of bytes: the variable is padded
        mask_var = nc.create_variable("mask", "i1", ("x", "y"))
        scalar = nc.create_variable("scalar", "f4")
        nc.attributes["title"] = "A test"
        var.write(heights[start:start + nb_rows], (start, 0))
        mask_var.write(mask[start:start + nb_rows], (start, 0))
        scalar.write(2.5 if comm.rank == 0 else None)
    comm.Barrier()


@pytest.fixture
def example():
    rng = np.random.default_rng(42)
    return rng.random((13, 7)), rng.random((13, 7)) > 0.5


@pytest.mark.parametrize("version", [1, 2, 5, None])
def test_roundtrip(comm, filename, example, version):
    heights, mask = example
    write_example(filename, comm, version, heights, mask)

    start, nb_rows = slab(comm, heights.shape[0])
    with NetCDF3File(filename, comm=comm) as nc:
        assert nc.version == (version or 2)
        assert nc.dimensions == {"x": 13, "y": 7}
        assert nc.record_dimension is None
        assert nc.attributes == {"title": "A test"}
        assert list(nc.variables) == ["heights", "mask", "scalar"]

        var = nc.variables["heights"]
        assert var.dimensions == ("x", "y")
        assert var.shape == (13, 7)
        assert var.dtype == np.dtype("f8")
        assert not var.is_record
        assert var.fill_value is None
        attributes = var.attributes
        assert attributes["unit"] == "µm"
        # Python numbers are stored as double and int
        assert attributes["length"] == 1.5
        assert attributes["length"].dtype == np.dtype("f8")
        assert attributes["count"] == 3
        assert attributes["count"].dtype == np.dtype("i4")
        np.testing.assert_array_equal(attributes["list"], [1.0, 2.0])
        # Typed values keep their type
        assert attributes["typed"].dtype == np.dtype("f4")

        # Each process reads its slab ...
        data = var.read((start, 0), (nb_rows, 7))
        assert data.dtype.isnative
        np.testing.assert_array_equal(data, heights[start:start + nb_rows])
        # ... or all the same window ...
        np.testing.assert_array_equal(
            var.read((2, 1), (5, 3)), heights[2:7, 1:4])
        # ... or everything, into an array that exists
        out = np.empty((13, 7))
        assert var.read(out=out) is out
        np.testing.assert_array_equal(out, heights)

        np.testing.assert_array_equal(nc.variables["mask"].read(), mask)
        assert nc.variables["mask"].dtype == np.dtype("i1")
        scalar = nc.variables["scalar"].read()
        assert scalar.shape == ()
        assert scalar == 2.5


@needs_netcdf4
@pytest.mark.parametrize("version", [1, 2, 5])
def test_netcdf4_reads_our_files(comm, filename, example, version):
    heights, mask = example
    write_example(filename, comm, version, heights, mask)
    if comm.rank == 0:
        with netCDF4.Dataset(filename) as nc:
            nc.set_auto_mask(False)
            assert nc.data_model == FORMATS[version]
            np.testing.assert_array_equal(nc["heights"][:], heights)
            np.testing.assert_array_equal(nc["mask"][:], mask)
            assert nc["scalar"][...] == 2.5
            assert nc.title == "A test"
            assert nc["heights"].unit == "µm"
            assert nc["heights"].length == 1.5
            assert nc["heights"].count == 3


def test_scipy_reads_our_files(comm, filename, example):
    netcdf_file = pytest.importorskip("scipy.io").netcdf_file
    heights, mask = example
    write_example(filename, comm, 2, heights, mask)
    if comm.rank == 0:
        with netcdf_file(filename, mmap=False) as nc:
            np.testing.assert_array_equal(nc.variables["heights"][:], heights)
            np.testing.assert_array_equal(nc.variables["mask"][:], mask)
            assert nc.title == b"A test"


@needs_netcdf4
@pytest.mark.parametrize("version", [1, 2, 5])
@pytest.mark.parametrize("nb_record_variables", [1, 2])
def test_reads_netcdf4_files_with_records(comm, filename, version,
                                          nb_record_variables):
    rng = np.random.default_rng(1)
    series = rng.random((5, 3))
    if comm.rank == 0:
        with netCDF4.Dataset(filename, "w", format=FORMATS[version]) as nc:
            nc.createDimension("time", None)
            nc.createDimension("x", 3)
            nc.createVariable("fixed", "i4", ("x",))[:] = [5, 6, 7]
            nc.createVariable("letters", "S1", ("x",))[:] = np.array(
                [b"a", b"b", b"c"])
            nc.createVariable("series", "f8", ("time", "x"))[:] = series
            if nb_record_variables > 1:
                # Records of three bytes: padded only with a second variable
                nc.createVariable("flags", "i1", ("time", "x"))[:] = \
                    np.arange(15).reshape(5, 3)
                nc.createVariable("counter", "i2", ("time",))[:] = \
                    np.arange(5)
            nc.number = np.int16(3)
            if version == 5:
                nc.big = np.uint64(2 ** 63 + 1)
    comm.Barrier()

    start, nb_records = slab(comm, 5)
    with NetCDF3File(filename, comm=comm) as nc:
        assert nc.version == version
        assert nc.record_dimension == "time"
        assert nc.dimensions == {"time": 5, "x": 3}
        assert nc.attributes["number"] == 3
        assert nc.attributes["number"].dtype == np.dtype("i2")
        if version == 5:
            assert nc.attributes["big"] == 2 ** 63 + 1
        np.testing.assert_array_equal(nc.variables["fixed"].read(), [5, 6, 7])
        np.testing.assert_array_equal(
            nc.variables["letters"].read(), np.array([b"a", b"b", b"c"]))
        var = nc.variables["series"]
        assert var.is_record
        assert var.shape == (5, 3)
        # The processes read a different number of records
        np.testing.assert_array_equal(
            var.read((start, 1), (nb_records, 2)),
            series[start:start + nb_records, 1:])
        np.testing.assert_array_equal(var.read(), series)
        if nb_record_variables > 1:
            np.testing.assert_array_equal(
                nc.variables["flags"].read(), np.arange(15).reshape(5, 3))
            np.testing.assert_array_equal(
                nc.variables["counter"].read((start,), (nb_records,)),
                np.arange(5)[start:start + nb_records])


def test_window_must_fit(comm, filename, example):
    write_example(filename, comm, 2, *example)
    with NetCDF3File(filename, comm=comm) as nc:
        var = nc.variables["heights"]
        with pytest.raises(ValueError, match="extends beyond"):
            var.read((10, 0), (4, 7))
        with pytest.raises(ValueError, match="dimensions"):
            var.read((0,), (4,))
        with pytest.raises(ValueError, match="`out`"):
            var.read(out=np.empty((13, 7), dtype="f4"))
        # The file is not open for writing
        with pytest.raises(io.UnsupportedOperation):
            var.write(example[0])
        var.read()
    with pytest.raises(ValueError, match="closed"):
        var.read()


def test_invalid_window_on_one_process_raises_on_all(comm, filename, example):
    """A process that left a collective call alone would hang the others"""
    heights, mask = example
    last = comm.rank == comm.size - 1
    with NetCDF3File(filename, "w", comm=comm) as nc:
        nc.create_dimension("x", 13)
        nc.create_dimension("y", 7)
        var = nc.create_variable("heights", "f8", ("x", "y"))
        with pytest.raises(ValueError, match="extends beyond|another process"):
            var.write(heights if last else None, (1, 0) if last else None)
        with pytest.raises(ValueError, match="could not convert|another process"):
            var.write([["a"] * 7] if last else None)
        var.write(heights if last else None)
    comm.Barrier()
    with NetCDF3File(filename, comm=comm) as nc:
        var = nc.variables["heights"]
        with pytest.raises(ValueError, match="extends beyond|another process"):
            var.read((12, 0), (2, 7) if last else (0, 0))
        with pytest.raises(ValueError, match="`out`|another process"):
            var.read(out=np.empty((13, 7), dtype="f4") if last else None)
        read_only = np.empty((13, 7))
        read_only.setflags(write=False)
        with pytest.raises(ValueError, match="`out`|another process"):
            var.read(out=read_only if last else None)
        with pytest.raises((OverflowError, ValueError)):
            var.read((np.inf, 0) if last else None)
        np.testing.assert_array_equal(var.read(), heights)


def test_record_count_without_record_variables(comm_self):
    header = build_header(
        [("t", None), ("x", 3)], {},
        [VariableHeader("a", (1,), {}, nc_type_of("f8"), None)], nb_records=5)[0]
    with NetCDF3File(io.BytesIO(header + bytes(24)), comm=comm_self) as nc:
        assert nc.dimensions == {"t": 5, "x": 3}
        assert nc.record_dimension == "t"


def test_existing_file_is_replaced(comm, filename, example):
    heights, mask = example
    write_example(filename, comm, 2, heights, mask)
    with NetCDF3File(filename, "w", comm=comm) as nc:
        nc.create_dimension("x", 2)
        nc.create_variable("small", "i2", ("x",)).write(
            [1, 2] if comm.rank == 0 else None)
    comm.Barrier()
    with NetCDF3File(filename, comm=comm) as nc:
        assert list(nc.variables) == ["small"]
        np.testing.assert_array_equal(nc.variables["small"].read(), [1, 2])
    # Nothing of the longer file is left
    assert os.path.getsize(filename) == nc.variables["small"].begin + 4


def test_data_that_is_not_written_leaves_a_file_of_full_length(
        comm, filename):
    with NetCDF3File(filename, "w", comm=comm) as nc:
        nc.create_dimension("x", 5)
        nc.create_dimension("y", 3)
        nc.create_variable("a", "f8", ("x", "y"))
        nc.attributes["note"] = "empty"
    comm.Barrier()
    import pathlib
    with NetCDF3File(pathlib.Path(filename), comm=comm) as nc:
        assert nc.attributes == {"note": "empty"}
        assert nc.variables["a"].read().shape == (5, 3)


def test_stream_has_full_length_without_data(comm_self):
    stream = io.BytesIO()
    with NetCDF3File(stream, "w", comm=comm_self) as nc:
        nc.create_dimension("x", 5)
        var = nc.create_variable("a", "f8", "x")
    assert len(stream.getvalue()) == var.begin + 40
    with NetCDF3File(stream, comm=comm_self) as nc:
        assert not nc.variables["a"].read().any()


def test_definitions_end_with_the_first_write(comm_self):
    stream = io.BytesIO()
    with NetCDF3File(stream, "w", comm=comm_self) as nc:
        nc.create_dimension("x", 2)
        with pytest.raises(ValueError, match="exists already"):
            nc.create_dimension("x", 2)
        with pytest.raises(ValueError, match="unknown dimension"):
            nc.create_variable("a", "f8", ("y",))
        with pytest.raises(TypeError, match="no type"):
            nc.create_variable("a", "c16", ("x",))
        with pytest.raises(NotImplementedError):
            nc.create_dimension("time", None)
        var = nc.create_variable("a", "f8", "x")
        with pytest.raises(ValueError, match="exists already"):
            nc.create_variable("a", "f8", "x")
        var.write([1, 2])
        with pytest.raises(io.UnsupportedOperation, match="header"):
            nc.create_dimension("y", 2)
        with pytest.raises(io.UnsupportedOperation):
            var.read()


# ## Missing values


def write_and_read(comm_self, data, attributes, **kwargs):
    stream = io.BytesIO()
    data = np.asarray(data)
    with NetCDF3File(stream, "w", comm=comm_self) as nc:
        nc.create_dimension("x", len(data))
        nc.create_variable("a", data.dtype, "x", attributes).write(data)
    with NetCDF3File(stream, comm=comm_self) as nc:
        return nc.variables["a"].read(**kwargs)


def test_masked_read(comm_self):
    data = np.array([1.0, 2.0, 999.0, 4.0, -5.0, np.nan])

    # Nothing is masked unless asked for
    plain = write_and_read(comm_self, data, {"_FillValue": 999.0})
    assert not isinstance(plain, np.ma.MaskedArray)
    np.testing.assert_array_equal(plain, data)

    def mask(attributes, values=data):
        result = write_and_read(comm_self, values, attributes, masked=True)
        assert isinstance(result, np.ma.MaskedArray)
        np.testing.assert_array_equal(result.data, values)
        return np.ma.getmaskarray(result).tolist()

    assert mask({}) == [False] * 6
    assert mask({"_FillValue": 999.0}) == [False, False, True, False, False, False]
    assert mask({"missing_value": 999.0}) == [False, False, True, False, False, False]
    # Both, and several missing values
    assert mask({"_FillValue": 999.0, "missing_value": [1.0, 4.0]}) == [True, False, True, True, False, False]
    assert mask({"_FillValue": np.nan}) == [False] * 5 + [True]
    assert mask({"valid_min": 0.0}) == [False, False, False, False, True, False]
    assert mask({"valid_max": 100.0}) == [False, False, True, False, False, False]
    assert mask({"valid_range": [0.0, 100.0]}) == [False, False, True, False, True, False]
    # The attribute is compared in the type of the variable (here, an
    # integer attribute of a variable of doubles, as scipy writes it)
    assert mask({"_FillValue": 999}) == [False, False, True, False, False, False]
    # A value that the type cannot hold masks nothing
    assert mask({"missing_value": "none"}) == [False] * 6

    # Without the attribute, the default fill value of the type is an
    # ordinary value
    values = np.array([1, -127, 3], dtype="i1")
    assert mask({}, values) == [False, False, False]
    assert mask({"_FillValue": np.int8(-127)}, values) == [False, True, False]

    # A valid_range takes precedence over valid_min and valid_max
    values = np.array([2.0, 7.0, 12.0])
    assert mask({"valid_range": [0.0, 10.0], "valid_min": 5.0, "valid_max": 20.0}, values) == [False, False, True]
    assert mask({"valid_min": 5.0, "valid_max": 10.0}, values) == [True, False, True]

    # A value that the type of the variable cannot hold masks nothing; it
    # must not wrap around to a value that the data has
    values = np.array([-1, 0, 100], dtype="i1")
    assert mask({"missing_value": np.int16(255)}, values) == [False] * 3
    assert mask({"valid_max": np.int16(300)}, values) == [False] * 3
    assert mask({"_FillValue": 0.5}, values) == [False] * 3
    assert mask({"missing_value": np.int16(100)}, values) == [False, False, True]

    # Character variables have a single character as fill value
    values = np.frombuffer(b"axbx", dtype="S1")
    assert mask({}, values) == [False] * 4
    assert mask({"_FillValue": "x"}, values) == [False, True, False, True]
    assert mask({"_FillValue": "long", "valid_min": 3}, values) == [False] * 4


def test_masked_read_of_a_window_into_out(comm_self, example):
    heights, mask = example
    stream = io.BytesIO()
    with NetCDF3File(stream, "w", comm=comm_self) as nc:
        nc.create_dimension("x", 13)
        nc.create_dimension("y", 7)
        nc.create_variable("heights", "f8", ("x", "y"), {"_FillValue": 1e30}).write(
            np.where(mask, 1e30, heights))
    with NetCDF3File(stream, comm=comm_self) as nc:
        out = np.empty((4, 3))
        result = nc.variables["heights"].read((2, 1), (4, 3), out=out, masked=True)
        assert result.data is out or np.shares_memory(result.data, out)
        np.testing.assert_array_equal(np.ma.getmaskarray(result), mask[2:6, 1:4])
        np.testing.assert_array_equal(result.compressed(), heights[2:6, 1:4][~mask[2:6, 1:4]])


@needs_netcdf4
@pytest.mark.filterwarnings("ignore:.*missing_value")
def test_masked_read_agrees_with_netcdf4(comm_self, tmp_path):
    fn = str(tmp_path / "masked.nc")
    data = np.array([1.0, 2.0, 999.0, 4.0, -5.0])
    with netCDF4.Dataset(fn, "w", format="NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension("x", 5)
        var = nc.createVariable("a", "f8", ("x",), fill_value=999.0)
        var.missing_value = np.array([2.0])
        var.valid_min = 0.0
        var[:] = data
    with netCDF4.Dataset(fn) as nc:
        reference = nc["a"][:]
    with NetCDF3File(fn, comm=comm_self) as nc:
        result = nc.variables["a"].read(masked=True)
    np.testing.assert_array_equal(np.ma.getmaskarray(result), np.ma.getmaskarray(reference))
    assert np.ma.getmaskarray(result).tolist() == [False, True, True, False, True]

    # The precedence of valid_range, and an attribute that the type of the
    # variable cannot hold
    fn = str(tmp_path / "masked2.nc")
    with netCDF4.Dataset(fn, "w", format="NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension("x", 3)
        var = nc.createVariable("a", "f8", ("x",))
        var.valid_range = np.array([0.0, 10.0])
        var.valid_min = 5.0
        var[:] = [2.0, 7.0, 12.0]
        var = nc.createVariable("b", "i1", ("x",))
        var.missing_value = np.int16(255)
        var[:] = [-1, 0, 100]
    for name in ["a", "b"]:
        with netCDF4.Dataset(fn) as nc:
            reference = nc[name][:]
        with NetCDF3File(fn, comm=comm_self) as nc:
            result = nc.variables[name].read(masked=True)
        np.testing.assert_array_equal(np.ma.getmaskarray(result), np.ma.getmaskarray(reference))


# ## Streams


class ShortWriteStream(io.RawIOBase):
    """A stream that accepts at most a few bytes per call"""

    def __init__(self, nb_bytes=7):
        self.data = bytearray()
        self.nb_bytes = nb_bytes

    def writable(self):
        return True

    def write(self, data):
        data = bytes(data)[:self.nb_bytes]
        self.data += data
        return len(data)


class FullStream(io.RawIOBase):
    """A non-blocking raw stream that accepts nothing"""

    def writable(self):
        return True

    def write(self, data):
        return None


class SilentStream:
    """A file-like object whose `write` does not report a count"""

    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data += bytes(data)


def test_stream_with_contents_is_replaced(comm_self):
    stream = io.BytesIO(b"\xff" * 1000)
    with NetCDF3File(stream, "w", comm=comm_self) as nc:
        nc.create_dimension("x", 6)
        a = nc.create_variable("a", "i1", ("x",))
        nc.create_variable("b", "f8", ("x",))
        a.write(np.arange(3, dtype="i1"), (0,))
    # Nothing of the old contents shows where no data was written
    assert b"\xff" not in stream.getvalue()
    with NetCDF3File(stream, comm=comm_self) as nc:
        np.testing.assert_array_equal(nc.variables["b"].read(), np.zeros(6))


def test_streams_that_report_no_count(comm_self):
    def write(stream):
        with NetCDF3File(stream, "w", comm=comm_self) as nc:
            nc.create_dimension("x", 6)
            nc.create_variable("a", "f8", ("x",)).write(np.arange(6.0))

    reference = io.BytesIO()
    write(reference)
    stream = SilentStream()
    write(stream)
    assert bytes(stream.data) == reference.getvalue()
    # ... but a raw stream reports this way that it took nothing
    with pytest.raises(OSError, match="accept"):
        write(FullStream())


def test_stream_with_short_writes(comm_self):
    data = np.arange(60.0).reshape(6, 10)

    def write(stream):
        with NetCDF3File(stream, "w", comm=comm_self) as nc:
            nc.create_dimension("x", 6)
            nc.create_dimension("y", 10)
            nc.create_variable("a", "f8", ("x", "y")).write(data)

    reference = io.BytesIO()
    write(reference)
    stream = ShortWriteStream()
    write(stream)
    assert bytes(stream.data) == reference.getvalue()
    with pytest.raises(OSError, match="accept"):
        write(ShortWriteStream(0))


class OneWayStream(io.RawIOBase):
    """A stream that can only be written from front to back"""

    def __init__(self):
        self.data = bytearray()

    def writable(self):
        return True

    def write(self, data):
        self.data += bytes(data)
        return len(data)


@pytest.mark.parametrize("version", [1, 2, 5])
def test_stream_roundtrip(comm_self, example, version):
    heights, mask = example
    stream = io.BytesIO()
    write_example(stream, comm_self, version, heights, mask)
    # The stream is ours to close
    assert not stream.closed
    with NetCDF3File(stream, comm=comm_self) as nc:
        np.testing.assert_array_equal(nc.variables["heights"].read(), heights)
        np.testing.assert_array_equal(
            nc.variables["mask"].read((3, 2), (4, 4)), mask[3:7, 2:6])
    assert not stream.closed


def test_stream_that_cannot_seek(comm_self, example):
    """Variables that are written front to back need no seek, and the result
    is the same file."""
    heights, mask = example
    seekable = io.BytesIO()
    write_example(seekable, comm_self, 2, heights, mask)

    stream = OneWayStream()
    assert not stream.seekable()
    with NetCDF3File(stream, "w", comm=comm_self, version=2) as nc:
        nc.create_dimension("x", 13)
        nc.create_dimension("y", 7)
        var = nc.create_variable(
            "heights", "f8", ("x", "y"),
            attributes={"unit": "µm", "length": 1.5, "count": 3,
                        "list": [1.0, 2.0], "typed": np.float32(0.5)})
        mask_var = nc.create_variable("mask", "i1", ("x", "y"))
        scalar = nc.create_variable("scalar", "f4")
        nc.attributes["title"] = "A test"
        # Block by block
        for i in range(0, 13, 4):
            var.write(heights[i:i + 4], (i, 0))
        mask_var.write(mask)
        scalar.write(2.5)
    assert bytes(stream.data) == seekable.getvalue()

    # Out of order is an error
    with NetCDF3File(OneWayStream(), "w", comm=comm_self) as nc:
        nc.create_dimension("x", 13)
        var = nc.create_variable("a", "f8", "x")
        with pytest.raises(io.UnsupportedOperation, match="cannot seek"):
            var.write(heights[:5, 0], (8,))
        var.write(heights[:, 0])


def test_stream_needs_a_single_process(comm):
    if comm.size == 1:
        pytest.skip("needs more than one process")
    with pytest.raises(ValueError, match="single process"):
        NetCDF3File(io.BytesIO(), "w", comm=comm)


# ## Format layer


def test_padding_holds_the_fill_value(comm_self):
    def padding(dtype, nb_elements, attributes=None):
        stream = io.BytesIO()
        with NetCDF3File(stream, "w", comm=comm_self) as nc:
            nc.create_dimension("x", nb_elements)
            var = nc.create_variable("a", dtype, "x", attributes)
            var.write(np.zeros(nb_elements))
        return stream.getvalue()[var.begin + var.nbytes:]

    assert padding("i1", 3) == b"\x81"
    assert padding("i1", 1) == b"\x81\x81\x81"
    assert padding("i2", 1) == b"\x80\x01"
    assert padding("S1", 2) == b"\x00\x00"
    assert padding("i2", 1, {"_FillValue": np.int16(-1)}) == b"\xff\xff"
    assert padding("f8", 3) == b""


@needs_netcdf4
@pytest.mark.parametrize("version", [1, 2, 5])
def test_header_is_identical_to_netcdf4(comm_self, tmp_path, version):
    """The netCDF library writes the same bytes for the same contents."""
    rng = np.random.default_rng(3)
    a = rng.random((4, 3))
    b = np.arange(3, dtype="i2")
    fn = str(tmp_path / "reference.nc")
    with netCDF4.Dataset(fn, "w", format=FORMATS[version]) as nc:
        nc.createDimension("x", 4)
        nc.createDimension("y", 3)
        nc.title = "A test"
        var = nc.createVariable("a", "f8", ("x", "y"))
        var.unit = "m"
        var.factor = np.float64(2.5)
        nc.createVariable("b", "i2", ("y",))
        nc["a"][:] = a
        nc["b"][:] = b
    stream = io.BytesIO()
    with NetCDF3File(stream, "w", comm=comm_self, version=version) as nc:
        nc.create_dimension("x", 4)
        nc.create_dimension("y", 3)
        nc.attributes["title"] = "A test"
        var_a = nc.create_variable("a", "f8", ("x", "y"),
                                   {"unit": "m", "factor": 2.5})
        var_b = nc.create_variable("b", "i2", "y")
        var_a.write(a)
        var_b.write(b)
    with open(fn, "rb") as file:
        assert stream.getvalue() == file.read()


def test_version_follows_the_contents():
    def version_of(dimensions, variables, attributes={}, **kwargs):
        return build_header(dimensions, attributes, [
            VariableHeader(name, ids, {}, nc_type_of(dtype), None)
            for name, ids, dtype in variables], **kwargs)[1].version

    assert version_of([("x", 3)], [("a", (0,), "f8")]) == 2
    # Types that only CDF-5 has
    assert version_of([("x", 3)], [("a", (0,), "u2")]) == 5
    assert version_of([("x", 3)], [("a", (0,), "i8")]) == 5
    assert version_of([], [], {"big": 2 ** 40}) == 5
    assert version_of([], [], {"small": 2 ** 20}) == 2
    with pytest.raises(TypeError, match="version 5"):
        version_of([("x", 3)], [("a", (0,), "u2")], version=2)
    with pytest.raises(TypeError, match="version 5"):
        version_of([], [], {"big": np.int64(1)}, version=1)

    # 20000 x 30000 doubles are 4.8 GB: fine as the last variable of CDF-2
    large = [("x", 20000), ("y", 30000)]
    assert version_of(large, [("a", (0,), "f8"), ("b", (0, 1), "f8")]) == 2
    # ... but not before another one
    assert version_of(large, [("b", (0, 1), "f8"), ("a", (0,), "f8")]) == 5
    with pytest.raises(ValueError, match="4 GiB"):
        version_of(large, [("b", (0, 1), "f8"), ("a", (0,), "f8")], version=2)
    # Nor with record variables behind it
    records = large + [("t", None)]
    assert version_of(records, [("b", (0, 1), "f8"), ("r", (2,), "f8")]) == 5
    with pytest.raises(ValueError, match="4 GiB"):
        version_of(records, [("b", (0, 1), "f8"), ("r", (2,), "f8")], version=2)
    # A record of 4 GiB or more
    assert version_of(records, [("r", (2, 0, 1), "f8")]) == 5
    with pytest.raises(ValueError, match="4 GiB"):
        version_of(records, [("r", (2, 0, 1), "f8")], version=2)
    # A length of zero is how the file marks the record dimension
    with pytest.raises(ValueError, match="positive"):
        version_of([("x", 0)], [("a", (0,), "f8")])
    # CDF-1 cannot address data beyond 2 GiB
    with pytest.raises(ValueError, match="2 GiB"):
        version_of(large, [("b", (0, 1), "i4"), ("a", (0,), "f8")], version=1)


def test_size_field_of_large_variables():
    """A variable of 2 GiB to 4 GiB has its size in the header as an
    unsigned number; beyond, the size is marked as unknown."""
    def vsize(nx, ny):
        data, header = build_header(
            [("x", nx), ("y", ny)], {},
            [VariableHeader("a", (0, 1), {}, nc_type_of("f8"), None)])
        assert header.version == 2
        # The header ends with the size (4 bytes) and the offset (8 bytes)
        size, begin = struct.unpack(">IQ", data[-12:])
        assert begin == len(data) == header.variables[0].begin
        # ... and reads back
        position = [0]

        def read(nb_bytes):
            position[0] += nb_bytes
            return data[position[0] - nb_bytes:position[0]]

        assert parse_header(read) == header
        return size

    assert vsize(10, 10) == 800
    assert vsize(20000, 20000) == 3200000000
    assert vsize(20000, 30000) == 2 ** 32 - 1


def test_large_variables(comm, filename):
    """Variables beyond 2 GiB and 4 GiB, as sparse files: only a few rows
    are written."""
    nx, ny = 20000, 30000
    # All processes take the decision of the first: the file is shared
    free = shutil.disk_usage(".").free if comm.rank == 0 else None
    if comm.bcast(free, root=0) < 2 ** 30:
        pytest.skip("not enough disk space")
    rng = np.random.default_rng(5)
    rows = rng.random((2, ny))
    start, nb_rows = slab(comm, 2)
    with NetCDF3File(filename, "w", comm=comm) as nc:
        nc.create_dimension("x", nx)
        nc.create_dimension("y", ny)
        first = nc.create_variable("first", "f8", ("x", "y"))
        last = nc.create_variable("last", "f8", ("x", "y"))
        # The last rows of both variables
        first.write(rows[start:start + nb_rows], (nx - 2 + start, 0))
        last.write(-rows[start:start + nb_rows], (nx - 2 + start, 0))
        # Two variables of 4.8 GB need CDF-5
        assert nc.version == 5
    comm.Barrier()
    assert os.path.getsize(filename) > 2 * 8 * nx * ny
    with NetCDF3File(filename, comm=comm) as nc:
        first = nc.variables["first"]
        last = nc.variables["last"]
        assert last.begin - first.begin == 8 * nx * ny
        np.testing.assert_array_equal(
            first.read((nx - 2 + start, 0), (nb_rows, ny)),
            rows[start:start + nb_rows])
        np.testing.assert_array_equal(
            last.read((nx - 2, ny - 5), (2, 5)), -rows[:, -5:])
        # What was not written reads as zero
        assert not first.read((nx // 2, 0), (1, ny)).any()


# ## Files that are not NetCDF, or damaged


def test_not_a_netcdf_file(comm_self):
    with pytest.raises(NotNetCDFError, match="does not start with 'CDF'"):
        NetCDF3File(io.BytesIO(b"\x93NUMPY and more"), comm=comm_self)
    # Also an error of the kind that `mpi_open` expects
    with pytest.raises(MPIFileTypeError):
        NetCDF3File(io.BytesIO(b"\x93NUMPY and more"), comm=comm_self)
    with pytest.raises(NotNetCDFError, match="HDF5"):
        NetCDF3File(io.BytesIO(b"\x89HDF\r\n\x1a\n" + bytes(100)),
                    comm=comm_self)
    with pytest.raises(NotNetCDFError, match="Unknown version"):
        NetCDF3File(io.BytesIO(b"CDF\x03" + bytes(100)), comm=comm_self)
    with pytest.raises(TruncatedFileError):
        NetCDF3File(io.BytesIO(b""), comm=comm_self)


def test_truncated_file(comm_self, example):
    stream = io.BytesIO()
    write_example(stream, comm_self, 2, *example)
    data = stream.getvalue()
    with NetCDF3File(io.BytesIO(data), comm=comm_self) as nc:
        begin = nc.variables["heights"].begin
    with pytest.raises(TruncatedFileError, match="within its header"):
        NetCDF3File(io.BytesIO(data[:begin - 10]), comm=comm_self)
    with pytest.raises(TruncatedFileError, match="'heights' extends"):
        NetCDF3File(io.BytesIO(data[:begin + 100]), comm=comm_self)


def test_file_is_closed_on_error(comm, filename):
    """A file that fails to parse is closed again (no MPI file is leaked)."""
    if comm.rank == 0:
        with open(filename, "wb") as file:
            file.write(b"not a NetCDF file")
    comm.Barrier()
    with pytest.raises(NotNetCDFError):
        NetCDF3File(filename, comm=comm)
