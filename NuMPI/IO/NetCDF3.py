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
MPI-parallel reading and writing of NetCDF files in the classic format
(NetCDF-3): CDF-1, CDF-2 (64-bit offsets) and CDF-5 (64-bit data).

The module has two layers. The *format layer* turns the header of a file into
a description of its dimensions, attributes and variables, and back
(`parse_header`, `build_header`). It knows where the data of each variable
starts and does not touch the data. The *data layer* (`Variable.read`,
`Variable.write`) transfers a rectangular window of a variable through
`MPI.File` with a subarray file view. A window is the subdomain of an MPI
process, or a block of a file that a single process works through piece by
piece, so that an array never has to be in memory as a whole.

Files are addressed by name or as a Python stream (a file-like object).
Streams are served by NuMPI's MPI stub, whether or not mpi4py is installed,
and are limited to a communicator with a single process. Reading needs a
stream that can seek. Writing does not, as long as the variables are written
front to back.

Sizes are computed from the dimensions and never taken from the `vsize`
field of the header, which cannot hold the size of a variable of 4 GiB or
more.
"""

import os
import struct
import sys
from collections import namedtuple
from io import UnsupportedOperation

import numpy as np

from .. import MPI, MPIStub
from .common import MPIFileTypeError

# Tags of the header
_ZERO = 0
_NC_DIMENSION = 10
_NC_VARIABLE = 11
_NC_ATTRIBUTE = 12

# External data types by their code in the file. Codes above 6 only exist in
# CDF-5 files.
_NC_CHAR = 2
_NC_INT = 4
_NC_DOUBLE = 6
_NC_INT64 = 10
_DTYPE_OF_NC_TYPE = {
    1: np.dtype(">i1"),
    2: np.dtype("S1"),
    3: np.dtype(">i2"),
    4: np.dtype(">i4"),
    5: np.dtype(">f4"),
    6: np.dtype(">f8"),
    7: np.dtype(">u1"),
    8: np.dtype(">u2"),
    9: np.dtype(">u4"),
    10: np.dtype(">i8"),
    11: np.dtype(">u8"),
}
_NC_TYPE_OF_KIND = {
    ("i", 1): 1, ("b", 1): 1, ("S", 1): 2, ("i", 2): 3, ("i", 4): 4,
    ("f", 4): 5, ("f", 8): 6, ("u", 1): 7, ("u", 2): 8, ("u", 4): 9,
    ("i", 8): 10, ("u", 8): 11,
}

# Default fill values of the classic data types (netcdf.h); they pad a
# variable to a multiple of four bytes
_DEFAULT_FILL = {
    1: np.int8(-127), 2: b"\x00", 3: np.int16(-32767),
    4: np.int32(-2147483647), 5: np.float32(9.9692099683868690e+36),
    6: np.float64(9.9692099683868690e+36), 7: np.uint8(255),
    8: np.uint16(65535), 9: np.uint32(4294967295),
    10: np.int64(-9223372036854775806),
    11: np.uint64(18446744073709551614),
}

# The number of records of a file that was not closed properly
_STREAMING = {1: 2 ** 32 - 1, 2: 2 ** 32 - 1, 5: 2 ** 64 - 1}
# Largest value of the `vsize` field of CDF-1 and CDF-2. A larger variable is
# marked with 2^32 - 1; readers compute its size from the dimensions.
_MAX_VSIZE = 2 ** 32 - 4

_HEADER_CHUNK = 2 ** 16


class NetCDFError(Exception):
    """Base class of the errors of this module."""


class NotNetCDFError(NetCDFError, MPIFileTypeError):
    """The file is not a NetCDF file in the classic format."""


class TruncatedFileError(NetCDFError):
    """The file ends before its header or its data does."""


VariableHeader = namedtuple(
    "VariableHeader", "name dimension_ids attributes nc_type begin")
"""A variable as described by the header: its name, the indices of its
dimensions, its attributes, the code of its external type and the offset of
its data in the file."""

Header = namedtuple(
    "Header", "version nb_records dimensions attributes variables size")
"""The header of a file: `dimensions` is a list of (name, length) with
length `None` for the record dimension, `attributes` a dictionary,
`variables` a list of `VariableHeader` and `size` the length of the header in
bytes. `nb_records` is `None` if the file does not say."""


def _padding(nb_bytes):
    """Number of bytes that fill `nb_bytes` up to a multiple of four."""
    return -nb_bytes % 4


def nc_type_of(dtype):
    """Code of the external NetCDF type that holds data of type `dtype`."""
    dtype = np.dtype(dtype)
    try:
        return _NC_TYPE_OF_KIND[dtype.kind, dtype.itemsize]
    except KeyError:
        raise TypeError(
            f"The NetCDF classic format has no type for data of type "
            f"'{dtype}'.") from None


# ## Format layer: reading


class _Parser:
    """Decodes the items of a header from `read(nb_bytes)`."""

    def __init__(self, read):
        self._read = read
        magic = read(4)
        if magic[:3] != b"CDF":
            if magic[:4] == b"\x89HDF":
                raise NotNetCDFError(
                    "This is an HDF5 file (NetCDF-4), not a NetCDF file in "
                    "the classic format.")
            raise NotNetCDFError(
                "The file does not start with 'CDF'; it is not a NetCDF "
                "file in the classic format.")
        self.version = magic[3]
        if self.version not in (1, 2, 5):
            raise NotNetCDFError(
                f"Unknown version {self.version} of the NetCDF classic "
                f"format.")
        # Counts and sizes have 64 bits in CDF-5, offsets in CDF-2 and CDF-5
        self._count = ">Q" if self.version == 5 else ">I"
        self._offset = ">I" if self.version == 1 else ">Q"

    def _unpack(self, fmt):
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))[0]

    def count(self):
        return self._unpack(self._count)

    def offset(self):
        return self._unpack(self._offset)

    def tag(self):
        return self._unpack(">I")

    def name(self):
        nb_bytes = self.count()
        name = self._read(nb_bytes)
        self._read(_padding(nb_bytes))
        return name.decode("utf-8", errors="replace")

    def list(self, expected_tag, what):
        """Number of entries of a list of the header"""
        tag = self.tag()
        nb_entries = self.count()
        if tag != expected_tag and not (tag == _ZERO and nb_entries == 0):
            raise NotNetCDFError(
                f"The header is damaged: expected the list of {what}, but "
                f"found tag {tag}.")
        return nb_entries

    def attributes(self):
        attributes = {}
        for _ in range(self.list(_NC_ATTRIBUTE, "attributes")):
            name = self.name()
            dtype = self.dtype(self.tag())
            nb_elements = self.count()
            nb_bytes = nb_elements * dtype.itemsize
            values = self._read(nb_bytes)
            self._read(_padding(nb_bytes))
            attributes[name] = _decode_attribute(values, dtype)
        return attributes

    def dtype(self, nc_type):
        if nc_type not in _DTYPE_OF_NC_TYPE or (
                nc_type > 6 and self.version != 5):
            raise NotNetCDFError(
                f"The header is damaged: {nc_type} is not a data type of "
                f"CDF-{self.version}.")
        return _DTYPE_OF_NC_TYPE[nc_type]


def _decode_attribute(values, dtype):
    if dtype.kind == "S":
        try:
            return values.decode("utf-8")
        except UnicodeDecodeError:
            return values
    values = np.frombuffer(values, dtype=dtype).astype(dtype.newbyteorder("="))
    if len(values) == 1:
        return values[0]
    return values


def parse_header(read):
    """
    Parse the header of a NetCDF file in the classic format.

    Parameters
    ----------
    read : callable
        `read(nb_bytes)` returns the next `nb_bytes` bytes of the file,
        starting at its beginning.

    Returns
    -------
    header : Header
        Contents of the header.
    """
    consumed = [0]

    def counting_read(nb_bytes):
        data = read(nb_bytes)
        if len(data) != nb_bytes:
            raise TruncatedFileError("The file ends within its header.")
        consumed[0] += nb_bytes
        return data

    parser = _Parser(counting_read)
    nb_records = parser.count()
    if nb_records == _STREAMING[parser.version]:
        nb_records = None

    dimensions = []
    for _ in range(parser.list(_NC_DIMENSION, "dimensions")):
        name = parser.name()
        length = parser.count()
        # A length of zero marks the record dimension
        dimensions.append((name, length if length != 0 else None))

    attributes = parser.attributes()

    variables = []
    for _ in range(parser.list(_NC_VARIABLE, "variables")):
        name = parser.name()
        dimension_ids = tuple(parser.count() for _ in range(parser.count()))
        if any(i >= len(dimensions) for i in dimension_ids):
            raise NotNetCDFError(
                f"The header is damaged: variable '{name}' refers to a "
                f"dimension that does not exist.")
        variable_attributes = parser.attributes()
        nc_type = parser.tag()
        parser.dtype(nc_type)
        parser.count()  # vsize; sizes follow from the dimensions
        begin = parser.offset()
        variables.append(VariableHeader(
            name, dimension_ids, variable_attributes, nc_type, begin))

    return Header(parser.version, nb_records, dimensions, attributes,
                  variables, consumed[0])


# ## Format layer: writing


def _encode_attribute(value):
    """Returns the type code and the big-endian array of an attribute."""
    if isinstance(value, str):
        value = value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return _NC_CHAR, np.frombuffer(bytes(value), dtype="S1")
    if isinstance(value, (np.ndarray, np.generic)):
        # A typed value keeps its type
        values = np.atleast_1d(value)
        if values.dtype.kind in "SU":
            return _encode_attribute("".join(
                v.decode("utf-8") if isinstance(v, bytes) else v
                for v in values.ravel().tolist()))
    else:
        # Python numbers: integers are NC_INT where they fit, floating-point
        # numbers NC_DOUBLE
        values = np.atleast_1d(np.asarray(value))
        if values.dtype.kind in "SUO":
            raise TypeError(
                f"Cannot store the attribute value {value!r} in a NetCDF "
                f"file.")
        if values.dtype.kind in "iu" and values.size > 0 \
                and -2 ** 31 <= values.min() and values.max() < 2 ** 31:
            values = values.astype(np.int32)
    nc_type = nc_type_of(values.dtype)
    return nc_type, values.ravel().astype(_DTYPE_OF_NC_TYPE[nc_type])


def _needs_cdf5(dimensions, attributes, variables):
    """Whether the contents need the CDF-5 format: types that the older
    formats lack, or a variable of 4 GiB or more. The older formats allow
    that size only for the last variable of a file without record
    variables."""
    nc_types = [v.nc_type for v in variables]
    for attrs in [attributes] + [v.attributes for v in variables]:
        nc_types += [_encode_attribute(value)[0] for value in attrs.values()]
    if any(nc_type > 6 for nc_type in nc_types):
        return True
    if any(length is not None and length >= 2 ** 32
           for _, length in dimensions):
        return True
    sizes = [_data_size(v, dimensions) for v in variables
             if not _is_record(v, dimensions)]
    records = [_data_size(v, dimensions) for v in variables
               if _is_record(v, dimensions)]
    if not records:
        sizes = sizes[:-1]
    return any(size > _MAX_VSIZE for size in sizes + records)


def _is_record(variable, dimensions):
    return len(variable.dimension_ids) > 0 \
        and dimensions[variable.dimension_ids[0]][1] is None


def _data_size(variable, dimensions):
    """Bytes of the data of a variable (of one record of a record variable),
    without padding."""
    nb_elements = 1
    for i in variable.dimension_ids:
        if dimensions[i][1] is not None:
            nb_elements *= dimensions[i][1]
    return nb_elements * _DTYPE_OF_NC_TYPE[variable.nc_type].itemsize


def build_header(dimensions, attributes, variables, version=None,
                 nb_records=0):
    """
    Build the header of a NetCDF file in the classic format and lay out the
    data: variables follow the header in the order given, each padded to a
    multiple of four bytes, with the record variables at the end.

    Parameters
    ----------
    dimensions : list of (str, int or None)
        Names and lengths of the dimensions; `None` is the record dimension.
    attributes : dict
        Global attributes.
    variables : list of VariableHeader
        The variables. The `begin` of each is ignored and computed here.
    version : int, optional
        1 (CDF-1), 2 (CDF-2, 64-bit offsets) or 5 (CDF-5, 64-bit data). By
        default CDF-2, and CDF-5 only when the contents require it.
    nb_records : int, optional
        Number of records. (Default: 0)

    Returns
    -------
    data : bytes
        The header.
    header : Header
        Its contents, with the `begin` of each variable set.
    """
    if version is None:
        version = 5 if _needs_cdf5(dimensions, attributes, variables) else 2
    if version not in (1, 2, 5):
        raise ValueError("The version of the format must be 1, 2 or 5.")
    count = ">Q" if version == 5 else ">I"
    offset = ">I" if version == 1 else ">Q"

    def pack_count(value):
        try:
            return struct.pack(count, value)
        except struct.error:
            raise ValueError(
                f"{value} is too large for CDF-{version}; use version 5 of "
                f"the format.") from None

    def pack_name(name):
        name = name.encode("utf-8")
        return pack_count(len(name)) + name + bytes(_padding(len(name)))

    def pack_list(tag, entries):
        if len(entries) == 0:
            return struct.pack(">I", _ZERO) + pack_count(0)
        return struct.pack(">I", tag) + pack_count(len(entries)) \
            + b"".join(entries)

    def pack_attributes(attrs):
        entries = []
        for name, value in attrs.items():
            nc_type, values = _encode_attribute(value)
            if nc_type > 6 and version != 5:
                raise TypeError(
                    f"Attribute '{name}' has type '{values.dtype}', which "
                    f"only version 5 of the format can store.")
            values = values.tobytes()
            entries.append(
                pack_name(name) + struct.pack(">I", nc_type)
                + pack_count(len(values) // _DTYPE_OF_NC_TYPE[nc_type].itemsize)
                + values + bytes(_padding(len(values))))
        return pack_list(_NC_ATTRIBUTE, entries)

    if sum(length is None for _, length in dimensions) > 1:
        raise ValueError("A file has at most one record dimension.")
    for name, length in dimensions:
        # A length of zero in the file marks the record dimension
        if length is not None and length <= 0:
            raise ValueError(
                f"Dimension '{name}' has length {length}; the length of a "
                f"dimension must be positive.")

    fixed = [v for v in variables if not _is_record(v, dimensions)]
    records = [v for v in variables if _is_record(v, dimensions)]
    for variable in variables:
        if any(dimensions[i][1] is None for i in variable.dimension_ids[1:]):
            raise ValueError(
                f"Variable '{variable.name}': the record dimension must be "
                f"the first dimension.")
        if variable.nc_type > 6 and version != 5:
            raise TypeError(
                f"Variable '{variable.name}' has type "
                f"'{_DTYPE_OF_NC_TYPE[variable.nc_type]}', which only "
                f"version 5 of the format can store.")

    def pack_header(begins):
        entries = []
        for variable in variables:
            size = _data_size(variable, dimensions)
            vsize = size + _padding(size)
            if version != 5 and vsize > _MAX_VSIZE:
                vsize = 2 ** 32 - 1
            try:
                if version == 1 and begins[variable.name] >= 2 ** 31:
                    raise struct.error
                begin = struct.pack(offset, begins[variable.name])
            except struct.error:
                raise ValueError(
                    f"The data of variable '{variable.name}' starts beyond "
                    f"2 GiB, which CDF-1 cannot address; use version 2 or 5 "
                    f"of the format.") from None
            entries.append(
                pack_name(variable.name)
                + pack_count(len(variable.dimension_ids))
                + b"".join(pack_count(i) for i in variable.dimension_ids)
                + pack_attributes(variable.attributes)
                + struct.pack(">I", variable.nc_type) + pack_count(vsize)
                + begin)
        return b"CDF" + bytes([version]) + pack_count(nb_records) \
            + pack_list(_NC_DIMENSION, [
                pack_name(name) + pack_count(length or 0)
                for name, length in dimensions]) \
            + pack_attributes(attributes) \
            + pack_list(_NC_VARIABLE, entries)

    # The length of the header does not depend on the offsets
    begin = len(pack_header({v.name: 0 for v in variables}))
    begins = {}
    for i, variable in enumerate(fixed + records):
        begins[variable.name] = begin
        size = _data_size(variable, dimensions)
        if version != 5 and size > _MAX_VSIZE and (
                records or i < len(fixed) - 1):
            raise ValueError(
                f"Variable '{variable.name}' has 4 GiB or more of data. "
                f"CDF-{version} allows this only for the last variable of a "
                f"file without record variables; use version 5 of the "
                f"format.")
        if not (len(records) == 1 and variable in records):
            # A single record variable is not padded
            size += _padding(size)
        begin += size

    data = pack_header(begins)
    return data, Header(
        version, nb_records, list(dimensions), dict(attributes),
        [v._replace(begin=begins[v.name]) for v in variables], len(data))


# ## Data layer


class Variable:
    """
    A variable of a NetCDF file. Obtained from `NetCDF3File.variables` or
    `NetCDF3File.create_variable`.

    Attributes
    ----------
    name : str
        Name of the variable.
    dimensions : tuple of str
        Names of its dimensions.
    shape : tuple of int
        Its shape. The first entry of a record variable is the number of
        records.
    dtype : numpy.dtype
        Type of the data as `read` returns it (native byte order).
    attributes : dict
        Attributes of the variable.
    begin : int
        Offset of the data in the file.
    is_record : bool
        Whether the variable has the record dimension.
    """

    def __init__(self, file, name, dimension_ids, nc_type, attributes):
        self._file = file
        self.name = name
        self._dimension_ids = tuple(dimension_ids)
        self._nc_type = nc_type
        self.attributes = attributes
        self.begin = None

    def _header(self):
        return VariableHeader(self.name, self._dimension_ids, self.attributes,
                              self._nc_type, self.begin)

    @property
    def dimensions(self):
        return tuple(self._file._dimensions[i][0]
                     for i in self._dimension_ids)

    @property
    def is_record(self):
        return _is_record(self._header(), self._file._dimensions)

    @property
    def shape(self):
        return tuple(
            self._file.nb_records if length is None else length
            for length in (self._file._dimensions[i][1]
                           for i in self._dimension_ids))

    @property
    def dtype(self):
        return _DTYPE_OF_NC_TYPE[self._nc_type].newbyteorder("=")

    @property
    def nbytes(self):
        """Size of the data of the variable in bytes."""
        return int(np.prod(self.shape, dtype=object)) * self.dtype.itemsize

    @property
    def fill_value(self):
        """The value that marks missing data: the attribute `_FillValue` or,
        without it, `missing_value`. `None` if the variable has neither."""
        for name in ["_FillValue", "missing_value"]:
            if name in self.attributes:
                return self.attributes[name]
        return None

    def __repr__(self):
        return (f"<Variable '{self.name}' {self.dtype} "
                f"{dict(zip(self.dimensions, self.shape))}>")

    def _window(self, subdomain_locations, nb_subdomain_grid_pts):
        shape = self.shape
        if subdomain_locations is None:
            subdomain_locations = (0,) * len(shape)
        subdomain_locations = tuple(int(i) for i in subdomain_locations)
        if nb_subdomain_grid_pts is None:
            nb_subdomain_grid_pts = tuple(
                n - i for n, i in zip(shape, subdomain_locations))
        nb_subdomain_grid_pts = tuple(int(n) for n in nb_subdomain_grid_pts)
        if len(subdomain_locations) != len(shape) \
                or len(nb_subdomain_grid_pts) != len(shape):
            raise ValueError(
                f"Variable '{self.name}' has {len(shape)} dimensions; the "
                f"window must have as many.")
        if any(i < 0 or n < 0 or i + n > s for i, n, s in zip(
                subdomain_locations, nb_subdomain_grid_pts, shape)):
            raise ValueError(
                f"The window (location={subdomain_locations}, "
                f"size={nb_subdomain_grid_pts}) extends beyond variable "
                f"'{self.name}' of shape {shape}.")
        return subdomain_locations, nb_subdomain_grid_pts

    def _transfer(self, data, begin, shape, starts, write):
        """Read or write the window of `data.shape` at `starts` of an array
        of `shape` that is stored at offset `begin`. `data` is contiguous."""
        mpi = self._file._mpi
        file = self._file._mpi_file
        # MPI I/O copies bytes; the buffer is declared in a type MPI knows
        native = np.dtype(f"u{data.dtype.itemsize}") \
            if data.dtype.kind == "S" else data.dtype.newbyteorder("=")
        buffer = data.view(native).reshape(-1)
        etype = mpi._typedict[native.char]
        if data.size == 0:
            filetype = etype.Create_contiguous(0)
        elif len(shape) == 0:
            filetype = etype.Create_contiguous(1)
        else:
            filetype = etype.Create_subarray(
                list(shape), list(data.shape), list(starts), mpi.ORDER_C)
        filetype.Commit()
        try:
            file.Set_view(begin, etype, filetype)
            if write:
                file.Write_all(buffer)
            else:
                file.Read_all(buffer)
        finally:
            filetype.Free()

    def _missing(self, data):
        """Mask of the values of `data` that the attributes of the variable
        declare missing; `None` if there are none."""
        is_char = data.dtype.kind == "S"
        mask = None

        def combine(condition):
            nonlocal mask
            mask = condition if mask is None else mask | condition

        def values(name):
            # Attributes are compared in the type of the variable
            value = self.attributes.get(name)
            if value is None:
                return []
            if isinstance(value, (str, bytes)) or is_char:
                # A character variable has a single character as fill value
                if isinstance(value, str):
                    value = value.encode("latin-1", errors="replace")
                if is_char and isinstance(value, bytes) and len(value) == 1:
                    return [value]
                return []
            value = np.atleast_1d(value)
            try:
                with np.errstate(all="ignore"):
                    converted = value.astype(data.dtype)
            except (TypeError, ValueError, OverflowError):
                return []
            if data.dtype.kind in "iu" and not np.array_equal(
                    converted.astype(np.float64) if value.dtype.kind == "f"
                    else converted, value):
                # The type of the variable cannot hold the value (the
                # conversion wrapped around or truncated), so no data has it
                return []
            return converted.tolist()

        for name in ["_FillValue", "missing_value"]:
            for value in values(name):
                if value != value:
                    combine(np.isnan(data))
                else:
                    combine(data == value)
        if is_char:
            valid_min = valid_max = []
        else:
            # A valid_range takes precedence over valid_min and valid_max
            valid_range = values("valid_range")
            if len(valid_range) == 2:
                valid_min, valid_max = valid_range[:1], valid_range[1:]
            else:
                valid_min, valid_max = values("valid_min"), values("valid_max")
        if valid_min:
            combine(data < valid_min[0])
        if valid_max:
            combine(data > valid_max[0])
        if mask is not None and not mask.any():
            mask = None
        return mask

    def read(self, subdomain_locations=None, nb_subdomain_grid_pts=None,
             out=None, masked=False):
        """
        Read the variable, or a rectangular window of it. The call is
        collective: every process of the communicator must make it, each
        with its own window. Windows may overlap, leave gaps or be empty.

        Parameters
        ----------
        subdomain_locations : sequence of int, optional
            Index of the first element of the window along each dimension.
            (Default: the origin)
        nb_subdomain_grid_pts : sequence of int, optional
            Shape of the window. (Default: up to the end of the variable)
        out : numpy.ndarray, optional
            C-contiguous array of the shape of the window and of type
            `dtype` that receives the data.

        masked : bool, optional
            Return a masked array in which missing values are masked. A
            value is missing if it equals the attribute `_FillValue` or (one
            of the values of) `missing_value`, or lies outside `valid_min`,
            `valid_max` or `valid_range`. These are the rules of the
            netCDF4 package, with one exception: without `_FillValue`, the
            default fill value of the type masks nothing. (Default: False)

        Returns
        -------
        data : numpy.ndarray or numpy.ma.MaskedArray
            The data in native byte order. The values are as stored; they
            are not scaled by `scale_factor` and `add_offset`. With `masked`
            always a masked array, also if no value is missing.
        """
        self._file._check_open("r")
        error = None
        try:
            starts, subshape = self._window(
                subdomain_locations, nb_subdomain_grid_pts)
            if out is None:
                out = np.empty(subshape, dtype=self.dtype)
            elif out.shape != subshape or out.dtype != self.dtype \
                    or not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError(
                    f"`out` must be a writeable, C-contiguous array of shape "
                    f"{subshape} and type '{self.dtype}'.")
        except (TypeError, ValueError, OverflowError) as exc:
            error = exc
        self._file._raise_on_all_processes(error)
        shape = self.shape
        if self.is_record:
            # Records of all record variables interleave in the file
            record_size = self._file._record_size
            nb_transfers = self._file._max_over_processes(subshape[0])
            for i in range(nb_transfers):
                if i < subshape[0]:
                    self._transfer(
                        out[i:i + 1].reshape(subshape[1:]),
                        self.begin + (starts[0] + i) * record_size,
                        shape[1:], starts[1:], write=False)
                else:
                    # Another process still has records to read
                    self._transfer(np.empty(0, dtype=self.dtype), self.begin,
                                   shape[1:], starts[1:], write=False)
        else:
            self._transfer(out, self.begin, shape, starts, write=False)
        if sys.byteorder == "little" and out.dtype.itemsize > 1:
            out.byteswap(inplace=True)
        if masked:
            mask = self._missing(out)
            return np.ma.masked_array(
                out, mask=np.ma.nomask if mask is None else mask)
        return out

    def write(self, data, subdomain_locations=None):
        """
        Write a rectangular window of the variable. The call is collective:
        every process of the communicator must make it, each with its own
        window (which may be empty). The windows of the processes must not
        overlap.

        The data is converted to the byte order of the file in a temporary
        copy of the size of the window. To bound the memory, write a large
        array in several calls, block by block.

        Parameters
        ----------
        data : array_like or None
            Data of the window; its shape is the shape of the window. `None`
            for a process that has nothing to write (for a scalar variable,
            that is every process but one).
        subdomain_locations : sequence of int, optional
            Index of the first element of the window along each dimension.
            (Default: the origin)
        """
        self._file._check_open("w")
        self._file.end_define()
        if self.is_record:
            raise NotImplementedError(
                "Writing record variables is not supported.")
        external = _DTYPE_OF_NC_TYPE[self._nc_type]
        shape = self.shape
        error = None
        try:
            if data is None:
                # This process takes part in the call but has nothing to
                # write
                data = np.empty(0, dtype=external)
                starts = subshape = (0,) * len(shape)
            else:
                data = np.ascontiguousarray(data, dtype=external)
                if len(shape) == 0:
                    # `ascontiguousarray` returns at least one dimension
                    data = data.reshape(())
                starts, subshape = self._window(
                    subdomain_locations, data.shape)
        except (TypeError, ValueError, OverflowError) as exc:
            error = exc
        self._file._raise_on_all_processes(error)
        self._transfer(data, self.begin, shape, starts, write=True)

        # The window that holds the last element is followed by the padding
        nb_bytes = self.nbytes
        holds_end = data.size > 0 and all(
            i + n == s for i, n, s in zip(starts, subshape, shape))
        if _padding(nb_bytes) > 0 \
                and self._file._max_over_processes(int(holds_end)):
            fill = self.attributes.get(
                "_FillValue", _DEFAULT_FILL[self._nc_type])
            fill = np.asarray(fill).astype(external).tobytes()
            if len(fill) != external.itemsize:
                fill = np.asarray(
                    _DEFAULT_FILL[self._nc_type]).astype(external).tobytes()
            self._file._write_bytes(
                self.begin + nb_bytes,
                (fill * 4)[:_padding(nb_bytes)])


class NetCDF3File:
    """
    A NetCDF file in the classic format (CDF-1, CDF-2 or CDF-5), read or
    written through MPI I/O.

    Reading::

        with NetCDF3File("data.nc", comm=comm) as nc:
            heights = nc.variables["heights"]
            data = heights.read(subdomain_locations, nb_subdomain_grid_pts)

    Writing: define the contents, then write the data, as a whole or window
    by window::

        with NetCDF3File("data.nc", "w", comm=comm) as nc:
            nc.create_dimension("x", nx)
            nc.create_dimension("y", ny)
            heights = nc.create_variable(
                "heights", "f8", ("x", "y"), attributes={"unit": "m"})
            nc.attributes["title"] = "A rough surface"
            heights.write(data, subdomain_locations)

    Definitions and attributes are final once the first data is written
    (or `end_define` is called), because the header that holds them is
    written before the data.

    Parameters
    ----------
    fn : str, path or file-like object
        Name of the file, or a binary stream. A stream is not closed when
        this object is, and it requires a communicator with one process.
    mode : str, optional
        'r' for reading or 'w' for writing. (Default: 'r')
    comm : MPI communicator, optional
        Communicator whose processes share the file.
        (Default: `MPI.COMM_WORLD`)
    version : int, optional
        Version of the format of a file that is written: 1 (CDF-1), 2 (CDF-2,
        64-bit offsets) or 5 (CDF-5, 64-bit data). By default CDF-2, and
        CDF-5 only for contents that need it: unsigned and 64-bit integers,
        or a variable of 4 GiB or more that is not the last one.

    Attributes
    ----------
    dimensions : dict
        Lengths of the dimensions by name. The length of the record
        dimension is the number of records.
    attributes : dict
        Global attributes.
    variables : dict
        The variables (`Variable`) by name.
    version : int
        Version of the format. `None` until the header of a new file is
        written, unless specified.
    """

    def __init__(self, fn, mode="r", comm=MPI.COMM_WORLD, version=None):
        if mode not in ("r", "w"):
            raise ValueError("Mode must be 'r' or 'w'.")
        self._mode = mode
        self.version = version
        self._dimensions = []
        self.attributes = {}
        self.variables = {}
        self.nb_records = 0
        self._defining = mode == "w"
        self._mpi_file = None

        self._is_stream = hasattr(fn, "read") or hasattr(fn, "write")
        if self._is_stream:
            if comm.Get_size() > 1:
                raise ValueError(
                    "A stream can only be used with a communicator that has "
                    "a single process; pass a file name for parallel I/O.")
            # Python streams go through the stub, also when mpi4py is there
            self._mpi = MPIStub
            self._comm = MPIStub.COMM_SELF
        else:
            fn = os.fspath(fn)
            self._mpi = MPI
            self._comm = comm
        mpi = self._mpi
        if mode == "r":
            self._mpi_file = mpi.File.Open(self._comm, fn, mpi.MODE_RDONLY)
            try:
                self._read_header()
            except Exception:
                self.close()
                raise
        else:
            self._mpi_file = mpi.File.Open(
                self._comm, fn, mpi.MODE_CREATE | mpi.MODE_WRONLY)
            if not self._is_stream or self._mpi_file._seekable:
                # MPI does not truncate a file that exists, and a stream
                # may hold data: what is not written must not show the old
                # contents
                self._mpi_file.Set_size(0)

    # ### Context manager

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            # Do not write a header for a file that failed
            self._release()

    def _release(self):
        file, self._mpi_file = self._mpi_file, None
        if file is not None and not self._is_stream:
            file.Close()

    def close(self):
        """Complete the file (when writing) and close it. A stream that was
        passed in stays open."""
        if self._mpi_file is None:
            return
        try:
            if self._mode == "w":
                self.end_define()
                # Data that was not written leaves a hole. Make sure that
                # the file has its full length where that is possible.
                # (The processes may see different sizes of a file they
                # just wrote to, and setting the size is collective: do not
                # make it depend on the size.)
                if self._seekable:
                    self._mpi_file.Set_size(self._end)
        finally:
            self._release()

    def _check_open(self, mode):
        if self._mpi_file is None:
            raise ValueError("The file is closed.")
        if mode != self._mode:
            raise UnsupportedOperation(
                "The file is open for "
                + ("reading." if self._mode == "r" else "writing."))

    @property
    def _seekable(self):
        return getattr(self._mpi_file, "_seekable", True)

    def _raise_on_all_processes(self, error):
        """Raise `error`, the exception of this process or `None`, if any
        process has one. Reads and writes are collective, and so is closing
        the file: a process that left the call alone would wait in the
        close for the others, which wait for it in the transfer."""
        if self._max_over_processes(int(error is not None)):
            if error is None:
                error = ValueError(
                    "The arguments of the call are invalid on another "
                    "process.")
            raise error

    def _max_over_processes(self, value):
        if self._comm.Get_size() == 1:
            return value
        return self._comm.allreduce(value, op=self._mpi.MAX)

    # ### Contents

    @property
    def dimensions(self):
        return {name: self.nb_records if length is None else length
                for name, length in self._dimensions}

    @property
    def record_dimension(self):
        """Name of the record dimension; `None` if there is none."""
        for name, length in self._dimensions:
            if length is None:
                return name
        return None

    def __repr__(self):
        return (f"<NetCDF3File CDF-{self.version} dimensions="
                f"{self.dimensions} variables={list(self.variables)}>")

    # ### Reading

    def _read_bytes(self, offset, nb_bytes):
        buffer = np.empty(nb_bytes, dtype=np.uint8)
        self._mpi_file.Set_view(offset)
        self._mpi_file.Read_all(buffer)
        return buffer.tobytes()

    def _read_header(self):
        try:
            file_size = self._mpi_file.Get_size()
        except (OSError, UnsupportedOperation):
            raise UnsupportedOperation(
                "Reading a NetCDF file needs a stream that can seek.") \
                from None

        # The header has no length field: fetch the file chunk by chunk
        chunks = [b"", 0, 0]  # buffered bytes, their offset, position

        def read(nb_bytes):
            buffered, offset, position = chunks
            while position + nb_bytes > offset + len(buffered):
                end = offset + len(buffered)
                nb_new = min(max(_HEADER_CHUNK, nb_bytes), file_size - end)
                if nb_new <= 0:
                    return b""
                buffered = buffered[position - offset:] \
                    + self._read_bytes(end, nb_new)
                offset = position
            chunks[:] = buffered, offset, position + nb_bytes
            return buffered[position - offset:position - offset + nb_bytes]

        header = parse_header(read)
        self.version = header.version
        self._dimensions = header.dimensions
        self.attributes = header.attributes
        for v in header.variables:
            variable = Variable(
                self, v.name, v.dimension_ids, v.nc_type, v.attributes)
            variable.begin = v.begin
            self.variables[v.name] = variable
        self._layout_records()

        if header.nb_records is not None:
            # (Also without record variables)
            self.nb_records = header.nb_records
        if self._record_size > 0:
            first = min(v.begin for v in self.variables.values()
                        if v.is_record)
            # What the file holds; a file that was not closed properly does
            # not say (and may end within a record)
            nb_available = max(0, file_size - first) // self._record_size
            if header.nb_records is None:
                self.nb_records = nb_available
            else:
                self.nb_records = header.nb_records
        for variable in self.variables.values():
            if variable.is_record:
                if self.nb_records == 0:
                    continue
                size = _data_size(variable._header(), self._dimensions)
                end = variable.begin \
                    + (self.nb_records - 1) * self._record_size + size
            else:
                end = variable.begin + variable.nbytes
            if end > file_size:
                raise TruncatedFileError(
                    f"The file has {file_size} bytes, but the data of "
                    f"variable '{variable.name}' extends to byte {end}.")

    def _layout_records(self):
        sizes = [_data_size(v._header(), self._dimensions)
                 for v in self.variables.values() if v.is_record]
        if len(sizes) == 1:
            # A single record variable is not padded
            self._record_size = sizes[0]
        else:
            self._record_size = sum(size + _padding(size) for size in sizes)

    # ### Writing

    def _check_defining(self):
        self._check_open("w")
        if not self._defining:
            raise UnsupportedOperation(
                "The header of the file is written; dimensions and "
                "variables can no longer be added.")

    def create_dimension(self, name, length):
        """
        Add a dimension.

        Parameters
        ----------
        name : str
            Name of the dimension.
        length : int
            Its length.
        """
        self._check_defining()
        if name in self.dimensions:
            raise ValueError(f"Dimension '{name}' exists already.")
        if length is None:
            raise NotImplementedError(
                "Writing record variables is not supported.")
        if length <= 0:
            # A length of zero in the file marks the record dimension
            raise ValueError("The length of a dimension must be positive.")
        self._dimensions.append((name, int(length)))

    def create_variable(self, name, dtype, dimensions=(), attributes=None):
        """
        Add a variable.

        Parameters
        ----------
        name : str
            Name of the variable.
        dtype : data-type
            Type of the data. Its byte order does not matter; the file is
            big-endian.
        dimensions : sequence of str, optional
            Names of the dimensions. (Default: none, i.e. a scalar)
        attributes : dict, optional
            Attributes of the variable.

        Returns
        -------
        variable : Variable
            The variable.
        """
        self._check_defining()
        if name in self.variables:
            raise ValueError(f"Variable '{name}' exists already.")
        if isinstance(dimensions, str):
            dimensions = (dimensions,)
        names = [n for n, _ in self._dimensions]
        try:
            dimension_ids = [names.index(n) for n in dimensions]
        except ValueError:
            raise ValueError(
                f"Variable '{name}': unknown dimension among "
                f"{tuple(dimensions)}.") from None
        variable = Variable(
            self, name, dimension_ids, nc_type_of(dtype),
            dict(attributes) if attributes is not None else {})
        self.variables[name] = variable
        return variable

    def _write_bytes(self, offset, data):
        """Write `data` at `offset`, from the first process."""
        self._mpi_file.Set_view(offset)
        if self._comm.Get_rank() == 0:
            self._mpi_file.Write(np.frombuffer(data, dtype=np.uint8))

    def end_define(self):
        """
        Write the header. Called on the first write of data and on `close`
        if it was not called before. Afterwards, dimensions, variables and
        attributes cannot change. The call is collective.
        """
        self._check_open("w")
        if not self._defining:
            return
        data, header = build_header(
            self._dimensions, self.attributes,
            [v._header() for v in self.variables.values()],
            version=self.version)
        self.version = header.version
        self._end = header.size
        for v in header.variables:
            variable = self.variables[v.name]
            variable.begin = v.begin
            nb_bytes = variable.nbytes
            self._end = max(self._end, v.begin + nb_bytes + _padding(nb_bytes))
        self._layout_records()
        # Changes from here on would not reach the file
        self._defining = False
        self._write_bytes(0, data)
