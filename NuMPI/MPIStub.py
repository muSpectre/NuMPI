#
# Copyright 2019-2020 Antoine Sanner
#           2020 k.o.haase@googlemail.com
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
"""
Stub implementation of mpi4py. This is necessary to run a serial version of
NuMPI and dependent projects without an MPI installation.

Important note: This is at present *not* the complete API, but only includes
the features that we need in our projects. If you miss some functionality,
implement it and submit it back to us.
"""

from collections.abc import Sequence
from enum import Enum
from io import RawIOBase, TextIOBase, UnsupportedOperation

import numpy as np


# ## Layout
class Layout(Enum):
    ORDER_C = 0
    ORDER_F = 1


ORDER_C = Layout.ORDER_C
ORDER_F = Layout.ORDER_F


# ## Data types


class Datatype(object):
    """
    Because the datatype in Stub is solely for File I/O purpose, the class assumes the datatype is always
    some sections (chunks) of a numpy array.
    """

    _numpy_type: np.dtype
    """Base element"""
    _chunk_positions: Sequence[int]
    """In unit of elements"""
    _chunk_sizes: Sequence[int]
    """In unit of elements"""
    _lower_bound: int
    """In unit of elements"""
    _upper_bound: int
    """In unit of elements"""

    def __init__(
            self, numpy_type: np.dtype, chunk_positions: Sequence[int],
            chunk_sizes: Sequence[int],
            lower_bound: int | None = None, upper_bound: int | None = None):
        self._numpy_type = numpy_type

        # Chunks are kept as arrays, sorted by position and with contiguous
        # ones merged: a datatype that describes a block of an array then has
        # few chunks, however many elements it covers
        chunk_positions = np.asarray(chunk_positions, dtype=np.int64).ravel()
        chunk_sizes = np.asarray(chunk_sizes, dtype=np.int64).ravel()
        assert len(chunk_positions) == len(chunk_sizes)
        if len(chunk_positions) > 1:
            if np.any(chunk_positions[1:] < chunk_positions[:-1]):
                # Sort such that chunk positions are monotonically increasing
                order = np.argsort(chunk_positions, kind="stable")
                chunk_positions = chunk_positions[order]
                chunk_sizes = chunk_sizes[order]
            # Merge contiguous chunks for better I/O performance
            chunk_positions, chunk_sizes = self.merge_contiguous_chunks(chunk_positions, chunk_sizes)
        self._chunk_positions = chunk_positions
        self._chunk_sizes = chunk_sizes

        # Default value
        if lower_bound is None:
            try:
                lower_bound = self._chunk_positions[0]
            except IndexError:
                # when there is no chunk specified (empty lists)
                lower_bound = 0
        self._lower_bound = lower_bound

        # Default value
        if upper_bound is None:
            try:
                upper_bound = self._chunk_positions[-1] + self._chunk_sizes[-1]
            except IndexError:
                # when there is no chunk specified (empty lists)
                upper_bound = 0
        self._upper_bound = upper_bound

    @property
    def element_bytesize(self):
        """Size of element in byte units."""
        return self._numpy_type.itemsize

    @property
    def bytesize(self):
        """Extent of the type in byte units."""
        return (self._upper_bound - self._lower_bound) * self._numpy_type.itemsize

    def iterate_chunks(self):
        """Iterate (position, size) of chunks."""
        return zip(self._chunk_positions.tolist(), self._chunk_sizes.tolist())

    @staticmethod
    def merge_contiguous_chunks(positions, sizes):
        """Fully merge contiguous chunks in a vectorized way.
        Assumes inputs are sorted by (starting) position and non-overlapping.
        """
        positions = np.asarray(positions)
        sizes = np.asarray(sizes)

        # Special case
        if positions.size == 0:
            return positions, sizes

        # Compute end positions
        ends = positions + sizes

        # Find where continuity breaks: ends[i] != positions[i+1]
        # This gives a boolean array of length N-1, so mark start of first chunk also as break
        is_break = np.concatenate(([True], ends[:-1] != positions[1:]))

        # Get indices at where continuity breaks
        idx_breaks = np.where(is_break)[0]

        # New (start) position is the position of the first in merged chunks
        merged_positions = positions[idx_breaks]

        # New size is the sum of sizes of merged chunks
        merged_sizes = np.add.reduceat(sizes, idx_breaks)

        return merged_positions, merged_sizes

    def Get_size(self):
        """Return the number of bytes occupied by entries in the datatype."""
        return np.multiply.reduce(self._chunk_sizes) * self._numpy_type.itemsize

    def Commit(self):
        pass

    def Free(self):
        pass

    free = Free

    @property
    def _extent(self):
        """Extent of the type in units of elements."""
        return self._upper_bound - self._lower_bound

    @property
    def _is_dense(self):
        """Whether the type is a single chunk that fills its extent, so that
        repetitions of it next to each other are a single chunk too."""
        return (len(self._chunk_positions) == 1
                and self._chunk_positions[0] == self._lower_bound
                and self._chunk_sizes[0] == self._extent)

    def _repeat(self, offsets, new_extent):
        """
        The datatype that holds this one at each of `offsets` (in units of
        elements), with the extent `new_extent`.

        Positions are computed for all repetitions at once. The number of
        chunks is the number of repetitions times the chunks of this type
        (before merging), so callers describe a contiguous run of a dense
        type as one repetition of a longer chunk instead (see
        `Create_subarray`).
        """
        offsets = np.asarray(offsets, dtype=np.int64).ravel()
        positions = (offsets[:, np.newaxis] + self._chunk_positions[np.newaxis, :]).ravel()
        chunk_sizes = np.tile(self._chunk_sizes, len(offsets))
        return Datatype(
            self._numpy_type, positions, chunk_sizes,
            self._lower_bound, self._lower_bound + new_extent)

    def _run(self, offsets, length, new_extent):
        """
        For a dense type: the datatype of runs of `length` elements of this
        type, one starting at each of `offsets` (in units of elements).
        """
        offsets = np.asarray(offsets, dtype=np.int64).ravel()
        return Datatype(
            self._numpy_type, self._lower_bound + offsets,
            np.full(len(offsets), length * self._extent, dtype=np.int64),
            self._lower_bound, self._lower_bound + new_extent)

    def Create_contiguous(self, count):
        """Refer to MPI 5.0 Doc 5.1.2 Datatype Constructors MPI_TYPE_CONTIGUOUS"""
        # Special case
        if count == 0:
            return Datatype(self._numpy_type, [], [])

        extent = self._extent
        # Extent is a multiplication
        new_extent = count * extent
        if self._is_dense:
            # The repetitions are one chunk
            return self._run([0], count, new_extent)
        # Add corresponding offsets for each repetition
        return self._repeat(np.arange(count, dtype=np.int64) * extent, new_extent)

    def Create_vector(self, count, blocklength, stride):
        """Refer to MPI 5.0 Doc 5.1.2 Datatype Constructors MPI_TYPE_VECTOR"""
        # Special case
        if count == 0 or blocklength == 0:
            return Datatype(self._numpy_type, [], [])

        extent = self._extent
        # Extent is a multiplication
        new_extent = count * blocklength * extent
        block_offsets = np.arange(count, dtype=np.int64) * stride * extent
        if self._is_dense:
            # Each block is one chunk
            return self._run(block_offsets, blocklength, new_extent)
        offsets = block_offsets[:, np.newaxis] + np.arange(blocklength, dtype=np.int64) * extent
        return self._repeat(offsets, new_extent)

    def Create_subarray(self, sizes, subsizes, starts, order):
        """Refer to MPI 5.0 Doc 5.1.3 Subarray Datatype Constructor MPI_TYPE_CREATE_SUBARRAY"""
        # check
        assert len(subsizes) == len(sizes)
        assert len(starts) == len(sizes)
        assert order in [ORDER_C, ORDER_F]

        sizes = [int(n) for n in sizes]
        subsizes = [int(n) for n in subsizes]
        starts = [int(n) for n in starts]

        # Special case
        if any(n == 0 for n in subsizes):
            return Datatype(self._numpy_type, [], [])

        extent = self._extent
        # For subarray, the extent is the whole array
        new_extent = int(np.multiply.reduce(sizes, dtype=np.int64)) * extent

        # Axes from the one that varies fastest in the file to the slowest
        axes = list(range(len(sizes)))
        if order is ORDER_C:
            axes.reverse()
        # Number of elements between neighbors along each axis
        strides = {}
        stride = 1
        for axis in axes:
            strides[axis] = stride
            stride *= sizes[axis]

        # The elements of a dense type are contiguous along the fastest axis,
        # and across every axis the subarray spans in full. Such a run is one
        # chunk: a whole array is a single chunk, a block of it one chunk per
        # row, instead of one per element.
        run_length = 1
        nb_run_axes = 0
        if self._is_dense:
            for axis in axes:
                run_length *= subsizes[axis]
                nb_run_axes += 1
                if subsizes[axis] != sizes[axis]:
                    break

        # Offset of the first element of each run (of each element, for a
        # type that is not dense), for all of them at once
        offsets = np.zeros(1, dtype=np.int64)
        for axis in axes[:nb_run_axes]:
            offsets = offsets + starts[axis] * strides[axis]
        for axis in axes[nb_run_axes:]:
            along = (starts[axis] + np.arange(subsizes[axis], dtype=np.int64)) * strides[axis]
            # Slower axes vary slower: positions stay in increasing order
            offsets = (along[:, np.newaxis] + offsets[np.newaxis, :]).ravel()
        offsets = offsets * extent

        if self._is_dense:
            return self._run(offsets, run_length, new_extent)
        return self._repeat(offsets, new_extent)


class BasicDatatype(Datatype):

    def __init__(self, name):
        super().__init__(np.dtype(name), [0], [1])

    def _end_of_block(self, position):
        return None, None


class Typedict(object):
    def __getitem__(self, item):
        return BasicDatatype(item)


_typedict = Typedict()
BYTE = _typedict["i1"]


# ## Operations


class Operations(Enum):
    MIN = 1
    MAX = 2
    SUM = 3
    PROD = 4
    LAND = 5
    BAND = 6
    LOR = 7
    BOR = 8
    LXOR = 9
    BXOR = 10
    MAXLOC = 11
    MINLOC = 12


MIN = Operations.MIN
MAX = Operations.MAX
SUM = Operations.SUM
PROD = Operations.PROD
LAND = Operations.LAND
BAND = Operations.BAND
LOR = Operations.LOR
BOR = Operations.BOR
LXOR = Operations.LXOR
BXOR = Operations.BXOR
MAXLOC = Operations.MAXLOC
MINLOC = Operations.MINLOC


# ## Opening modes


class OpeningMode(Enum):
    MODE_RDONLY = 1
    MODE_WRONLY = 2
    MODE_RDWR = 3
    MODE_CREATE = 4
    # FIXME: The following modes are not (yet) supported
    # MODE_EXCL = 8
    # MODE_DELETE_ON_CLOSE = 'A'
    # MODE_UNIQUE_OPEN = 'A'
    # MODE_SEQUENTIAL = 'A'
    # MODE_APPEND = 'A'

    _MODE_6 = 6

    def __or__(self, other):
        return OpeningMode(self.value | other.value)

    def std_mode(self):
        if self.MODE_CREATE.value & self.value:
            return "wb"
        if self.MODE_WRONLY.value & self.value:
            return "ab"
        return "rb"


MODE_RDONLY = OpeningMode.MODE_RDONLY
MODE_WRONLY = OpeningMode.MODE_WRONLY
MODE_RDWR = OpeningMode.MODE_RDWR
MODE_CREATE = OpeningMode.MODE_CREATE


# FIXME: The following modes are not (yet) supported
# MODE_EXCL = OpeningMode.MODE_EXCL
# MODE_DELETE_ON_CLOSE = OpeningModes.MODE_DELETE_ON_CLOSE
# MODE_UNIQUE_OPEN = OpeningModes.MODE_UNIQUE_OPEN
# MODE_SEQUENTIAL = OpeningModes.MODE_SEQUENTIAL
# MODE_APPEND = OpeningModes.MODE_APPEND


# ## Stub communicator object


class Intracomm(object):
    def Barrier(self):
        pass

    barrier = Barrier

    def Get_rank(self):
        return 0

    rank = property(Get_rank)

    def Get_size(self):
        return 1

    size = property(Get_size)

    def Reduce(self, sendbuf, recvbuf, op=Operations.SUM, root=0):
        if root != 0:
            raise ValueError("Root must be zero for MPI stub implementation.")

        try:
            senddata = sendbuf
            sendtype = sendbuf.dtype
        except AttributeError:
            senddata, sendtype = sendbuf

        try:
            recvdata = recvbuf
            recvtype = recvbuf.dtype
        except AttributeError:
            recvdata, recvtype = recvbuf

        if sendtype != recvtype:
            raise TypeError(
                "Mismatch in send and receive MPI data types in MPI stub implementation. "
                f"Send type is {sendtype} while receive type is {recvtype}."
            )

        recvdata[...] = senddata

    Allreduce = Reduce

    # Lowercase variants of the communication methods operate on arbitrary
    # Python objects (mpi4py communicates them in pickled form). With a
    # single process they reduce to trivial operations.

    def gather(self, sendobj, root=0):
        if root != 0:
            raise ValueError("Root must be zero for MPI stub implementation.")
        return [sendobj]

    def allgather(self, sendobj):
        return [sendobj]

    def bcast(self, obj, root=0):
        if root != 0:
            raise ValueError("Root must be zero for MPI stub implementation.")
        return obj

    def scatter(self, sendobj, root=0):
        if root != 0:
            raise ValueError("Root must be zero for MPI stub implementation.")
        (obj,) = sendobj
        return obj

    def reduce(self, sendobj, op=Operations.SUM, root=0):
        if root != 0:
            raise ValueError("Root must be zero for MPI stub implementation.")
        return sendobj

    def allreduce(self, sendobj, op=Operations.SUM):
        return sendobj

    def Allgather(self, sendbuf, recvbuf_counts):
        try:
            senddata = sendbuf
            sendtype = sendbuf.dtype
        except AttributeError:
            senddata, sendtype = sendbuf

        try:
            recvdata, counts = recvbuf_counts
            recvtype = recvdata.dtype
        except (TypeError, AttributeError):
            recvdata, counts, recvtype = recvbuf_counts

        if sendtype != recvtype:
            raise TypeError(
                "Mismatch in send and receive MPI data types in MPI stub implementation. "
                f"Send type is {sendtype} while receive type is {recvtype}."
            )

        recvdata[...] = senddata

    Allgatherv = Allgather


# ## Stub file I/O object


def _memory_bytes(array):
    """
    The memory of the contiguous `array` as a flat view of bytes, in the order
    the elements are stored in: row by row for a C-contiguous array, column by
    column for a Fortran-contiguous one. `None` if the array is neither.
    """
    if array.flags.c_contiguous:
        contiguous = array
    elif array.flags.f_contiguous:
        # Same memory, seen in the order it is laid out in
        contiguous = array.T
    else:
        return None
    if contiguous.dtype.hasobject:
        return None
    # A plain byte view; `cast` does not take every data type (e.g. those of
    # non-native byte order)
    return memoryview(contiguous.reshape(-1).view(np.uint8))


class File(object):
    @classmethod
    def Open(cls, comm, filename, amode=MODE_RDONLY):
        # FIXME: This method has an optional info argument
        return File(comm, filename, amode)

    def __init__(self, comm, filename, amode):
        if not isinstance(comm, Intracomm):
            raise RuntimeError(
                "Communicator object must be an instance of `Intracomm`."
            )

        self.already_open = False
        if not (hasattr(filename, "read") or hasattr(filename, "write")):
            self._file = open(filename, amode.std_mode())
        else:
            self.already_open = True
            if isinstance(filename, TextIOBase):
                self._file = filename.buffer
            else:
                self._file = filename
        # A stream that cannot seek (a pipe, an HTTP response) can still be
        # read or written from front to back. We then keep track of the
        # position ourselves.
        try:
            self._seekable = self._file.seekable()
        except AttributeError:
            # A file-like object that does not say
            self._seekable = hasattr(self._file, "seek")
        self._position = 0
        self.Set_view()

    def Close(self):
        self._file.close()

    def _tell(self):
        """Position in the file, in bytes."""
        if self._seekable:
            return self._file.tell()
        return self._position

    def _seek(self, position):
        """Move to `position` (in bytes). A stream that cannot seek is only
        asked to stay where it is."""
        if self._seekable:
            self._file.seek(position)
        elif position != self._position:
            raise UnsupportedOperation(
                f"The stream cannot seek; it is at byte {self._position} and "
                f"cannot move to byte {position}.")

    def Get_size(self):
        """Size of the file in bytes."""
        position = self._file.tell()
        size = self._file.seek(0, 2)
        self._file.seek(position)
        return size

    def Set_size(self, size):
        """Truncate or extend the file to `size` bytes."""
        position = self._file.tell()
        self._file.truncate(size)
        if self._file.seek(0, 2) < size:
            # Not every stream extends on `truncate` (`BytesIO` does not)
            self._file.seek(size - 1)
            self._file.write(b"\x00")
        self._file.seek(position)

    def Get_position(self):
        """Return the current position of the individual file pointer.
        Note: Position is measured in etype units relative to the current file view.
        """
        return (self._tell() - self._view_start) // self._etype.bytesize

    def _read_into(self, view, nb_bytes):
        """Fill `view` with the next `nb_bytes` bytes of the file; returns the
        number of bytes read, which is less at the end of the file."""
        readinto = getattr(self._file, "readinto", None)
        nb_read = 0
        while nb_read < nb_bytes:
            if readinto is not None:
                n = readinto(view[nb_read:nb_bytes])
            else:
                # A file-like object without `readinto`
                data = self._file.read(nb_bytes - nb_read)
                n = len(data)
                view[nb_read:nb_read + n] = data
            if not n:
                break
            nb_read += n
        self._position += nb_read
        return nb_read

    def Read(self, buf):
        try:
            if isinstance(buf, (list, tuple)):
                # mpi4py's buffer specification, [data, type]
                buf = buf[0]
            # The bytes of the buffer in the order of its memory, which is
            # the order of the file. The file is read straight into them: an
            # intermediate copy of the data would double the memory needed.
            view = _memory_bytes(buf)
            if view is None:
                # Not contiguous: read into a contiguous buffer and copy
                data = np.empty(buf.shape, dtype=buf.dtype)
                self.Read(data)
                buf[...] = data
                return
            if self._filetype is None:
                self._seek(self._view_start)
                # read until the buffer is full
                self._read_into(view, len(view))
            else:
                e_size = self._filetype.element_bytesize
                i_byte = 0
                for position, size in self._filetype.iterate_chunks():
                    self._seek(self._view_start + position * e_size)
                    nb_bytes = min(size * e_size, len(view) - i_byte)
                    self._read_into(view[i_byte:i_byte + nb_bytes], nb_bytes)
                    i_byte += nb_bytes
            self._view_start = self._tell()
        except Exception:
            if not self.already_open:
                self.Close()
            raise

    Read_all = Read

    def Set_view(self, disp=0, etype=BYTE, filetype=None):
        self._view_start = disp
        self._etype = etype
        self._filetype = filetype

    def _write(self, buf):
        """Write all of `buf` at the current position. A raw stream may
        accept only part of the data in one call."""
        buf = memoryview(buf).cast("B")
        while len(buf) > 0:
            nb_written = self._file.write(buf)
            if nb_written is None and not isinstance(
                    self._file, RawIOBase):
                # File-like objects that do not report a count write
                # everything. (A raw stream reports `None` if it is
                # non-blocking and accepted nothing.)
                nb_written = len(buf)
            if nb_written is None:
                nb_written = 0
            if nb_written <= 0:
                raise OSError("The stream does not accept more data.")
            self._position += nb_written
            buf = buf[nb_written:]

    def Write(self, buf):
        if isinstance(buf, (list, tuple)):
            # mpi4py's buffer specification, [data, type]
            buf = buf[0]
        if isinstance(buf, np.ndarray):
            # The bytes of the array in the order of its memory, without a
            # copy of the data where it is contiguous
            view = _memory_bytes(buf)
            if view is None:
                view = memoryview(np.ascontiguousarray(buf)).cast("B")
            buf = view
        if self._filetype is None:
            self._seek(self._view_start)
            self._write(buf)
        else:
            e_size = self._filetype.element_bytesize
            i_byte = 0
            for position, size in self._filetype.iterate_chunks():
                self._seek(self._view_start + position * e_size)
                nb_bytes = size * e_size
                self._write(buf[i_byte: i_byte + nb_bytes])
                i_byte += nb_bytes
        self._view_start = self._tell()

    Write_all = Write


COMM_WORLD = Intracomm()
COMM_SELF = Intracomm()
