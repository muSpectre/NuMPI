# Parallel I/O

```python
from NuMPI.IO import save_npy, load_npy, mpi_open
```

NuMPI reads and writes arrays in numpy's
[`.npy` format](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)
with MPI I/O. The array is decomposed into subdomains; every process writes or
reads its own subdomain of a single file. The files are ordinary `.npy` files
that `numpy.load` and `numpy.save` read and write.

Without mpi4py, the same functions run serially on the
[MPI stub](mpi.md#the-mpi-stub).

## Writing

```python
save_npy(fn, data, subdomain_locations=None, nb_grid_pts=None,
         components_are_leading=True, comm=MPI.COMM_WORLD)
```

Every process passes its local subdomain `data`, the location of its first
element in the global array, `subdomain_locations`, and the shape of the global
array, `nb_grid_pts`. Without `subdomain_locations` and `nb_grid_pts`, `data` is
the whole array.

```python
import numpy as np
from NuMPI import MPI
from NuMPI.IO import save_npy

comm = MPI.COMM_WORLD
nx, ny = 8 * comm.size, 5

# Slab decomposition along the first axis
local = np.arange(8 * ny, dtype=float).reshape(8, ny) + 100 * comm.rank
save_npy("slabs.npy", local, subdomain_locations=(8 * comm.rank, 0),
         nb_grid_pts=(nx, ny), comm=comm)
```

- The subdomains of all processes must tile the global array: no gaps and no
  overlaps. `save_npy` checks this and raises `ValueError` otherwise (on every
  process).
- `data` must be contiguous. It is written in its memory order: a
  Fortran-contiguous array produces a file with `fortran_order: True`, without
  copying the data.
- A process can hold an empty subdomain, e.g. when there are more processes
  than rows.

## Reading

```python
load_npy(fn, subdomain_locations=None, nb_subdomain_grid_pts=None,
         components_are_leading=True, comm=MPI.COMM_WORLD)
```

Every process reads the subdomain of shape `nb_subdomain_grid_pts` at
`subdomain_locations`. Without them, every process reads the whole array.

```python
from NuMPI.IO import load_npy

nb_local_rows = nx // comm.size
local = load_npy("slabs.npy", subdomain_locations=(nb_local_rows * comm.rank, 0),
                 nb_subdomain_grid_pts=(nb_local_rows, ny), comm=comm)
```

On reading, the subdomains need not tile the array: processes may read
overlapping regions or only part of the file. A subdomain that extends beyond
the array raises `ValueError`.

To inspect a file before reading it, open it with `mpi_open`:

```python
file = mpi_open("slabs.npy", comm)   # NPYFile
file.array_shape    # (nx, ny)
file.dtype          # dtype('float64')
file.fortran_order  # False
local = file.read(subdomain_locations=(0, 0), nb_subdomain_grid_pts=(2, ny))
file.close()
```

`mpi_open` raises `MPIFileTypeError` if the file is not an `.npy` file. With
the MPI stub, `fn` can also be a Python file object opened in binary mode;
mpi4py's MPI I/O needs a file name.

## Components

Arrays can have components per grid point, e.g. a vector field of shape
`(3, nx, ny)`. Only the spatial dimensions are decomposed. The number of
spatial dimensions is the length of `subdomain_locations` (or `nb_grid_pts`,
`nb_subdomain_grid_pts`); the remaining dimensions are components. They lead
(`(*components, *grid)`, the default) or trail (`(*grid, *components)`,
`components_are_leading=False`):

```python
# Vector field with three components; global shape (3, nx, ny)
local_field = np.zeros((3, 8, ny))
save_npy("field.npy", local_field, subdomain_locations=(8 * comm.rank, 0),
         nb_grid_pts=(nx, ny), comm=comm)
```

## Data types

All numpy data types with a fixed size can be written and read, in either byte
order. The returned array has the data type of the file, as with `numpy.load`;
e.g. a big-endian file gives a `>f8` array. Data types the MPI library does not
provide, such as half precision with some MPI libraries, are transferred as raw
bytes.

## NetCDF

`NetCDF3File` reads and writes NetCDF files in the classic format: CDF-1,
CDF-2 (64-bit offsets) and CDF-5 (64-bit data). It needs no NetCDF library. The
data goes through MPI I/O, like the `.npy` files above, and every process
transfers a rectangular window of a variable.

```python
from NuMPI.IO import NetCDF3File

with NetCDF3File("heights.nc", "w", comm=comm) as nc:
    nc.create_dimension("x", nx)
    nc.create_dimension("y", ny)
    heights = nc.create_variable("heights", "f8", ("x", "y"),
                                 attributes={"unit": "m"})
    nc.attributes["title"] = "A rough surface"
    # Collective: every process writes its subdomain
    heights.write(local, subdomain_locations=(first_row, 0))

with NetCDF3File("heights.nc", comm=comm) as nc:
    heights = nc.variables["heights"]
    heights.shape, heights.dtype, heights.attributes
    local = heights.read(subdomain_locations=(first_row, 0),
                         nb_subdomain_grid_pts=(nb_rows, ny))
```

- **Windows are not tied to the processes.** A single process can read or write
  a file block by block, e.g. a few rows at a time, and so work on an array that
  does not fit into memory. `read` takes an `out` array to reuse a buffer.
  `write` converts to the big-endian byte order of the format in a copy of the
  size of the window, which is another reason to write a large array in blocks.
- **Calls are collective.** Every process of the communicator makes the same
  sequence of `read` and `write` calls. A process without data passes an empty
  window, or `None` to `write`.
- **Streams.** The file may be a Python stream (an open file, `io.BytesIO`, an
  object store file) instead of a name, for a communicator with one process.
  The stream is not closed. Reading needs a stream that can seek; writing does
  not if the variables are written from front to back.
- **Large files.** Sizes follow from the dimensions, so variables of any size
  can be read. The writer uses CDF-2 by default, in which only the last
  variable may have 4 GiB or more, and switches to CDF-5 where the contents
  need it (several such variables, unsigned or 64-bit integers). Pass
  `version=` to fix the format; contents that do not fit raise an error.
- **Header first.** The header holds dimensions, variables and all attributes
  and is written before the data: on the first `write` (or `end_define()`).
  Set the attributes before.
- **Missing values.** Values are returned as stored, in native byte order.
  `read(masked=True)` returns a masked array in which values equal to
  `_FillValue` or `missing_value`, or outside `valid_min`, `valid_max` or
  `valid_range`, are masked. These are the rules of the netCDF4 package, except
  that the default fill value of a type masks nothing unless `_FillValue` names
  it. Nothing is scaled by `scale_factor` and `add_offset`, and `write` neither
  adds attributes nor fills what was not written.
- Record variables (with an unlimited dimension) can be read but not written.

The format layer is available separately: `NuMPI.IO.NetCDF3.parse_header` and
`build_header` turn the header into a description of the file and back, without
touching the data.
