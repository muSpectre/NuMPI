Change log for NuMPI
===================

<!-- towncrier release notes start -->

v0.20.0 (29Dec26)
-----------------

- ENH: `NuMPI.Tools.Logger`, moved here from ContactMechanics: `Logger` writes
  the progress of an iterative calculation as a table to the screen or a file
- ENH: The MPI stub writes to streams that cannot seek, has `File.Get_size` and
  `File.Set_size`, and no longer swallows errors of `File.Read`
- ENH: `NetCDF3File` reads and writes NetCDF classic files (CDF-1, 2 and 5)
  through MPI I/O or Python streams, window by window and beyond 4 GiB
- BUG: `load_npy` and `save_npy` close the MPI file on error, and an invalid
  subdomain on one rank raises on every rank; `NPYFile` is a context manager
- PERF: The MPI stub describes a dense subarray by contiguous runs instead of
  one chunk per element (200 bytes and 3 µs each) and reads files straight into
  the buffer
- PERF: `Reduction.mean` of all elements counts them instead of summing an array
  of ones the size of the data

v0.19.1 (09Dec26)
-----------------

- PERF: Importing NuMPI no longer loads `NuMPI.Optimization`, and with it
  `scipy.optimize`; the optimizers load on first use, which shortens the
  import of packages that need only `MPI` and `Tools`

v0.19.0 (07Dec26)
-----------------

- ENH: `l_bfgs_subspace`, a bound-constrained L-BFGS (optionally with a
  `LinearConstraint`) that converges on problems with many active bounds, where
  `l_bfgs_bounded` and `l_bfgs_projected` stall
- ENH: `l_bfgs_subspace` takes a preconditioner `precond` and runs on arrays of
  any array-API namespace (NumPy, CuPy, ...)
- ENH: `LinearConstraint` accepts weights of any array-API namespace (e.g.
  CuPy arrays on a GPU); `multiplier`, `tangent` and `project` then stay in that
  namespace and on that device
- ENH: `LinearConstraint.project` finds its multiplier by safeguarded Newton
  steps instead of bisection: exact to roundoff, with far fewer passes over the
  data and global sums
- BUG: `l_bfgs_bounded` keeps its search direction off the bounds, so its line
  search no longer halves 3 to 10 times per iteration; it needs as many
  evaluations as SciPy's L-BFGS-B
- BUG: `LinearConstraint.project` stops on a tolerance relative to the terms of
  the constraint, not an absolute one, and warns if it cannot meet the
  constraint
- BUG: `tr_newton_bounded` takes an unknown to be on a bound only where it
  equals it and accepts a projected gradient equal to `gtol`; its callback can
  stop it by returning `True`
- BUG: `tr_newton_bounded` stops on a non-finite gradient or Hessian-vector
  product, rejects trial points with non-finite energy and refuses a start with
  one
- API: `l_bfgs_bounded` and `l_bfgs_projected` are deprecated and call
  `l_bfgs_subspace`, which needs tens of evaluations where they needed hundreds
  to thousands; the iterates differ
- API: The L-BFGS optimizers report `nfev`, a failed line search and a stop by
  the callback, and raise `ValueError` for a start whose energy is not finite
- PERF: `tr_newton_bounded` saves one Hessian-vector product per iteration whose step the bounds did not clip
- CI: Tagging a release creates its page on GitHub from the version's section of the change log

v0.18.2 (15Nov26)
-----------------

- BUG: `constrained_conjugate_gradients_with_restart` leaves a start with every
  variable on its bound by a projected steepest-descent step, instead of running
  to `maxiter` (#110)

v0.18.1 (31Oct26)
-----------------

- ENH: `tr_newton_bounded` works on arrays of any array-API namespace, e.g. CuPy
  on a GPU: it stays on the device of `x0` and brings only reduced scalars to
  the host
- ENH: `Reduction` reduces arrays of other namespaces completely in their own
  namespace and returns the result on the host
- ENH: `gpu` extra (CuPy); a GPU CI job tests the trust region on CuPy arrays
- BUILD: Requires array-api-compat
- BUG: `Reduction` recognizes CuPy arrays; before, they took the NumPy path,
  where `max` and `min` failed and `sum` handed MPI a device buffer

v0.18.0 (30Oct26)
-----------------

- BUG: The default Steihaug tolerance of `tr_newton_bounded` is relative to the
  first projected gradient, so it no longer depends on the units of the
  objective
- ENH: `tr_newton_bounded(hessp_tol=True)` passes the Steihaug tolerance to
  `hessp`, so an inexactly evaluated Hessian product need only be as accurate as
  the subproblem it serves

v0.17.1 (27Oct26)
-----------------

- API: Requires Python 3.10 or later; support for Python 3.8 and 3.9 is
  dropped
- BUG: `load_npy` and `save_npy` handle data in non-native byte order (e.g.
  big-endian files) with mpi4py installed, and keep its data type like
  `numpy.load` and `numpy.save`
- BUG: `load_npy` and `save_npy` failed with mpi4py for data types the MPI
  library does not provide (e.g. half precision with Ubuntu's Open MPI)
- BUG: `save_npy` wrote the header length in native byte order, which
  produced invalid files on big-endian machines

v0.17.0 (27Oct26)
-----------------

- ENH: `NuMPI.FFT`, FFT engines with the interface of muGrid's `FFTEngine`; on
  one process `make_fft_engine` returns a NumPy engine, so codes run serially
  without muGrid
- ENH: `Testing.Fixtures.MPITestFixture` falls back to the MPI stub without
  mpi4py; the new `serial_only` marker is for tests that must run on one process
- BUILD: New `fft` extra installing muGrid (requires Python >= 3.10); muGrid
  must be compiled with MPI support for parallel FFTs

v0.16.0 (27Oct26)
-----------------

- ENH: `Reduction`, and with it the optimizers, accepts communicators other than
  mpi4py's, such as muGrid's `Communicator`, that provide `allreduce`, `size`
  and `rank`
- API: `Reduction.any` and `Reduction.all` reduce as max/min over 0/1, which
  every communicator supports, instead of logical or/and; results are unchanged.
- ENH: The `callback` of `l_bfgs_bounded` can stop the optimization by
  returning `True`, which ends it as successful; use it for a custom stopping
  criterion

v0.15.2 (18Sep26)
-----------------

- BUG: `tr_newton_bounded` stops once converged even when every step is limited
  by the trust region; before, it ran to `maxiter` and its result depended on
  the iteration budget

v0.15.1 (28Jul26)
-----------------

- BUG: Fix errors while closing file when MPIStub.Read fails.

v0.15.0 (12Jul26)
-----------------

- ENH: Bound-constrained trust-region Newton-CG

v0.14.0 (01Jul26)
-----------------

- API: L-BFGS support for multi-dimensional `x0`

v0.13.0 (11Jun26)
-----------------

- ENH: Added the pickle-based (lowercase) object communication methods
  `gather`, `allgather`, `bcast`, `scatter`, `reduce` and `allreduce` to the
  MPI stub's `Intracomm`

v0.12.0 (09Jun26)
-----------------

- BUG: `load_npy` again reads sub-regions whose subdomains do not tile the
  global grid (closes #85); `save_npy` still requires the tiling
- ENH: `constrained_conjugate_gradients_with_restart`, MPI-parallel
  bound-constrained conjugate gradients with restart (Polonsky & Keer 1999),
  with `jac`, `callback`, `bounds` and `communicator`
- BUG: The restart variant no longer produces NaN when the free set empties, and
  it converges on solutions with every variable on its bound

v0.11.0 (20May26)
-----------------

- ENH: `save_npy`/`load_npy` now validate subdomain bounds and check that
  subdomains tile the global grid (raise `ValueError` on malformed input)

v0.10.0 (24Apr26)
-----------------

- BUG: Forward optimizer `args` to CCG Hessian-product callbacks
- ENH: L-BFGS with simple box bounds
- ENH: L-BFGS with linear constraint (and box bounds)
- ENH: CCG now supports gradient-only objective callables via `jac=False`
  and split objective/gradient callables via `jac=<callable>`
- BUILD: Switched build system to hatchling and hatch-vcs

v0.9.0 (24Nov25)
----------------

- ENH: Support field array with multicomponent quantities

v0.8.3 (14Nov25)
----------------

- BUG: Fixing comm.Allreduce in `save_npy`
- MAINT: Add *kwargs to `save_npy`

v0.8.2 (27Jun25)
----------------

- MAINT: Fix compatibility with numpy 2.3

v0.8.0 (05June25)
-----------------

- ENH: `suggest_subdivision` is now part of the `Tools` package

v0.7.3 (10Apr25)
----------------

- MAINT: Moved `suggest_subdivision` to main package

v0.7.2 (26Mar25)
----------------

- API: Allow passing communicator directly to `l_bfgs`
- BUG: Fixed parallel write into NPY files when a subdomain is only a single
  grid point in one dimension
- MAINT: Return last result when the line search fails
- MAINT: Throw proper errors and report convergence

v0.7.1 (18Mar25)
----------------

- BUG: Fixed reduce operation of arrays with two entries

v0.7.0 (12Mar25)
----------------

- ENH: Writing and reading decomposed arrays of arbitrary dimension to NPY

v0.6.1 (23Jul24)
----------------

- MAINT: Compatibility with numpy 2.0

v0.6.0 (23Jul24)
----------------

- MAINT: Removed `NCStructurdGrid` and dependency on NetCDF4 which caused many
  problems downstream

v0.5.0 (14Apr24)
----------------

- ENH: Added support for passing optional arguments to objective functions
  of optimizers
- BUG: Keep shape of optimization target when passing to objective function and
  jacobian
- MAINT: Switched to `DiscoverVersion` package for version discovery
- MAINT: Refactored file names

v0.4.0 (14Jan24)
----------------

- MAINT: Switched build system to `flit`

v0.3.1 (07Nov22)
----------------

- MAINT: Made `scipy` dependency optional

v0.3.0 (11Nov21)
----------------

- ENH: Support for masked arrays

v0.2.0 (28Oct21)
----------------

- ENH: Reduction for computing arithmetic mean

v0.1.7 (22Jun21)
----------------

- Drop support for python3.6 and take python3.9 in testing
- Fix bug in CI installation

v0.1.6 (22Jun21)
----------------

- ENH: Optimization: parallelized the bound constrained conjugate gradient without restart
- ENH: Optimization: implement bound constrained conjugate gradient without restart when the constrained set changes
- ENH: Optimization: implement bound constrained conjugate gradient with restart when the constrained set changes

v0.1.5 (02Mar21)
----------------

- ENH: NetCDF IO : NCStructuredGrid migrated from muspectre to here
- Drop support for Python3.5

v0.1.4 (16Oct20)
----------------
- BUG: don't close filestream on failure

v0.1.3 (14Oct20)
----------------
- BUG: make_mpi_file_view was not compatible with filestreams

v0.1.2 (29Jun20)
----------------
- Remove usage of xrange (#29)

v0.1.1 (02Dec19)
----------------

- Reader from Stub MPI communicator compatible with filestream input 

v0.1.0 (25Aug19)
----------------

- Initial release
- Stub MPI communicator
- Helper functions for make reduction operations more numpy-like
- MPI-parallel IO of `npy` files
- MPI-parallel L-BFGS
