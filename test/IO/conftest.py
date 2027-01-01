import pytest

import NuMPI.IO.NPY

from .fixtures import (datagrid, globaldata2d, globaldata3d,  # noqa: F401
                       multicomponent_globaldata, npyfile)


class _TrackedFile:
    """Wraps an MPI file handle and unregisters it on Close"""

    def __init__(self, file, registry):
        self._file = file
        self._registry = registry
        registry.add(self)

    def Close(self):
        self._registry.discard(self)
        return self._file.Close()

    def __getattr__(self, name):
        return getattr(self._file, name)


class _TrackingMPI:
    """Stands in for the MPI module in NuMPI.IO.NPY and records open files"""

    def __init__(self, mpi, registry):
        self._mpi = mpi

        class File:
            @staticmethod
            def Open(*args, **kwargs):
                return _TrackedFile(mpi.File.Open(*args, **kwargs), registry)

        self.File = File

    def __getattr__(self, name):
        return getattr(self._mpi, name)


@pytest.fixture(autouse=True)
def no_leaked_mpi_files(monkeypatch):
    """
    Fail any test that leaves an MPI file handle open. Open MPI closes leaked
    handles in MPI_Finalize, which is collective and can segfault at exit
    long after the offending test has passed.
    """
    registry = set()
    monkeypatch.setattr(NuMPI.IO.NPY, "MPI", _TrackingMPI(NuMPI.IO.NPY.MPI, registry))
    yield
    leaked = list(registry)
    for file in leaked:
        file.Close()
    assert not leaked, f"{len(leaked)} MPI file handle(s) left open by this test"
