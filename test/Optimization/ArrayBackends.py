#
# Copyright 2026 Lars Pastewka
#           2026 Martin Ladecky
#
# ### MIT license
#
"""
Array backends for the tests of the array-namespace code paths.

Tests that take the ``be`` fixture run on three backends:

* numpy;
* array_api_strict on its second device, ``Device("device1")``: arrays that,
  like cupy's, refuse conversion to NumPy and mixing with arrays of another
  device, so that every implicit host copy or array created on the wrong
  device fails -- on the CPU, in every CI run;
* cupy, when a GPU is present (``pip install NuMPI[gpu]``). With
  ``NUMPI_REQUIRE_CUPY`` set (the GPU CI job), a missing CuPy or GPU is an
  error instead of a skip.

The fixture ``be`` itself is defined in ``conftest.py``; tests that need a
particular backend call ``backend(name)``.
"""

import os

import numpy as np
import pytest


class Backend:
    """An array namespace with a device, and the conversions tests need."""

    def __init__(self, name):
        self.name = name
        if name == "numpy":
            self.xp = np
        elif name == "array_api_strict":
            import array_api_strict

            self.xp = array_api_strict
            self.device = array_api_strict.Device("device1")
            self.array_type = type(array_api_strict.asarray(0.0))
        elif name == "cupy":
            import cupy

            cupy.zeros(1)  # raises without a usable GPU
            self.xp = cupy
        else:
            raise ValueError(name)

    def asarray(self, a, dtype=None):
        """A NumPy array (or number) as an array of this backend."""
        a = np.asarray(a, dtype=dtype)
        if self.name == "array_api_strict":
            return self.xp.asarray(a, device=self.device)
        return self.xp.asarray(a)

    def to_numpy(self, a):
        if self.name == "array_api_strict":
            # Through DLPack: array_api_strict's to_device uses the copy
            # keyword of np.asarray, which NumPy 1.x does not have
            return np.from_dlpack(a)
        if self.name == "cupy":
            return a.get()
        return np.asarray(a)

    def check(self, a):
        """Assert that `a` is an array of this backend, on its device."""
        if self.name == "numpy":
            assert isinstance(a, np.ndarray)
        elif self.name == "array_api_strict":
            assert isinstance(a, self.array_type)
            assert a.device == self.device
        else:
            assert isinstance(a, self.xp.ndarray)


def backend(name):
    """The backend `name`; skips the test if it is unavailable."""
    try:
        return Backend(name)
    except Exception as err:  # not installed, or no GPU
        # The GPU CI job sets this, so that it cannot pass by skipping
        if name == "cupy" and os.environ.get("NUMPI_REQUIRE_CUPY"):
            raise
        pytest.skip(f"{name} unavailable: {err}")
