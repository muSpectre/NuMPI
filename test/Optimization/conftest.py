#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
"""Fixtures shared by the optimizer tests."""

import pytest

from .ArrayBackends import backend


@pytest.fixture(params=["numpy", "array_api_strict", "cupy"])
def be(request):
    """Array backend: numpy, array_api_strict on a second device, or cupy
    (see ArrayBackends)."""
    return backend(request.param)
