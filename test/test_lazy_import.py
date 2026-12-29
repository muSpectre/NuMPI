"""
Importing NuMPI does not load `NuMPI.Optimization`, and with it
`scipy.optimize`; the optimizers load on first use.
"""

import os
import subprocess
import sys


def _run(code):
    # The child inherits the Open MPI environment of the rank running the
    # test. If it called MPI_Init it would try to join the running job, which
    # can hang under mpirun. The checks here only import NuMPI, so the child
    # does not need MPI at all: tell mpi4py not to initialize it.
    env = dict(os.environ, MPI4PY_RC_INITIALIZE="0")
    return subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True,
        env=env, timeout=120,
    ).stdout.strip()


def test_import_does_not_load_optimization():
    out = _run(
        "import sys, NuMPI; "
        "print('NuMPI.Optimization' in sys.modules, 'scipy.optimize' in sys.modules)"
    )
    assert out == "False False"


def test_optimization_loads_on_attribute_access():
    out = _run("import NuMPI; print(callable(NuMPI.Optimization.l_bfgs))")
    assert out == "True"


def test_optimization_from_import():
    out = _run(
        "from NuMPI import Optimization; "
        "from NuMPI.Optimization import l_bfgs; "
        "print(Optimization.l_bfgs is l_bfgs)"
    )
    assert out == "True"


def test_unknown_attribute():
    out = _run(
        "import NuMPI\n"
        "try:\n"
        "    NuMPI.DoesNotExist\n"
        "except AttributeError as exc:\n"
        "    print(exc)"
    )
    assert out == "module 'NuMPI' has no attribute 'DoesNotExist'"
