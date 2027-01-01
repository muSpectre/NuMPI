# Logging

`NuMPI.Tools.Logger.Logger` writes the progress of an iterative calculation as
a table to the screen or a file.

```python
from NuMPI.Tools.Logger import Logger

logger = Logger("convergence.out")
logger.pr("starting")                                  # a comment line
for it in range(3):
    logger.st(["it", "energy"], [it, 0.5 ** it])       # a row of the table
```

`st` takes the names and the values of the columns. The names are repeated
every `sepevery` rows; a vector value gets one column per component. With
`Logger(..., outevery=n)`, only every `n`-th row is written, and
`st(..., force_print=True)` writes a row in any case. `warn` also prints its
message to the screen.

| Log file | Output |
|----------|--------|
| `Logger()` | screen |
| `Logger("log.out")` | this file, which is overwritten |
| `Logger("log.{}.out")` | one file per iteration of an outer loop, numbered from 1; `iteration_finished()` moves on to the next one, and existing files are renamed to `.bak` |
| `Logger(None)` | none, except for warnings |

`NuMPI.Tools.Logger.screen` and `NuMPI.Tools.Logger.quiet` are ready-made
loggers for the first and the last case.

`read_convergence_log(filename)` reads such a file into a pandas data frame. It
requires pandas, and the first line of the file must hold the column names, i.e.
no `pr` before the first `st`.

## Parallel runs

The logger does not know about MPI: every process that calls it writes. Log
global (reduced) quantities, and write from a single process:

```python
from NuMPI import MPI
from NuMPI.Tools.Logger import Logger, quiet

comm = MPI.COMM_WORLD
logger = Logger("convergence.out") if comm.rank == 0 else quiet
```
