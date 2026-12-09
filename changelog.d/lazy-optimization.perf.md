Importing NuMPI no longer loads `NuMPI.Optimization`, and with it
`scipy.optimize`; the optimizers load on first use, which shortens the
import of packages that need only `MPI` and `Tools`
