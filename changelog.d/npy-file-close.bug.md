`load_npy` and `save_npy` close the MPI file on error, and an invalid subdomain
on one rank raises on every rank; `NPYFile` is a context manager
