`l_bfgs_bounded` and `l_bfgs_projected` are deprecated and now call
`l_bfgs_subspace`, which solves the same problems with the same arguments.
Both stalled on problems with many active bounds (hundreds to thousands of
evaluations where `l_bfgs_subspace` needs tens; `l_bfgs_projected` often did
not converge). The iterates differ. `ftol` and `xtol` return the iterate after
the step that met them, the tolerance `gtol` is met with `<=`, a failed line
search is reported as `LINE SEARCH FAILED` and a stop by the callback as
`STOPPED BY CALLBACK`, a start with a non-finite energy raises `ValueError`,
and the result has the number of evaluations `nfev`
