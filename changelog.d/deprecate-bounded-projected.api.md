`l_bfgs_bounded` and `l_bfgs_projected` are deprecated and now call
`l_bfgs_subspace`, which solves the same problems with the same arguments.
Both stalled on problems with many active bounds (hundreds to thousands of
evaluations where `l_bfgs_subspace` needs tens; `l_bfgs_projected` often did
not converge). The minimiser found is unchanged; the iterates differ, `ftol`
and `xtol` now return the iterate after the step that met them, and a failed
line search is reported as `LINE SEARCH FAILED`
