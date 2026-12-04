`l_bfgs_subspace`, a bound-constrained L-BFGS (optionally with one
`LinearConstraint`) for problems with many active bounds and a changing active
set, such as contact mechanics or densities under a volume constraint: the
search direction is zero on pinned entries and built from the free entries
only, the curvature pairs use the raw gradient, the Armijo test uses the
projected step (and, at roundoff, the approximate Armijo condition of
Hager & Zhang), and the projection leaves pinned entries in place.
`l_bfgs_bounded` and `l_bfgs_projected` stall on such problems. Options
`zero_mask`, `ftol`, `xtol` and a preconditioner `precond` (initial inverse
Hessian of the two-loop recursion). Runs on arrays of any array-API namespace
(NumPy, CuPy, ...)
