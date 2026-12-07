`l_bfgs_bounded` keeps its search direction in the free subspace. The
two-loop recursion left nonzero components on entries that sit on a bound;
moving those back into the box raised the objective while the Armijo test
predicted a decrease, so the line search halved 3 to 10 times per
iteration. On coupled quadratics with active bounds the number of
evaluations drops from several hundred or thousand to that of SciPy's
L-BFGS-B; the minimiser is unchanged
