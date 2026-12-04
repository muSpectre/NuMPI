`LinearConstraint.project` finds the multiplier by safeguarded Newton
steps on its piecewise-linear root function instead of bisection: exact to
roundoff, with far fewer passes over the data and global sums (each a
device-to-host copy on a GPU)
