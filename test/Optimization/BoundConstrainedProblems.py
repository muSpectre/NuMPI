#
# Copyright 2026 Martin Ladecky
#
# ### MIT license
#
"""
Bound-constrained test problems with known solutions, in NumPy.

- ``compliance_data`` / ``compliance_minimiser``: ``sum c / (x + eps)`` with
  ``0 <= x <= 1`` and a weighted volume constraint ``<a, x> = V``; nonlinear,
  with entries on both bounds at the optimum, solved analytically up to a
  one-dimensional root search;
- ``contact_problem`` / ``contact_reference``: periodic contact of a rigid
  rough profile with an elastic half-space (FFT Green's function): many active
  bounds that change during the iteration; reference from the Polonsky-Keer
  constrained CG.
"""

import numpy as np

from NuMPI.Optimization import constrained_conjugate_gradients_with_restart


def compliance_minimiser(c, a, volume, eps):
    """
    Minimiser of sum(c / (x + eps)) with 0 <= x <= 1 and <a, x> = volume.
    Stationarity gives x_i = clip(sqrt(c_i / (lam a_i)) - eps, 0, 1); the
    multiplier lam > 0 is found by bisection on log(lam).
    """
    def x_of(lam):
        return np.clip(np.sqrt(c / (lam * a)) - eps, 0.0, 1.0)

    log_lo, log_hi = -40.0, 40.0  # <a, x(lam)> decreases with lam
    for _ in range(200):
        log_mid = 0.5 * (log_lo + log_hi)
        if np.dot(a, x_of(np.exp(log_mid))) > volume:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return x_of(np.exp(0.5 * (log_lo + log_hi)))


def compliance_data(n, seed=5):
    """Costs over four decades, so that the optimum has entries on both bounds."""
    rng = np.random.default_rng(seed)
    c = 10 ** rng.uniform(-3, 1, size=n)
    a = rng.uniform(0.5, 1.5, size=n)
    volume = 0.4 * a.sum()
    return c, a, volume, 0.05


def contact_problem(n=512, seed=3):
    """
    Periodic contact of a rigid rough profile with an elastic half-space.

    Returns ``(fun_grad_p, apply_G, fun_grad_u, h)``:

    - pressure form: min 0.5 p.G p + p.h  s.t.  p >= 0 (and mean(p) = p_mean),
      with G the compliance (symbol 2/|q|, zero at q = 0);
    - displacement form for a given mean pressure: min 0.5 u.K u + p_mean sum(u)
      s.t. u >= -(h - min h), with K = G^+; the pressure is K u + p_mean.
    """
    q = 2 * np.pi * np.abs(np.fft.rfftfreq(n, d=1 / n))
    compliance = np.zeros_like(q)
    compliance[1:] = 2 / q[1:]
    rng = np.random.default_rng(seed)
    h_hat = np.zeros(len(q), dtype=complex)
    h_hat[1:] = q[1:] ** -1.8 * np.exp(2j * np.pi * rng.random(len(q) - 1))
    h = np.fft.irfft(h_hat, n)
    h /= np.std(h)

    def apply_G(p):
        return np.fft.irfft(compliance * np.fft.rfft(p), n)

    def fun_grad_p(p):
        Gp = apply_G(p)
        return 0.5 * float(p @ Gp) + float(p @ h), Gp + h

    def fun_grad_u(u, p_mean):
        Ku = np.fft.irfft(0.5 * q * np.fft.rfft(u), n)
        return 0.5 * float(u @ Ku) + p_mean * float(u.sum()), Ku + p_mean

    return fun_grad_p, apply_G, fun_grad_u, h


def contact_reference(p_mean, n=512):
    """Pressure of the contact problem from the Polonsky-Keer CG."""
    fun_grad_p, apply_G, _, _ = contact_problem(n)
    res = constrained_conjugate_gradients_with_restart(
        fun_grad_p, apply_G, np.full(n, p_mean), mean_val=p_mean, gtol=1e-11, maxiter=5000)
    assert res.success
    return res.x


def contact_operators(n=512):
    """
    Stiffness K (symbol |q|/2) and compliance G = K^+ of the contact problem,
    and the smallest nonzero stiffness: K and G are each other's natural
    preconditioners (G + mean / k_min for K, whose mean mode G cannot move).
    """
    q = 2 * np.pi * np.abs(np.fft.rfftfreq(n, d=1 / n))
    stiffness = 0.5 * q
    compliance = np.zeros_like(q)
    compliance[1:] = 1 / stiffness[1:]

    def apply_K(u):
        return np.fft.irfft(stiffness * np.fft.rfft(u), n)

    def apply_G(p):
        return np.fft.irfft(compliance * np.fft.rfft(p), n)

    return apply_K, apply_G, stiffness[1]
