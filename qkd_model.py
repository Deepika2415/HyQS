"""Decoy-state BB84 key-rate model (vacuum + weak decoy) with an approximate
finite-size correction, plus the no-decoy GLLP rate that is exposed to the
photon-number-splitting (PNS) attack.

Formulas follow Ma, Qi, Zhao, Lo, PRA 72, 012326 (2005) for the asymptotic
vacuum+weak decoy bounds, GLLP for the no-decoy case, and a Gaussian
statistical-fluctuation treatment with a Lim et al. (PRA 89, 022307, 2014)
style composable penalty for finite blocks. The finite-size part is an
approximation intended for comparison, not a tight security proof.
"""
import numpy as np

# Channel / device parameters (GYS-type fibre link, Ma et al. 2005),
# intrinsic misalignment error set to the paper's baseline q0 = 2 %.
P = dict(alpha=0.21, eta_bob=0.045, Y0=1.7e-6, e_d=0.02, e0=0.5, f=1.16,
         mu=0.48, nu=0.05, q=0.5, clock=1e7)


def h2(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def gains(L, e_d, p=P):
    eta = 10 ** (-p['alpha'] * L / 10) * p['eta_bob']
    out = {}
    for name, m in (('mu', p['mu']), ('nu', p['nu'])):
        Q = p['Y0'] + 1 - np.exp(-eta * m)
        EQ = p['e0'] * p['Y0'] + e_d * (1 - np.exp(-eta * m))
        out[name] = (Q, EQ / Q)
    return out


def decoy_rate(L, e_d=None, N=None, p=P, u=5.3, eps_sec=1e-10, eps_cor=1e-15,
               frac=(0.8, 0.1, 0.1)):
    """Secret-key rate per sent pulse. N=None -> asymptotic.
    frac = fractions of pulses sent as signal / weak decoy / vacuum."""
    e_d = p['e_d'] if e_d is None else e_d
    mu, nu, Y0, e0 = p['mu'], p['nu'], p['Y0'], p['e0']
    g = gains(L, e_d, p)
    Qmu, Emu = g['mu']
    Qnu, Enu = g['nu']
    Y0L = Y0
    if N is not None:
        ps, pw, pv = frac
        Qnu_L = Qnu * (1 - u / np.sqrt(N * pw * Qnu))
        Qmu_U = Qmu * (1 + u / np.sqrt(N * ps * Qmu))
        Y0L = max(Y0 * (1 - u / np.sqrt(N * pv * Y0)), 0.0)
        EQnu_U = Enu * Qnu * (1 + u / np.sqrt(N * pw * Enu * Qnu))
    else:
        Qnu_L, Qmu_U, EQnu_U = Qnu, Qmu, Enu * Qnu
    Y1L = mu / (mu * nu - nu ** 2) * (Qnu_L * np.exp(nu) - Qmu_U * np.exp(mu) * nu ** 2 / mu ** 2
                                     - (mu ** 2 - nu ** 2) / mu ** 2 * Y0L)
    if Y1L <= 0:
        return 0.0
    e1U = min((EQnu_U * np.exp(nu) - e0 * Y0L) / (Y1L * nu), 0.5)
    Q1L = Y1L * mu * np.exp(-mu)
    if N is None:
        R = p['q'] * (-Qmu * p['f'] * h2(Emu) + Q1L * (1 - h2(e1U)))
        return max(R, 0.0)
    # finite block: signal pulses only are used for the key
    ns = N * frac[0]
    n1 = ns * Q1L * p['q']
    nmu = ns * Qmu * p['q']
    # phase-error fluctuation between test and key basis (random sampling)
    gamma = np.sqrt((n1 + n1) / (n1 * n1) * (e1U + 1 / n1) * np.log(1 / eps_sec) / 2) if n1 > 0 else 1
    e1U_f = min(e1U + gamma, 0.5)
    ell = n1 * (1 - h2(e1U_f)) - nmu * p['f'] * h2(Emu) - 6 * np.log2(19 / eps_sec) - np.log2(2 / eps_cor)
    return max(ell / N, 0.0)


def nodecoy_rate(L, e_d=None, p=P, mu=None):
    if mu is None:  # optimise the mean photon number at each distance
        return max(nodecoy_rate(L, e_d, p, m) for m in np.geomspace(1e-4, 0.5, 80))
    """GLLP rate without decoy states (worst case: all multi-photon pulses
    are tagged, i.e. the PNS attack is assumed)."""
    e_d = p['e_d'] if e_d is None else e_d
    pp = dict(p, mu=mu)
    Qmu, Emu = gains(L, e_d, pp)['mu']
    Pm = 1 - (1 + mu) * np.exp(-mu)
    Delta = Pm / Qmu
    if Delta >= 1:
        return 0.0
    R = p['q'] * (-Qmu * p['f'] * h2(Emu) + (Qmu - Pm) * (1 - h2(min(Emu / (1 - Delta), 0.5))))
    return max(R, 0.0)


def max_distance(fn, lo=0, hi=400, **kw):
    if fn(lo, **kw) <= 0:
        return 0.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if fn(m, **kw) > 0:
            lo = m
        else:
            hi = m
    return lo
