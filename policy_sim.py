"""Discrete-event simulation of per-session layer selection on one QKD link.

Compares PQC-only, fixed classical+PQC, fixed three-layer, a QBER/rate
threshold rule (the original Eq. 2) and the revised HyQS policy, which adds
shelf-life priority (a key reserve for data with X+Y > Z_min), hysteresis and
per-rekey re-evaluation. All results are model outputs.
"""
import numpy as np
from qkd_model import decoy_rate, P

# ---------------------------------------------------------------- parameters
L_KM, N_BLOCK = 50.0, 1e10
WIN = 10.0                     # s, QBER estimation window
T_R = 60.0                     # s, rekey epoch
ELL = 256                      # QKD bits consumed per epoch (k3)
D_MEAN = 600.0                 # s, mean session duration
B_MAX = 2 ** 21                # bits, key-store capacity
Z_MIN = 10.0                   # yr, conservative CRQC horizon
CLASSES = [  # name, X, Y, share
    ('IoT telemetry', 2, 3, 0.40), ('Financial', 7, 3, 0.25), ('Smart grid', 15, 8, 0.10),
    ('Government', 25, 8, 0.10), ('Health', 28, 4, 0.15)]
# failure-model probabilities (Sect. 5.3; p=0.01, c=1e-4, s=1e-3)
p_, c_, s_ = 0.01, 1e-4, 1e-3
RISK = {'PQC': 1 - (1 - c_) * (1 - s_) * (1 - p_),
        'C+PQC': 1 - (1 - c_) * (1 - s_) * (1 - p_ * p_),
        'HyQS': c_ + (1 - c_) * (1 - (1 - s_) * (1 - p_ * p_)) * p_}

_qgrid = np.linspace(0.0, 0.15, 301)
_rgrid = np.array([decoy_rate(L_KM, e_d=q, N=N_BLOCK) * P['clock'] for q in _qgrid])


def key_rate(q):
    return np.interp(q, _qgrid, _rgrid)


def q_threshold():
    i = np.argmax(_rgrid <= 0)
    return float(_qgrid[i])


Q_TH = q_threshold()


def qber_trace(T, rng, episodes_per_12h=3):
    n = int(T / WIN)
    tau, sd = 1800.0, 0.004
    a = np.exp(-WIN / tau)
    base = np.empty(n)
    x = 0.0
    for i in range(n):
        x = a * x + np.sqrt(1 - a * a) * sd * rng.standard_normal()
        base[i] = 0.02 + x
    dist = np.zeros(n)
    k = rng.poisson(episodes_per_12h * T / 43200)
    for _ in range(k):
        t0 = rng.uniform(0, T)
        dur = rng.exponential(900)
        amp = rng.uniform(0.02, 0.08)
        i0, i1 = int(t0 / WIN), int(min(T, t0 + dur) / WIN)
        dist[i0:i1 + 1] = np.maximum(dist[i0:i1 + 1], amp)
    q = np.clip(base + dist, 0.001, 0.5)
    # PE sample: 10 % of sifted bits in the window
    eta = 10 ** (-P['alpha'] * L_KM / 10) * P['eta_bob']
    n_pe = int(0.1 * P['clock'] * (1 - np.exp(-eta * P['mu'])) * P['q'] * WIN)
    qhat = rng.binomial(n_pe, q) / n_pe
    return q, qhat, n_pe


def sessions(T, lam0, rng):
    """Poisson arrivals with a diurnal-like modulation (period 12 h)."""
    t, out = 0.0, []
    lam_max = lam0 * 1.5
    while True:
        t += rng.exponential(1 / lam_max)
        if t >= T:
            break
        if rng.uniform() > (1 + 0.5 * np.sin(2 * np.pi * t / 43200)) / 1.5:
            continue
        ci = rng.choice(len(CLASSES), p=[c[3] for c in CLASSES])
        out.append((t, ci, rng.exponential(D_MEAN)))
    return out


def demand_ratio(lam0, frac_exposed=None):
    """Mean QKD-key demand of all sessions divided by mean key supply at q0."""
    active = lam0 * D_MEAN
    dem = active * ELL / T_R
    return dem / key_rate(0.02)


def run(policy, qtrue, qhat, sess, T, B_res=None, hyst=0.01, q_th=None, r_min=None,
        use_shelf=True, use_hyst=True, use_rate=True, use_health_gate=True):
    q_th = Q_TH if q_th is None else q_th
    n = len(qtrue)
    supply = key_rate(qtrue) * WIN                     # bits distilled per window
    # link-health state H per window (QBER with optional hysteresis, and rate)
    rate_ok = (key_rate(qhat) >= (r_min or 0.0)) if use_rate else np.ones(n, bool)
    healthy = np.zeros(n, bool)
    on = True
    for i in range(n):
        if use_hyst and policy == 'HyQS':
            if on and qhat[i] >= q_th:
                on = False
            elif (not on) and qhat[i] <= q_th - hyst:
                on = True
        else:
            on = qhat[i] < q_th
        healthy[i] = on and rate_ok[i]
    # epochs
    ev = []
    for sid, (t0, ci, d) in enumerate(sess):
        k = 0
        while t0 + k * T_R < min(T, t0 + d) or k == 0:
            ev.append((t0 + k * T_R, sid, ci))
            k += 1
    ev.sort()
    B = B_MAX / 2
    w_done = -1
    last = {}
    stats = dict(exp_ep=0, exp_qkd=0, nonexp_qkd=0, ep=0, flaps=0, risk_exp=0.0, bits_used=0)
    exposed = [c[1] + c[2] > Z_MIN for c in CLASSES]
    for t, sid, ci in ev:
        w = min(int(t / WIN), n - 1)
        while w_done < w:
            w_done += 1
            B = min(B_MAX, B + supply[w_done])
        if policy == 'PQC only':
            layers = 'PQC'
        elif policy == 'Fixed hybrid':
            layers = 'C+PQC'
        else:
            if policy == 'Fixed 3-layer':
                ok = B >= ELL
            elif policy == 'Threshold':
                ok = healthy[w] and B >= ELL
            else:  # HyQS
                if not use_shelf:
                    ok = B >= ELL and healthy[w]
                elif exposed[ci]:
                    ok = B >= ELL
                else:
                    gate = healthy[w] if use_health_gate else True
                    ok = gate and (B - ELL) >= B_res
            if ok:
                B -= ELL
                stats['bits_used'] += ELL
            layers = 'HyQS' if ok else 'C+PQC'
        use = layers == 'HyQS'
        stats['ep'] += 1
        if sid in last and last[sid] != use:
            stats['flaps'] += 1
        last[sid] = use
        if exposed[ci]:
            stats['exp_ep'] += 1
            stats['exp_qkd'] += use
            stats['risk_exp'] += RISK[layers]
        else:
            stats['nonexp_qkd'] += use
    res = dict(policy=policy,
               exposed_coverage=stats['exp_qkd'] / max(stats['exp_ep'], 1),
               qkd_to_nonexposed=stats['nonexp_qkd'] / max(stats['exp_qkd'] + stats['nonexp_qkd'], 1),
               mean_risk_exposed=stats['risk_exp'] / max(stats['exp_ep'], 1),
               flaps_per_100_sessions=100 * stats['flaps'] / max(len(sess), 1),
               epochs=stats['ep'], sessions=len(sess))
    return res


FRAC_EXP = sum(c[3] for c in CLASSES if c[1] + c[2] > Z_MIN)


def defaults(lam0):
    exp_demand = lam0 * D_MEAN * FRAC_EXP * ELL / T_R          # bits/s
    return dict(B_res=exp_demand * 300.0, r_min=0.25 * exp_demand)
