"""HyQS revision experiments: regenerates every new number, table and figure
added in the revised manuscript. Fixed seeds; outputs go to ./out.

  python hyqs_revision_experiments.py all

Sections: failure  (Sect. 5.3, corrected and extended model)
          auth     (authentication-failure cases, Table 3)
          qkd      (decoy-state / finite-key / PNS key rates, Fig. 4)
          policy   (policy comparison, load sweep, ablation, Figs. 5-6, Tables 6-7)
          network  (frame counts and radio-energy estimate, Table 9)
          bench    (summary of bench_handshake.py sessions, Table 8)
          postproc (Cascade + Toeplitz post-processing timing)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.titlesize': 7.5,
                     'axes.grid': True, 'grid.alpha': 0.3, 'legend.fontsize': 5.8})
RES = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# ------------------------------------------------------------------ failure
def failure():
    p, c, s = 0.01, 1e-4, 1e-3
    P_pqc = 1 - (1 - c) * (1 - s) * (1 - p)
    P_pqc_nos = c + (1 - c) * p
    P_cp = 1 - (1 - c) * (1 - s) * (1 - p * p)
    P_hy = c + (1 - c) * (1 - (1 - s) * (1 - p * p)) * p
    r = dict(P_pqc=P_pqc, P_pqc_without_s=P_pqc_nos, P_cpqc=P_cp, P_hyqs=P_hy, gain=P_cp / P_hy)
    # independent-failure numbers of Eq. (4), p=0.01, c=1e-3
    c2 = 1e-3
    r['indep'] = [c2 + (1 - c2) * p ** n for n in (1, 2, 3)]
    # Monte-Carlo check
    rng = np.random.default_rng(7)
    n = 3_000_000
    C = rng.random(n) < c; S = rng.random(n) < s
    B = rng.random((3, n)) < p
    mc_pqc = (C | S | B[1]).mean()
    mc_cp = (C | S | (B[0] & B[1])).mean()
    mc_hy = (C | ((S | (B[0] & B[1])) & B[2])).mean()
    r['mc'] = dict(pqc=mc_pqc, cpqc=mc_cp, hyqs=mc_hy)

    # extended model: coupling kappa of QKD key delivery to the shared stack,
    # and probability a that authentication is defeated in real time
    def P_ext(kappa, a, s=s):
        brk = s * (kappa + (1 - kappa) * p) + (1 - s) * p * p * p
        return 1 - (1 - c) * (1 - a) * (1 - brk)

    def P_cp_ext(a, s=s):
        return 1 - (1 - c) * (1 - a) * (1 - (s + (1 - s) * p * p))

    kap = np.linspace(0, 1, 101)
    gains = {a: P_cp_ext(a) / np.array([P_ext(k, a) for k in kap]) for a in (0, 1e-4, 1e-3)}
    r['gain_kappa'] = {str(a): dict(k0=float(g[0]), k01=float(np.interp(0.1, kap, g)), k05=float(np.interp(0.5, kap, g)),
                                    k1=float(g[-1])) for a, g in gains.items()}
    # kappa at which gain falls below 2 (a=0)
    g0 = gains[0]
    r['kappa_gain_below_2'] = float(kap[np.argmax(g0 < 2)])
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.0))
    for a, g in gains.items():
        ax[0].plot(kap, g, label=f'a = {a:g}')
    ax[0].set_yscale('log'); ax[0].set_xlabel('coupling κ of QKD key delivery to shared stack')
    ax[0].set_ylabel('P(C+PQC) / P(HyQS)'); ax[0].legend(); ax[0].set_title('(a) Gain vs. correlation')
    ss = np.logspace(-6, -1, 60)
    for k in (0, 0.1, 0.5):
        ax[1].plot(ss, [P_ext(k, 0, s=x) for x in ss], label=f'HyQS, κ = {k}')
    ax[1].plot(ss, [P_cp_ext(0, s=x) for x in ss], 'k--', label='Classical + PQC')
    ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('shared-software failure prob. s')
    ax[1].set_ylabel('P(key compromised)'); ax[1].legend(); ax[1].set_title('(b) Compromise probability')
    save(fig, 'fig_corr_extended')
    RES['failure'] = r
    print('failure', json.dumps(r, indent=1))


# ------------------------------------------------------------------ auth
def auth():
    """Session-key outcome when authentication fails at session time.
    Passive (HNDL) adversaries are unaffected by later signature breaks."""
    cfgs = {'PQC only (ML-DSA)': ['ml'], 'Classical + PQC (Ed25519 + ML-DSA)': ['ed', 'ml'],
            'HyQS (Ed25519 + ML-DSA)': ['ed', 'ml'], 'HyQS + SLH-DSA': ['ed', 'ml', 'slh']}
    cases = [('ML-DSA broken after the session', set()),
             ('ML-DSA forgeable during the session', {'ml'}),
             ('CRQC and ML-DSA forgery during the session', {'ed', 'ml'}),
             ('CRQC, ML-DSA and SLH-DSA forgeries during the session', {'ed', 'ml', 'slh'})]
    rows = []
    for name, broken in cases:
        row = [name]
        for cfg, sigs in cfgs.items():
            mitm = all(x in broken for x in sigs)
            row.append('Exposed (active MITM)' if mitm else 'Secure*')
        rows.append(row)
    RES['auth'] = dict(cols=list(cfgs), rows=rows)
    print('auth', rows)


# ------------------------------------------------------------------ qkd
def qkd():
    from qkd_model import decoy_rate, nodecoy_rate, max_distance, P
    from scipy.optimize import brentq
    Ls = np.linspace(0, 160, 161)
    curves = {'Decoy, asymptotic': [decoy_rate(L) for L in Ls],
              'Decoy, N = 1e10': [decoy_rate(L, N=1e10) for L in Ls],
              'Decoy, N = 1e8': [decoy_rate(L, N=1e8) for L in Ls],
              'No decoy (PNS-limited)': [nodecoy_rate(L) for L in Ls]}
    md = {'asym': max_distance(decoy_rate), 'N1e10': max_distance(decoy_rate, N=1e10),
          'N1e9': max_distance(decoy_rate, N=1e9), 'N1e8': max_distance(decoy_rate, N=1e8),
          'nodecoy': max_distance(nodecoy_rate)}
    thr = {}
    for L in (10, 25, 50, 75, 100):
        for N in (None, 1e10, 1e8):
            try:
                thr[f'{L}km/{N}'] = brentq(lambda q: decoy_rate(L, e_d=q, N=N) - 1e-12, 1e-3, 0.2)
            except ValueError:
                thr[f'{L}km/{N}'] = 0.0
    rate_bps = {f'{L}km': decoy_rate(L, N=1e10) * P['clock'] for L in (10, 25, 50, 75, 100)}
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.0))
    for k, v in curves.items():
        v = np.array(v); v[v <= 0] = np.nan
        ax[0].plot(Ls, v, label=k)
    ax[0].set_yscale('log'); ax[0].set_ylim(1e-8, 1e-2); ax[0].set_xlabel('fibre length L (km)')
    ax[0].set_ylabel('secret bits per pulse'); ax[0].legend(); ax[0].set_title('(a) Decoy-state BB84 key rate')
    for N, st in ((None, '-'), (1e10, '--'), (1e8, ':')):
        qq = []
        for L in Ls:
            try:
                qq.append(brentq(lambda q: decoy_rate(L, e_d=q, N=N) - 1e-12, 1e-3, 0.2))
            except ValueError:
                qq.append(np.nan)
        ax[1].plot(Ls, 100 * np.array(qq), st, label='asymptotic' if N is None else f'N = {N:.0e}')
    ax[1].axhline(9.8, color='grey', lw=0.8, label='idealised BB84, f = 1.16')
    ax[1].set_xlabel('fibre length L (km)'); ax[1].set_ylabel('QBER threshold (%)'); ax[1].set_ylim(0, 12)
    ax[1].legend(loc='lower left'); ax[1].set_title('(b) Admissible QBER')
    save(fig, 'fig_decoy')
    RES['qkd'] = dict(max_distance_km=md, q_threshold=thr, rate_bps_N1e10=rate_bps, params=P)
    print('qkd', json.dumps(RES['qkd'], indent=1, default=str))


# ------------------------------------------------------------------ policy
POLS = ['PQC only', 'Fixed hybrid', 'Fixed 3-layer', 'Threshold', 'HyQS']
COL = {'PQC only': 'C0', 'Fixed hybrid': 'C1', 'Fixed 3-layer': 'C2', 'Threshold': 'C3', 'HyQS': 'C4'}


def policy(seeds=range(1, 11), T=43200):
    import policy_sim as ps
    loads = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    lam_for = lambda rho: rho / ps.demand_ratio(1.0)
    traces = {sd: ps.qber_trace(T, np.random.default_rng(sd)) for sd in seeds}
    sweep = {pol: {rho: [] for rho in loads} for pol in POLS}
    for rho in loads:
        lam = lam_for(rho)
        d = ps.defaults(lam)
        for sd in seeds:
            q, qh, _ = traces[sd]
            S = ps.sessions(T, lam, np.random.default_rng(1000 + sd))
            for pol in POLS:
                sweep[pol][rho].append(ps.run(pol, q, qh, S, T, **d))
        print('rho', rho, 'done', flush=True)

    def agg(lst, key):
        return ci95([r[key] for r in lst])

    table = {pol: {k: agg(sweep[pol][2.0], k) for k in ('exposed_coverage', 'qkd_to_nonexposed', 'mean_risk_exposed', 'flaps_per_100_sessions')}
             for pol in POLS}
    table1 = {pol: {k: agg(sweep[pol][1.0], k) for k in ('exposed_coverage', 'qkd_to_nonexposed', 'mean_risk_exposed', 'flaps_per_100_sessions')}
              for pol in POLS}
    # ablation at rho = 2
    lam = lam_for(2.0); d = ps.defaults(lam)
    variants = {'HyQS (full)': {}, 'without shelf-life priority': dict(use_shelf=False),
                'without hysteresis': dict(use_hyst=False), 'without rate check': dict(use_rate=False),
                'without health gate on reserve': dict(use_health_gate=False),
                'threshold 9.8 % (Eq. 8) instead of 6.0 %': dict(q_th=0.098)}
    abl = {}
    for name, kw in variants.items():
        lst = []
        for sd in seeds:
            q, qh, _ = traces[sd]
            S = ps.sessions(T, lam, np.random.default_rng(1000 + sd))
            lst.append(ps.run('HyQS', q, qh, S, T, **d, **kw))
        abl[name] = {k: agg(lst, k) for k in ('exposed_coverage', 'qkd_to_nonexposed', 'mean_risk_exposed', 'flaps_per_100_sessions')}
    # reserve-size sweep
    res_sweep = {}
    for mult in (0, 60, 300, 900, 1800):
        dd = dict(d, B_res=d['B_res'] / 300 * mult)
        lst = []
        for sd in seeds:
            q, qh, _ = traces[sd]
            S = ps.sessions(T, lam, np.random.default_rng(1000 + sd))
            lst.append(ps.run('HyQS', q, qh, S, T, **dd))
        res_sweep[mult] = {k: agg(lst, k) for k in ('exposed_coverage', 'qkd_to_nonexposed')}
    # figure: load sweep
    fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.0))
    for pol in POLS:
        m = [agg(sweep[pol][r], 'exposed_coverage') for r in loads]
        rk = [agg(sweep[pol][r], 'mean_risk_exposed') for r in loads]
        fl = [agg(sweep[pol][r], 'flaps_per_100_sessions') for r in loads]
        mk = 'o' if pol == 'HyQS' else '.'
        ax[0].errorbar(loads, [x[0] for x in m], yerr=[x[1] for x in m], marker=mk, ms=3, capsize=2, label=pol, lw=1, color=COL[pol])
        ax[1].errorbar(loads, [x[0] for x in rk], yerr=[x[1] for x in rk], marker=mk, ms=3, capsize=2, lw=1, color=COL[pol])
        if pol in ('Fixed 3-layer', 'Threshold', 'HyQS'):
            ax[2].errorbar(loads, [x[0] for x in fl], yerr=[x[1] for x in fl], marker=mk, ms=3, capsize=2, lw=1, label=pol, color=COL[pol])
    for a_ in ax: a_.set_xticks([0.25, 1, 2, 3, 4]); a_.set_xticklabels(['0.25', '1', '2', '3', '4'])
    ax[0].set_xlabel('QKD key demand / supply ρ'); ax[0].set_ylabel('QKD coverage of exposed epochs')
    ax[0].set_title('(a) Coverage of exposed data'); ax[0].legend(loc='lower left')
    ax[1].set_yscale('log'); ax[1].set_xlabel('QKD key demand / supply ρ'); ax[1].set_ylabel('mean model P(compromise)')
    ax[1].set_title('(b) Risk of exposed data')
    ax[2].set_xlabel('QKD key demand / supply ρ'); ax[2].set_ylabel('layer changes / 100 sessions')
    ax[2].set_title('(c) Mid-session layer changes'); ax[2].legend()
    save(fig, 'fig_policy')
    # timeline figure for one seed
    q, qh, npe = traces[1]
    t = np.arange(len(q)) * ps.WIN / 3600
    on_h, on = [], True
    for x in qh:
        if on and x >= ps.Q_TH:
            on = False
        elif (not on) and x <= ps.Q_TH - 0.01:
            on = True
        on_h.append(on)
    on_n = qh < ps.Q_TH
    sel = (t >= 0) & (t <= 12)
    fig, ax = plt.subplots(2, 1, figsize=(6.6, 2.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax[0].plot(t[sel], 100 * qh[sel], lw=0.6, label='estimated QBER')
    ax[0].axhline(100 * ps.Q_TH, color='r', lw=0.8, label=f'Q_th = {100*ps.Q_TH:.1f} %')
    ax[0].axhline(100 * (ps.Q_TH - 0.01), color='r', ls=':', lw=0.8, label='re-admit level')
    ax[0].set_ylabel('QBER (%)'); ax[0].legend(loc='upper right', ncol=3)
    ax[1].step(t[sel], np.array(on_n)[sel] + 0.02, lw=0.8, label='no hysteresis')
    ax[1].step(t[sel], np.array(on_h)[sel] - 0.02, lw=0.8, label='HyQS (hysteresis 1 %)')
    ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(['down', 'healthy']); ax[1].set_xlabel('time (h)')
    ax[1].legend(loc='lower right', ncol=2)
    save(fig, 'fig_timeline')
    switches = dict(no_hyst=int(np.sum(np.diff(on_n.astype(int)) != 0)), hyst=int(np.sum(np.diff(np.array(on_h).astype(int)) != 0)))
    RES['policy'] = dict(table_rho2=table, table_rho1=table1, ablation_rho2=abl, reserve_sweep=res_sweep,
                         loads=loads, q_th=ps.Q_TH, key_rate_q0=float(ps.key_rate(0.02)), frac_exposed=ps.FRAC_EXP,
                         defaults_rho2=d, lam_rho2=lam, n_pe=npe, health_switches_seed1=switches,
                         seeds=list(seeds), T=T,
                         sweep={pol: {str(r): {k: agg(sweep[pol][r], k) for k in ('exposed_coverage', 'mean_risk_exposed', 'flaps_per_100_sessions', 'qkd_to_nonexposed')} for r in loads} for pol in POLS})
    print('policy', json.dumps(RES['policy'], indent=1, default=str))


# ------------------------------------------------------------------ network
def network():
    cfg = {'Classical (X25519 + Ed25519)': 128, 'PQC only (ML-KEM-768 + ML-DSA-65)': 5581,
           'Hybrid / HyQS (dual signatures)': 5709, 'HyQS + SLH-DSA-128s': 5709 + 7856,
           'IoT profile (X25519 + ML-KEM-512 + ML-DSA-44)': 64 + 800 + 768 + 64 + 2420}
    MSS, FRAG = 1460, 96            # TCP MSS; usable 6LoWPAN payload per 127-B 802.15.4 frame
    AIR = 127 * 8 / 250e3           # s per full 802.15.4 frame at 250 kbit/s
    P_TX = 17.4e-3 * 3.0            # W, CC2420 transmit at 0 dBm, 3 V
    rows = {}
    for k, b in cfg.items():
        fr = int(np.ceil(b / FRAG))
        rows[k] = dict(bytes=b, tcp_segments=int(np.ceil(b / MSS)), frames_802154=fr,
                       airtime_ms=fr * AIR * 1e3, tx_energy_mJ=fr * AIR * P_TX * 1e3)
    RES['network'] = rows
    print('network', json.dumps(rows, indent=1))


# ------------------------------------------------------------------ bench
def bench():
    files = sorted(f for f in os.listdir(OUT) if f.startswith('bench_session') and f.endswith('.json'))
    sess = [json.load(open(os.path.join(OUT, f))) for f in files]
    keys = list(sess[0].keys())
    out = {}
    for k in keys:
        allv = np.concatenate([np.array(s[k]['raw']) for s in sess])
        means = [s[k]['mean'] for s in sess]
        m, h = ci95(allv)
        out[k] = dict(mean=m, ci=h, median=float(np.median(allv)), p95=float(np.percentile(allv, 95)),
                      session_means=means, between_session_cv=float(np.std(means, ddof=1) / np.mean(means)) if len(means) > 1 else 0,
                      bytes=sess[0][k]['bytes'], n=int(len(allv)))
    RES['bench'] = out
    print('bench', json.dumps(out, indent=1))


def postproc():
    import postproc as pp
    rows = []
    for n in (2 ** 16, 2 ** 18, 2 ** 20):
        for q in (0.02, 0.04):
            r = pp.run_block(n, q, seed=int(np.log2(n)) * 100 + int(q * 1000))
            rows.append(r)
            print('postproc', n, q, round(r['f_ec'], 3), r['residual_errors'], round(r['total'], 3), flush=True)
    RES['postproc'] = rows


def policy_plot():
    """Redraw Fig. (policy) from out/results_policy.json without re-simulating."""
    r = json.load(open(os.path.join(OUT, 'results_policy.json')))['policy']
    loads = r['loads']
    fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.0))
    for pol in POLS:
        d = r['sweep'][pol]
        g = lambda k: ([d[str(x)][k][0] for x in loads], [d[str(x)][k][1] for x in loads])
        mk = 'o' if pol == 'HyQS' else '.'
        m, e = g('exposed_coverage'); ax[0].errorbar(loads, m, yerr=e, marker=mk, ms=3, capsize=2, lw=1, label=pol, color=COL[pol])
        m, e = g('mean_risk_exposed'); ax[1].errorbar(loads, m, yerr=e, marker=mk, ms=3, capsize=2, lw=1, color=COL[pol])
        if pol in ('Fixed 3-layer', 'Threshold', 'HyQS'):
            m, e = g('flaps_per_100_sessions'); ax[2].errorbar(loads, m, yerr=e, marker=mk, ms=3, capsize=2, lw=1, label=pol, color=COL[pol])
    for a_ in ax:
        a_.set_xticks([0.25, 1, 2, 3, 4]); a_.set_xticklabels(['.25', '1', '2', '3', '4']); a_.set_xlabel('demand / supply ρ')
    ax[0].set_ylabel('QKD coverage, exposed'); ax[0].set_title('(a) Coverage'); ax[0].legend(loc='lower left')
    ax[1].set_yscale('log'); ax[1].set_ylabel('model P(compromise)'); ax[1].set_title('(b) Risk of exposed data')
    ax[2].set_ylabel('changes / 100 sessions'); ax[2].set_title('(c) Layer changes'); ax[2].legend()
    save(fig, 'fig_policy')


if __name__ == '__main__':
    what = sys.argv[1:] or ['all']
    fns = dict(failure=failure, auth=auth, qkd=qkd, policy=policy, network=network, bench=bench, postproc=postproc, policy_plot=policy_plot)
    for k in (fns if 'all' in what else what):
        fns[k]()
    path = os.path.join(OUT, 'results_' + '_'.join(what) + '.json')
    json.dump(RES, open(path, 'w'), indent=1, default=str)
