"""Turns out/results_*.json into LaTeX macros and table bodies so every
number in the revised manuscript comes straight from the experiment output."""
import json, os, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
DST = sys.argv[2] if len(sys.argv) > 2 else 'gen'
os.makedirs(DST, exist_ok=True)
R = {}
for f in os.listdir(OUT):
    if f.startswith('results_') and f.endswith('.json'):
        R.update(json.load(open(os.path.join(OUT, f))))

M = []


def mac(name, val):
    M.append(f'\\newcommand{{\\{name}}}{{{val}}}')


def sci(x, d=2):
    if x == 0:
        return '0'
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return f'{m:.{d-1}f}\\times10^{{{e}}}'


pc = lambda x: f'{100*x:.1f}'

# failure
F = R['failure']
mac('Ppqc', f'${sci(F["P_pqc"], 3)}$'); mac('PpqcNoS', f'${sci(F["P_pqc_without_s"], 3)}$')
mac('Pcpqc', f'${sci(F["P_cpqc"], 3)}$'); mac('Phyqs', f'${sci(F["P_hyqs"], 3)}$')
mac('Gain', f'{F["gain"]:.1f}')
mac('MCpqc', f'${sci(F["mc"]["pqc"], 3)}$'); mac('MCcpqc', f'${sci(F["mc"]["cpqc"], 3)}$'); mac('MChyqs', f'${sci(F["mc"]["hyqs"], 3)}$')
g = F['gain_kappa']
mac('GainKa', f'{g["0"]["k01"]:.1f}'); mac('GainKb', f'{g["0"]["k05"]:.1f}'); mac('GainKc', f'{g["0"]["k1"]:.1f}')
mac('GainAa', f'{g["0.0001"]["k0"]:.1f}'); mac('GainAb', f'{g["0.001"]["k0"]:.1f}')
mac('KappaTwo', f'{F["kappa_gain_below_2"]:.1f}')
# qkd
Q = R['qkd']
md = Q['max_distance_km']
mac('MDasym', f'{md["asym"]:.0f}'); mac('MDten', f'{md["N1e10"]:.0f}'); mac('MDnine', f'{md["N1e9"]:.0f}')
mac('MDeight', f'{md["N1e8"]:.0f}'); mac('MDnodecoy', f'{md["nodecoy"]:.0f}')
th = Q['q_threshold']
mac('QthFiftyAsym', pc(th['50km/None'])); mac('QthFiftyTen', pc(th['50km/10000000000.0']))
mac('QthFiftyEight', pc(th['50km/100000000.0'])); mac('QthTenAsym', pc(th['10km/None']))
mac('QthHundredTen', pc(th['100km/10000000000.0']))
rb = Q['rate_bps_N1e10']
mac('RateFifty', f'{rb["50km"]/1000:.2f}'); mac('RateTen', f'{rb["10km"]/1000:.1f}'); mac('RateHundred', f'{rb["100km"]:.0f}')
# policy
Pp = R['policy']
mac('QthPol', pc(Pp['q_th'])); mac('FracExp', f'{100*Pp["frac_exposed"]:.0f}')
mac('Bres', f'{Pp["defaults_rho2"]["B_res"]/1e6:.2f}'); mac('Rmin', f'{Pp["defaults_rho2"]["r_min"]:.0f}')
mac('Npe', f'{Pp["n_pe"]:,}'.replace(',', '{,}')); mac('NSeeds', str(len(Pp['seeds'])))
sw = Pp['health_switches_seed1']; mac('SwNo', str(sw['no_hyst'])); mac('SwHy', str(sw['hyst']))
t2 = Pp['table_rho2']; t1 = Pp['table_rho1']
for key, tab in (('Two', t2), ('One', t1)):
    for pol, tag in (('Fixed 3-layer', 'Fix'), ('Threshold', 'Thr'), ('HyQS', 'Hy')):
        mac(f'Cov{tag}{key}', pc(tab[pol]['exposed_coverage'][0]))
        mac(f'Waste{tag}{key}', pc(tab[pol]['qkd_to_nonexposed'][0]))
        mac(f'Risk{tag}{key}', f'${sci(tab[pol]["mean_risk_exposed"][0])}$')
        mac(f'Flap{tag}{key}', f'{tab[pol]["flaps_per_100_sessions"][0]:.1f}')
sweepH = Pp['sweep']['HyQS']; sweepF = Pp['sweep']['Fixed 3-layer']
mac('CovHyFour', pc(sweepH['4.0']['exposed_coverage'][0])); mac('CovFixFour', pc(sweepF['4.0']['exposed_coverage'][0]))
mac('CovHyQuarter', pc(sweepH['0.25']['exposed_coverage'][0])); mac('CovFixQuarter', pc(sweepF['0.25']['exposed_coverage'][0]))
rs = Pp['reserve_sweep']
mac('CovResZero', pc(rs['0']['exposed_coverage'][0])); mac('CovResSixty', pc(rs['60']['exposed_coverage'][0]))
mac('CovResLong', pc(rs['1800']['exposed_coverage'][0]))
riskratio = t2['Fixed hybrid']['mean_risk_exposed'][0] / t2['HyQS']['mean_risk_exposed'][0]
mac('RiskRatioTwo', f'{riskratio:.1f}')
mac('RiskRatioFixTwo', f'{t2["Fixed 3-layer"]["mean_risk_exposed"][0]/t2["HyQS"]["mean_risk_exposed"][0]:.1f}')


def row(name, d, bold=False):
    f = lambda v, p=1, s=100: f'{s*v[0]:.{p}f} $\\pm$ {s*v[1]:.{p}f}'
    r = d['mean_risk_exposed']
    cells = [name, f(d['exposed_coverage']), f(d['qkd_to_nonexposed']),
             f'${sci(r[0])}$', f(d['flaps_per_100_sessions'], 1, 1)]
    if bold:
        cells = ['\\textbf{' + c + '}' for c in cells]
    return ' & '.join(cells) + r' \\'


with open(os.path.join(DST, 'tab_policy.tex'), 'w') as fh:
    for pol in ('PQC only', 'Fixed hybrid', 'Fixed 3-layer', 'Threshold', 'HyQS'):
        name = {'Fixed hybrid': 'Fixed classical + PQC', 'Threshold': 'Threshold rule (QBER, rate)', 'HyQS': 'HyQS (this paper)',
                'Fixed 3-layer': 'Fixed three-layer'}.get(pol, pol)
        fh.write(row(name, t2[pol], pol == 'HyQS') + '\n')
with open(os.path.join(DST, 'tab_ablation.tex'), 'w') as fh:
    for k, d in Pp['ablation_rho2'].items():
        k = k.replace('threshold 9.8 % (Eq. 8) instead of 6.0 %', 'idealised $Q_{\\mathrm{th}}=9.8$\\% instead of 6.0\\%').replace('%', '\\%') if 'Eq. 8' not in k else 'idealised $Q_{\\mathrm{th}}=9.8$\\% instead of 6.0\\%'
        fh.write(row(k, d, k.startswith('HyQS')) + '\n')

# bench
B = R['bench']
orig = {'classical': ('0.353 $\\pm$ 0.003', '0.358 $\\pm$ 0.003'), 'pqc': ('0.227 $\\pm$ 0.008', '10.68 $\\pm$ 0.04'),
        'hybrid': ('0.566 $\\pm$ 0.009', '11.02 $\\pm$ 0.04'), 'hyqs': ('0.580 $\\pm$ 0.010', '11.07 $\\pm$ 0.05')}
names = {'classical': 'Classical (X25519 + Ed25519)', 'pqc': 'PQC only (ML-KEM-768 + ML-DSA-65)',
         'hybrid': 'Hybrid (classical + PQC, dual signatures)', 'hyqs': 'HyQS (hybrid + QKD key and policy check)',
         'hyqs+slh': 'HyQS + SLH-DSA-128s (third signature)'}
fmt = lambda d: f'{d["mean"]:.3f} $\\pm$ {d["ci"]:.3f}' if d['mean'] < 1 else (f'{d["mean"]:.2f} $\\pm$ {d["ci"]:.2f}' if d['mean'] < 100 else f'{d["mean"]:.0f} $\\pm$ {d["ci"]:.0f}')
with open(os.path.join(DST, 'tab_bench.tex'), 'w') as fh:
    for c in ('classical', 'pqc', 'hybrid', 'hyqs', 'hyqs+slh'):
        lo = B.get(f'liboqs/{c}'); pq = B[f'pqcrypto/{c}']
        o = orig.get(c, ('--', '--'))
        fh.write(' & '.join([names[c], f'{pq["bytes"]:,}'.replace(',', '{,}'), o[0], fmt(lo) if lo else '--', o[1], fmt(pq)]) + r' \\' + '\n')
cvs = [v['between_session_cv'] for v in B.values()]
mac('CVmax', f'{100*max(cvs):.1f}')
mac('BhyLib', f'{B["liboqs/hybrid"]["mean"]:.3f}'); mac('BclLib', f'{B["liboqs/classical"]["mean"]:.3f}')
mac('BhyqsLib', f'{B["liboqs/hyqs"]["mean"]:.3f}'); mac('BhyqsPq', f'{B["pqcrypto/hyqs"]["mean"]:.2f}')
mac('BdiffLib', f'{B["liboqs/hybrid"]["mean"]-B["liboqs/classical"]["mean"]:.2f}')
mac('BratioHy', f'{B["pqcrypto/hyqs"]["mean"]/B["liboqs/hyqs"]["mean"]:.0f}')
mac('BslhPq', f'{B["pqcrypto/hyqs+slh"]["mean"]:.0f}')
mac('BhyLibMed', f'{B["liboqs/hybrid"]["median"]:.3f}'); mac('BhyLibPn', f'{B["liboqs/hybrid"]["p95"]:.3f}')
# postproc
PPR = R['postproc']
fe = [r['f_ec'] for r in PPR]
mac('FecMin', f'{min(fe):.2f}'); mac('FecMax', f'{max(fe):.2f}')
big = [r for r in PPR if r['n'] > 900000 and r['q'] == 0.02][0]
mac('PPbigT', f'{big["total"]:.2f}'); mac('PPbigN', f'{big["n"]:,}'.replace(',', '{,}'))
mac('PPthr', f'{big["n"]/big["total"]/1e6:.1f}')
mac('PPecShare', f'{100*big["times"]["ec"]/big["total"]:.0f}')
with open(os.path.join(DST, 'tab_post.tex'), 'w') as fh:
    for r in PPR:
        t = r['times']
        fh.write(f'{r["n"]:,}'.replace(',', '{,}') + f' & {100*r["q"]:.0f}\\% & {r["f_ec"]:.2f} & {r["residual_errors"]} & '
                 f'{1000*(t["sift"]+t["pe"]):.0f} & {1000*t["ec"]:.0f} & {1000*t["pa"]:.0f} & {1000*r["total"]:.0f} \\\\\n')
# network
Nw = R['network']
with open(os.path.join(DST, 'tab_net.tex'), 'w') as fh:
    for k, v in Nw.items():
        fh.write(f'{k} & {v["bytes"]:,}'.replace(',', '{,}') + f' & {v["tcp_segments"]} & {v["frames_802154"]} & {v["airtime_ms"]:.0f} & {v["tx_energy_mJ"]:.1f} \\\\\n')
mac('NetHyFrames', str(Nw['Hybrid / HyQS (dual signatures)']['frames_802154']))
mac('NetHyAir', f'{Nw["Hybrid / HyQS (dual signatures)"]["airtime_ms"]:.0f}')
mac('NetHyE', f'{Nw["Hybrid / HyQS (dual signatures)"]["tx_energy_mJ"]:.1f}')
mac('NetClE', f'{Nw["Classical (X25519 + Ed25519)"]["tx_energy_mJ"]:.2f}')
open(os.path.join(DST, 'numbers.tex'), 'w').write('\n'.join(M) + '\n')
print('\n'.join(M))
