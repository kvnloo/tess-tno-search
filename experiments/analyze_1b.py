import json, numpy as np
from scipy.optimize import minimize
arms = ['arm0_baseline','arm1_robust_temporal','arm2_pca_whiten','arm3_subpixel_psf']
R = {a: json.load(open(f'experiments/results/exp1b_{a}.json')) for a in arms}
LV = [20.5,20.8,21.1,21.4,21.7,22.0,22.2]
def hit(r, thr): return np.array([(x['sn'] > 0) and x['sn'] >= thr and x['seg_ok'] for x in r['recovery']], float)
Vs = np.array([x['V'] for x in R[arms[0]]['recovery']]); real = np.array([x['real'] for x in R[arms[0]]['recovery']])
def v50(V, h):
    if h.min() == h.max(): return np.nan
    def nll(p):
        z = np.clip((V - p[0]) * p[1], -30, 30); pr = 1 / (1 + np.exp(z)); pr = np.clip(pr, 1e-9, 1 - 1e-9)
        return -(h * np.log(pr) + (1 - h) * np.log(1 - pr)).sum()
    r = min((minimize(nll, [m, 3.], method='Nelder-Mead') for m in (21.0, 21.6, 22.0)), key=lambda o: o.fun)
    return r.x[0] if r.x[1] > 0 else np.nan
rng = np.random.default_rng(7); out = {}
for thr in (5.5, 7.0):
    H = {a: hit(R[a], thr) for a in arms}
    # arrange per-realisation blocks for paired bootstrap
    ids = np.unique(real); idx = {r: np.where(real == r)[0] for r in ids}
    boots = []
    for _ in range(200):
        s = np.concatenate([idx[r] for r in rng.choice(ids, len(ids))]); boots.append({a: v50(Vs[s], H[a][s]) for a in arms})
    for a in arms:
        pt = v50(Vs, H[a]); b = np.array([x[a] for x in boots]); d = np.array([x[a] - x['arm0_baseline'] for x in boots])
        out[f'{a}@{thr}'] = dict(V50=pt, V50_ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
            dV50=pt - v50(Vs, H['arm0_baseline']), dV50_ci=[float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))] if a != arms[0] else None,
            recall={str(l): float(H[a][Vs == l].mean()) for l in LV}, overall=float(H[a].mean()))
json.dump(out, open('experiments/results/exp1b_summary.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, 'V50 %.2f' % v['V50'], 'ci', np.round(v['V50_ci'], 2), 'dV50 %.2f' % v['dV50'], v['dV50_ci'] and np.round(v['dV50_ci'], 2), 'rec', [round(x, 2) for x in v['recall'].values()])
print('timing/prep'); [print(a, R[a]['blind']['timing']['total'], R[a]['t_prepare_s'], R[a]['t_recovery_s']) for a in arms]
for a in arms:
    b = R[a]['blind']; print(a, {k: b[k] for k in ('ctrl_n_ge7.0','ctrl_n_ge7.0_seg','ctrl_n_ge5.5','ctrl_n_ge5.5_seg','search_n_ge5.5','tno2_sn','tno2_rank_seg','tno2_over_ctrl_max','ctrl_max_sn','ctrl_max_sn_seg')})
