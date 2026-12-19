"""EXP02 runner (boat.dev only). Phases follow experiments/prereg_exp02.md exactly:
  train  : arm3 e2e positives + cadence-block permutation negatives on the 2 Train tiles -> fit LogReg (primary) + HGB
  cal    : per-arm TR + permutation controls on the 2 Cal tiles -> frozen equal-FAR cuts; Cal ML positives -> frozen 95%-recall thresholds
  test   : the single Test pass (Gate 1, Gate 2, Gate 3, TNO-2 positive controls) with everything above frozen
usage: python experiments/exp02_run.py train|cal|test [--smoke]"""
import sys, os, json, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp02_core as E, vec_stack as V, fastsearch as F, pipeline as P
from exp02_freeze import TILES, TNO2
PH = sys.argv[1]; SMOKE = '--smoke' in sys.argv
CK = os.path.join(E.SCR, 'ck'); os.makedirs(CK, exist_ok=True); os.makedirs(E.RES, exist_ok=True)
MAN = json.load(open(os.path.join(E.ROOT, 'experiments', 'exp02_frozen_manifest.json')))
AREA = {r['tile_id']: r['usable_deg2'] for r in MAN['tiles']}
CFG = dict(R_train=24, K_train=6, R_cal_pos=16, K_cal=4, R_local=48, R_e2e=24, R_eprf=12, K_test=4,
           alpha_raw=10.0, alpha_seg=2.0, pool_sn=5.0, seeds=dict(train=11, cal=22, test=33), perm_seed0=1000)
if SMOKE: CFG.update(R_train=2, K_train=1, R_cal_pos=2, K_cal=1, R_local=4, R_e2e=2, R_eprf=2, K_test=1)
ARMN = list(E.ARMS); TILE_IDX = {t: i for i, t in enumerate(TILES)}
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def ck(name, fn):
    p = os.path.join(CK, ('smoke_' if SMOKE else '') + name + '.pkl')
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    v = fn(); pickle.dump(v, open(p, 'wb')); return v

_CTX = {}
def ctx(tid):
    if tid not in _CTX:
        fr = E.load_tile(tid); fb, psfs = E.starsub(fr); _CTX[tid] = (fr, fb, psfs, E.base_cube(fr, fb))
    return _CTX[tid]

def slim(x): return {k: x[k] for k in ('x0', 'y0', 'vx', 'vy', 'sn', 'seg_ok', 'chi2', 'regime')}

def local_norms(d, fr, bl):
    """fast: blind fast-regime norm (exp01 injrec protocol); slow: robust scatter of group-1 S/N maps over the slow grid."""
    cube = E.build_cube(d, fr['tref'], 4.8)
    v = P.velocity_grid(fr['theta0'], rmin=F.SLOW[0], rmax=F.SLOW[1], step=0.04)[::7]
    _, _, ns = V.search_grid(cube, v, 6, sample_every=1)
    return dict(fast=float(bl['norms']['fast+1']), slow=float(ns))

def pos_rows(d, fr, srcs, bl, tag):
    """match blind detections to truth (after the search); features for matched in-support dets with S/N>=pool_sn."""
    got, _ = E.match(bl['search'], srcs); rows, X = [], []
    for s, g in zip(srcs, got):
        rows.append(dict(tag=tag, V=s['V'], regime=s['regime'], hit_sn=(g['sn'] if g else None), seg_ok=(g['seg_ok'] if g else None)))
        if g is not None and g['sn'] >= CFG['pool_sn'] and E.in_support(g):
            f = E.feats(d, fr['tref'], fr['dist'], g)
            if f is not None: X.append(f + [g['seg_ok'], g['vx'], g['vy'], g['x0'], g['y0']])
    return rows, X

def neg_X(d, fr, dets):
    X = []
    for g in dets:
        if g['sn'] >= CFG['pool_sn'] and E.in_support(g):
            f = E.feats(d, fr['tref'], fr['dist'], g)
            if f is not None: X.append(f + [g['seg_ok'], g['vx'], g['vy'], g['x0'], g['y0']])
    return X

def inj_cube(fr, fb, srcs): return E.base_cube(fr, E.inject_gauss(fr, fb, srcs))

# ------------------------------------------------------------------------------------------------ TRAIN
def phase_train():
    out = dict(cfg=CFG, tiles={})
    for tid in [t for t in TILES if TILES[t][0] == 'train']:
        fr, fb, psfs, b = ctx(tid); d0 = E.prepare('arm3_subpixel_psf', b)
        def pos():
            P_, rows = [], []
            for r in range(CFG['R_train']):
                srcs = E.realization_sources(fr, r, CFG['seeds']['train'] * 100 + TILE_IDX[tid])
                d = E.prepare('arm3_subpixel_psf', inj_cube(fr, fb, srcs)); bl = E.blind(d, fr['theta0'], fr['tref'], signs=(1,))
                rr, X = pos_rows(d, fr, srcs, bl, f'{tid}:{r}'); P_ += X; rows += rr; log('train pos', tid, r, len(X))
            return P_, rows
        Xp, rows = ck(f'train_pos_{tid}', pos)
        def neg():
            N_ = []
            for k in range(CFG['K_train']):
                dp = E.permute(d0, CFG['perm_seed0'] + 10 * TILE_IDX[tid] + k); bl = E.blind(dp, fr['theta0'], fr['tref'], signs=(1,))
                N_ += neg_X(dp, fr, bl['search']); log('train neg', tid, k, len(N_))
            return N_
        Xn = ck(f'train_neg_{tid}', neg)
        out['tiles'][tid] = dict(n_pos=len(Xp), n_neg=len(Xn), n_inj=len(rows), Xp=Xp, Xn=Xn)
    Xp = np.array([x for t in out['tiles'].values() for x in t['Xp']], float); Xn = np.array([x for t in out['tiles'].values() for x in t['Xn']], float)
    gp = np.array([i for i, t in enumerate(out['tiles'].values()) for _ in t['Xp']]); gn = np.array([i for i, t in enumerate(out['tiles'].values()) for _ in t['Xn']])
    models = fit(Xp, Xn, gp, gn); pickle.dump(models, open(os.path.join(E.SCR, ('smoke_' if SMOKE else '') + 'exp02_models.pkl'), 'wb'))
    summ = dict(cfg=CFG, n_pos=len(Xp), n_neg=len(Xn), per_tile={t: dict(n_pos=v['n_pos'], n_neg=v['n_neg'], n_inj=v['n_inj']) for t, v in out['tiles'].items()},
                features=E.FEATS, models=list(models), train_auc={k: float(auc(m, Xp, Xn)) for k, m in models.items()})
    E.dump(summ, os.path.join(E.RES, ('smoke_' if SMOKE else '') + 'exp02_train.json')); log(json.dumps(summ))

def tile_weights(g):
    """each Train tile gets equal total weight within a class (the S3 sparse tile yields ~30x more permutation negatives)."""
    u, c = np.unique(g, return_counts=True); m = dict(zip(u, c)); return np.array([len(g) / (len(u) * m[x]) for x in g])

def fit(Xp, Xn, gp, gn):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    X = np.r_[Xp, Xn]; y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]; w = np.r_[tile_weights(gp) * len(y) / (2 * len(Xp)), tile_weights(gn) * len(y) / (2 * len(Xn))]
    nf = len(E.FEATS); M = {}
    M['logreg'] = (slice(0, nf), make_pipeline(StandardScaler(), LR(max_iter=5000)).fit(X[:, :nf], y, logisticregression__sample_weight=w))
    M['hgb'] = (slice(0, nf), HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[:, :nf], y, sample_weight=w))
    M['leak_velocity'] = (slice(nf + 1, nf + 3), HGB(max_iter=200, random_state=0).fit(X[:, nf + 1:nf + 3], y, sample_weight=w))
    M['leak_position'] = (slice(nf + 3, nf + 5), HGB(max_iter=200, random_state=0).fit(X[:, nf + 3:nf + 5], y, sample_weight=w))
    return M

def score(m, X):
    X = np.asarray(X, float)
    return m[1].predict_proba(X[:, m[0]])[:, 1] if len(X) else np.zeros(0)

def auc(m, Xp, Xn):
    from sklearn.metrics import roc_auc_score
    if len(Xp) == 0 or len(Xn) == 0: return np.nan
    return roc_auc_score(np.r_[np.ones(len(Xp)), np.zeros(len(Xn))], np.r_[score(m, Xp), score(m, Xn)])

# ------------------------------------------------------------------------------------------------ CAL
def controls(tid, arm, K, seed_base):
    fr, fb, psfs, b = ctx(tid); d = E.prepare(arm, b)
    bl = E.blind(d, fr['theta0'], fr['tref'])
    perms = []
    for k in range(K):
        dp = E.permute(d, seed_base + 10 * TILE_IDX[tid] + k); bp = E.blind(dp, fr['theta0'], fr['tref'], signs=(1,))
        perms.append(dict(dets=[slim(x) for x in bp['search']], X=neg_X(dp, fr, bp['search']) if arm == 'arm3_subpixel_psf' else []))
    X_tr = neg_X(d, fr, bl['control']) if arm == 'arm3_subpixel_psf' else []
    return dict(search=[slim(x) for x in bl['search']], control=[slim(x) for x in bl['control']], perms=perms, norms=bl['norms'],
                X_tr=X_tr, lnorm=local_norms(d, fr, bl), timing=bl['timing'])

def far_cut(sns, area, alpha):
    """k = floor(alpha*area) allowed control dets; cut = s_(k+1)+1e-4 (desc order), floored at CUT_MIN."""
    s = sorted(sns, reverse=True); k = int(np.floor(alpha * area))
    c = (s[k] + 1e-4) if len(s) > k else E.CUT_MIN
    return float(max(c, E.CUT_MIN)), k

def phase_cal():
    cal = [t for t in TILES if TILES[t][0] == 'cal']; A_cal = sum(AREA[t] for t in cal)
    C = {(t, a): ck(f'cal_ctrl_{t}_{a}', lambda t=t, a=a: controls(t, a, CFG['K_cal'], CFG['perm_seed0'] + 100)) for t in cal for a in ARMN}
    for (t, a), v in C.items(): log('cal ctrl', t, a, len(v['control']), v['timing'])
    cuts = {}
    for a in ARMN:
        tr = [x['sn'] for t in cal for x in C[(t, a)]['control']]; trs = [x['sn'] for t in cal for x in C[(t, a)]['control'] if x['seg_ok']]
        cut, k = far_cut(tr, A_cal, CFG['alpha_raw']); cut_s, k_s = far_cut(trs, A_cal, CFG['alpha_seg'])
        perm = [x['sn'] for t in cal for p in C[(t, a)]['perms'] for x in p['dets']]; perm_s = [x['sn'] for t in cal for p in C[(t, a)]['perms'] for x in p['dets'] if x['seg_ok']]
        Kp = CFG['K_cal']
        curve = {f'{th:.1f}': dict(tr=sum(s >= th for s in tr) / A_cal, perm=sum(s >= th for s in perm) / (Kp * A_cal)) for th in np.arange(4.5, 7.01, 0.25)}
        cuts[a] = dict(cut_raw=cut, k_raw=k, cut_seg=cut_s, k_seg=k_s, n_tr_at_cut=sum(s >= cut for s in tr), n_perm_at_cut_per_real=sum(s >= cut for s in perm) / Kp,
                       n_tr_seg_at_cut=sum(s >= cut_s for s in trs), n_perm_seg_at_cut_per_real=sum(s >= cut_s for s in perm_s) / Kp, far_curve_per_deg2=curve,
                       per_tile={t: dict(n_tr=len(C[(t, a)]['control']), n_tr_at_cut=sum(x['sn'] >= cut for x in C[(t, a)]['control']),
                                         n_perm_at_cut_per_real=sum(x['sn'] >= cut for p in C[(t, a)]['perms'] for x in p['dets']) / Kp) for t in cal})
    # ML: Cal positives (arm3 e2e) -> 95%-recall thresholds; leak audits on Cal (Train-fitted models)
    models = pickle.load(open(os.path.join(E.SCR, ('smoke_' if SMOKE else '') + 'exp02_models.pkl'), 'rb'))
    Xp = []
    for t in cal:
        fr, fb, psfs, b = ctx(t)
        def pos(t=t, fr=fr, fb=fb):
            X_ = []
            for r in range(CFG['R_cal_pos']):
                srcs = E.realization_sources(fr, r, CFG['seeds']['cal'] * 100 + TILE_IDX[t])
                d = E.prepare('arm3_subpixel_psf', inj_cube(fr, fb, srcs)); bl = E.blind(d, fr['theta0'], fr['tref'], signs=(1,))
                X_ += pos_rows(d, fr, srcs, bl, f'{t}:{r}')[1]; log('cal pos', t, r, len(X_))
            return X_
        Xp += ck(f'cal_pos_{t}', pos)
    Xn = [x for t in cal for p in C[(t, 'arm3_subpixel_psf')]['perms'] for x in p['X']]
    Xp, Xn = np.array(Xp, float), np.array(Xn, float); nf = len(E.FEATS)
    thr = {k: float(np.quantile(score(models[k], Xp), 0.05)) for k in ('logreg', 'hgb')}
    thr['sn_only'] = float(np.quantile(Xp[:, 0], 0.05))
    ops = dict(cfg=CFG, A_cal_deg2=A_cal, cuts=cuts, ml_thr_95=thr, seg_rule=f"seg_ok & sn>={CFG['pool_sn']}", n_cal_pos=len(Xp), n_cal_perm_neg=len(Xn),
               cal_auc={k: float(auc(models[k], Xp, Xn)) for k in models},
               cal_fa_per_perm={k: float((score(models[k], Xn) >= thr[k]).sum() / (2 * CFG['K_cal'])) for k in ('logreg', 'hgb')} |
                              dict(sn_only=float((Xn[:, 0] >= thr['sn_only']).sum() / (2 * CFG['K_cal'])) if len(Xn) else 0.0,
                                   seg_rule=float((Xn[:, nf] > 0).sum() / (2 * CFG['K_cal'])) if len(Xn) else 0.0),
               norms={f'{t}|{a}': C[(t, a)]['norms'] for t in cal for a in ARMN})
    E.dump(ops, os.path.join(E.RES, ('smoke_' if SMOKE else '') + 'exp02_cal_frozen_ops.json')); log(json.dumps({a: (v['cut_raw'], v['cut_seg']) for a, v in cuts.items()}), thr)

# ------------------------------------------------------------------------------------------------ TEST
def phase_test():
    ops = json.load(open(os.path.join(E.RES, ('smoke_' if SMOKE else '') + 'exp02_cal_frozen_ops.json')))
    models = pickle.load(open(os.path.join(E.SCR, ('smoke_' if SMOKE else '') + 'exp02_models.pkl'), 'rb'))
    cuts = {a: ops['cuts'][a]['cut_raw'] for a in ARMN}; test = [t for t in TILES if TILES[t][0] == 'test']
    if SMOKE: test = [t for t in TILES if TILES[t][0] == 'cal']      # smoke never touches Test or TNO-2 tiles
    A_test = sum(AREA[t] for t in test)
    R = dict(cfg=CFG, cuts=cuts, A_test_deg2=A_test, counts={}, local=[], e2e=[], eprf=[], tno2={}, ml={})
    ML = dict(Xp=[], Xn_perm=[], Xn_tr=[])
    for t in test:
        fr, fb, psfs, b = ctx(t); ft = TILES[t][1]; seed = CFG['seeds']['test'] * 100 + TILE_IDX[t]
        C = {a: ck(f'test_ctrl_{t}_{a}', lambda a=a: controls(t, a, CFG['K_test'], CFG['perm_seed0'] + 200)) for a in ARMN}
        for a in ARMN:
            c = C[a]; Kp = CFG['K_test']; cnt = {}
            for reg in ('fast', 'slow', 'all'):
                sel = lambda L: [x for x in L if reg == 'all' or x['regime'] == reg]
                for th_name, th in (('5.5', 5.5), ('cut', cuts[a])):
                    cnt[f'{reg}|{th_name}'] = dict(search=sum(x['sn'] >= th for x in sel(c['search'])), search_seg=sum(x['sn'] >= th and x['seg_ok'] for x in sel(c['search'])),
                                                   tr=sum(x['sn'] >= th for x in sel(c['control'])), tr_seg=sum(x['sn'] >= th and x['seg_ok'] for x in sel(c['control'])),
                                                   perm=sum(x['sn'] >= th for p in c['perms'] for x in sel(p['dets'])) / Kp,
                                                   perm_seg=sum(x['sn'] >= th and x['seg_ok'] for p in c['perms'] for x in sel(p['dets'])) / Kp)
            R['counts'][f'{t}|{a}'] = cnt
        ML['Xn_perm'] += [x for p in C['arm3_subpixel_psf']['perms'] for x in p['X']]; ML['Xn_tr'] += C['arm3_subpixel_psf']['X_tr']
        # local recover (Gaussian PRF, post-sub) R_local, e2e on the first R_e2e of the same realisations
        def run_local_e2e():
            L, Z, Xp = [], [], []
            for r in range(CFG['R_local']):
                srcs = E.realization_sources(fr, r, seed); bi = inj_cube(fr, fb, srcs)
                for a in ARMN:
                    d = E.prepare(a, bi); ln = C[a]['lnorm']
                    for reg in ('fast', 'slow'):
                        ss = [s for s in srcs if s['regime'] == reg]
                        if not ss: continue
                        for s, row in zip(ss, E.recover_local(d, fr['tref'], ss, ln[reg])):
                            L.append(dict(tile=t, ft=ft, r=r, arm=a, V=s['V'], regime=reg, sn=row['sn'], seg_ok=row['seg_ok']))
                    if r < CFG['R_e2e']:
                        bl = E.blind(d, fr['theta0'], fr['tref'], signs=(1,)); got, _ = E.match(bl['search'], srcs)
                        for s, g in zip(srcs, got):
                            Z.append(dict(tile=t, ft=ft, r=r, arm=a, V=s['V'], regime=s['regime'], sn=(g['sn'] if g else -1.0), seg_ok=bool(g and g['seg_ok'])))
                        if a == 'arm3_subpixel_psf': Xp += pos_rows(d, fr, srcs, bl, f'{t}:{r}')[1]
                log('test local/e2e', t, r)
            return L, Z, Xp
        L, Z, Xp = ck(f'test_local_e2e_{t}', run_local_e2e); R['local'] += L; R['e2e'] += Z; ML['Xp'] += Xp
        # Gate 1 empirical-PRF self-subtraction: ePSF injected before vs after star subtraction (arm3, local protocol)
        def run_eprf():
            out = []; ref_raw = None
            for r in range(CFG['R_eprf']):
                srcs = E.realization_sources(fr, 1000 + r, seed)
                b_post = E.base_cube(fr, E.inject_epsf(fr, fb, srcs, psfs))
                raw = E.inject_epsf(fr, fr['flux'], srcs, psfs); fb_pre, _ = E.starsub(fr, flux=raw, cache=False)
                b_pre = E.base_cube(fr, fb_pre, ref=np.median(raw, 0))
                for mode, bb in (('post', b_post), ('pre', b_pre)):
                    d = E.prepare('arm3_subpixel_psf', bb); ln = C['arm3_subpixel_psf']['lnorm']
                    for reg in ('fast', 'slow'):
                        ss = [s for s in srcs if s['regime'] == reg]
                        for s, row in zip(ss, E.recover_local(d, fr['tref'], ss, ln[reg])):
                            out.append(dict(tile=t, ft=ft, r=r, mode=mode, V=s['V'], regime=reg, sn=row['sn'], seg_ok=row['seg_ok']))
                log('test eprf', t, r)
            return out
        R['eprf'] += ck(f'test_eprf_{t}', run_eprf)
    # TNO-2 positive controls (all arms, all 3 sectors)
    for t in [t for t in TILES if TILES[t][0] == 'posctrl']:
        fr, fb, psfs, b = ctx('cal_sparse_s042' if SMOKE else t)
        for a in ARMN:
            def run(a=a):
                d = E.prepare(a, b); bl = E.blind(d, fr['theta0'], fr['tref'], signs=(1,)); m = E.match_tno2(bl['search'], TNO2[t])
                X = neg_X(d, fr, [m]) if (m and a == 'arm3_subpixel_psf') else []
                f = E.feats(d, fr['tref'], fr['dist'], m) if (m and a == 'arm3_subpixel_psf') else None
                return dict(match=slim(m) if m else None, rank=(1 + sum(x['sn'] > m['sn'] for x in bl['search'])) if m else None,
                            n_search=len(bl['search']), feats=(f + [m['seg_ok'], m['vx'], m['vy'], m['x0'], m['y0']]) if f else None)
            v = ck(f'tno2_{t}_{a}', run); m = v['match']
            R['tno2'][f'{t}|{a}'] = dict(sn=m['sn'] if m else None, seg_ok=m['seg_ok'] if m else None, rank=v['rank'], n_search=v['n_search'],
                                         cut=cuts[a], margin=(m['sn'] - cuts[a]) if m else None, passed=bool(m and m['sn'] >= cuts[a]), feats=v['feats'])
            log('tno2', t, a, R['tno2'][f'{t}|{a}']['sn'], R['tno2'][f'{t}|{a}']['passed'])
    ML = {k: np.array(v, float) for k, v in ML.items()}; R['ml_raw_counts'] = {k: len(v) for k, v in ML.items()}
    pickle.dump(dict(R=R, ML=ML), open(os.path.join(E.SCR, ('smoke_' if SMOKE else '') + 'exp02_test_raw.pkl'), 'wb'))
    analyze(R, ML, ops, models)

def analyze(R, ML, ops, models):
    from exp02_analyze import analyze as A_
    A_(R, ML, ops, models, SMOKE)

if __name__ == '__main__':
    dict(train=phase_train, cal=phase_cal, test=phase_test)[PH]()
