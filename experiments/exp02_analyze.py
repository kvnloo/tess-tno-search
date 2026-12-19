"""EXP02 Test-pass analysis: Gate 1/2/3 tables and the verdicts, applied mechanically per prereg_exp02.md.
Called once by exp02_run.py test; appends the `result` ledger entries (not in --smoke)."""
import os, json, numpy as np
import exp02_core as E
ARMN = list(E.ARMS); A0, A3 = 'arm0_baseline', 'arm3_subpixel_psf'

def boot_set(rows, key_arm, arms, hit, ref, nb=300):
    """rows: dicts with tile, r, V, arm (or mode). Paired over (tile, r): same injections across arms/modes."""
    by = {a: sorted([x for x in rows if x[key_arm] == a], key=lambda x: (x['tile'], x['r'], x['V'], x['regime'])) for a in arms}
    n = {len(v) for v in by.values()}; assert len(n) == 1, ('unpaired', {a: len(v) for a, v in by.items()})
    base = by[arms[0]]
    for a in arms: assert all((p['tile'], p['r'], p['V']) == (q['tile'], q['r'], q['V']) for p, q in zip(base, by[a]))
    V_ = np.array([x['V'] for x in base]); tix = {t: i for i, t in enumerate(sorted({x['tile'] for x in base}))}; real = np.array([tix[x['tile']] * 100000 + x['r'] for x in base])
    H = {a: np.array([hit(x) for x in by[a]], float) for a in arms}
    return E.paired_boot(V_, real, H, ref=ref, nb=nb)

def sub(rows, **kw): return [x for x in rows if all(x[k] == v for k, v in kw.items())]

def analyze(R, ML, ops, models, smoke=False):
    from exp02_run import score, auc
    cuts = R['cuts']; out = dict(cfg=R['cfg'], cuts=cuts, ops_A_cal_deg2=ops['A_cal_deg2'], A_test_deg2=R['A_test_deg2'])
    hitc = lambda a: (lambda x: x['sn'] >= cuts[a])
    # ---------------- Gate 1
    g1 = {}
    for arm in (A3, A0):
        for reg in ('fast', 'slow'):
            loc = [dict(x, kind='local') for x in sub(R['local'], arm=arm, regime=reg) if x['r'] < R['cfg']['R_e2e']]
            e2e = [dict(x, kind='e2e') for x in sub(R['e2e'], arm=arm, regime=reg)]
            res, boots = boot_set(loc + e2e, 'kind', ['local', 'e2e'], hitc(arm), ref='e2e')
            g1[f'{arm}|{reg}|local_minus_e2e'] = dict(V50_local=res['local']['V50'], V50_e2e=res['e2e']['V50'], d=res['local'].get('dV50'), ci=res['local'].get('dV50_ci'),
                                                     recall_local=res['local']['recall'], recall_e2e=res['e2e']['recall'], n=res['local']['n'])
    for reg in ('fast', 'slow'):
        ep = sub(R['eprf'], regime=reg)
        res, _ = boot_set(ep, 'mode', ['post', 'pre'], hitc(A3), ref='pre')
        g1[f'{A3}|{reg}|eprf_post_minus_pre'] = dict(V50_post=res['post']['V50'], V50_pre=res['pre']['V50'], d=res['post'].get('dV50'), ci=res['post'].get('dV50_ci'),
                                                     recall_post=res['post']['recall'], recall_pre=res['pre']['recall'], n=res['post']['n'])
        gl = [dict(x, kind='gauss') for x in sub(R['local'], arm=A3, regime=reg) if x['r'] < R['cfg']['R_eprf']]
        g1[f'{A3}|{reg}|gauss_local_V50_ref'] = boot_set(gl, 'kind', ['gauss'], hitc(A3), ref=None)[0]['gauss']
    crit = [g1[f'{A3}|{r}|{k}'] for r in ('fast', 'slow') for k in ('local_minus_e2e', 'eprf_post_minus_pre')]
    def g1v():
        if any(c['d'] is None or not np.isfinite(c['d']) for c in crit): return 'inconclusive', 'V50 not estimable in a Gate-1 cell'
        if any(c['ci'][0] is not None and (c['ci'][0] > 0.20 or c['ci'][1] < -0.20) for c in crit): return 'discard', 'a Gate-1 CI lies entirely outside +-0.20 mag'
        if all(abs(c['d']) <= 0.20 for c in crit): return 'keep', 'local-vs-e2e and ePSF self-subtraction offsets within 0.20 mag (fast and slow)'
        return 'inconclusive', 'a point offset exceeds 0.20 mag but its CI overlaps +-0.20'
    out['gate1'] = dict(table=g1, verdict=g1v())
    # ---------------- Gate 2
    g2 = {}
    for scope, filt in [('all', {})] + [(f'{ft}|{reg}', dict(ft=ft, regime=reg)) for ft in ('crowded', 'sparse') for reg in ('fast', 'slow')]:
        rows = sub(R['local'], **filt)
        res, boots = boot_set(rows, 'arm', ARMN, None or (lambda x: x['sn'] >= cuts[x['arm']]), ref=A0)
        inter = np.array([b[A3] - b['arm3a_bilinear_only'] - b['arm3b_postfilter_only'] + b[A0] for b in boots])
        c3 = np.array([b['arm3c_winsor_subpixel_psf'] - b[A3] for b in boots])
        res['interaction'] = dict(point=res[A3]['V50'] - res['arm3a_bilinear_only']['V50'] - res['arm3b_postfilter_only']['V50'] + res[A0]['V50'], ci=E._ci(inter))
        res['arm3c_minus_arm3'] = dict(point=res['arm3c_winsor_subpixel_psf']['V50'] - res[A3]['V50'], ci=E._ci(c3))
        rz = sub(R['e2e'], **filt); rez, bz = boot_set(rz, 'arm', ARMN, lambda x: x['sn'] >= cuts[x['arm']], ref=A0)
        rez['arm3c_minus_arm3'] = dict(point=rez['arm3c_winsor_subpixel_psf']['V50'] - rez[A3]['V50'], ci=E._ci(np.array([b['arm3c_winsor_subpixel_psf'] - b[A3] for b in bz])))
        g2[scope] = dict(local=res, e2e=rez)
    k_exp = ops['cfg']['alpha_raw'] * R['A_test_deg2']; far_lim = max(2 * k_exp, k_exp + 3)
    tr_at_cut = {a: sum(R['counts'][f'{t}|{a}']['all|cut']['tr'] for t in {k.split('|')[0] for k in R['counts']}) for a in ARMN}
    perm_at_cut = {a: sum(R['counts'][f'{t}|{a}']['all|cut']['perm'] for t in {k.split('|')[0] for k in R['counts']}) for a in ARMN}
    tno2_pass = {a: sum(R['tno2'][f'{t}|{a}']['passed'] for t in ('pc_tno2_s19', 'pc_tno2_s59', 'pc_tno2_s73')) for a in ARMN}
    def g2v(a, ref, thr):
        L = g2['all']['local'][a]; Z = g2['all']['e2e'][a]
        if ref == A3: L = dict(dV50=g2['all']['local']['arm3c_minus_arm3']['point'], dV50_ci=g2['all']['local']['arm3c_minus_arm3']['ci']); Z = dict(dV50=g2['all']['e2e']['arm3c_minus_arm3']['point'])
        d, ci, dz = L.get('dV50'), L.get('dV50_ci'), Z.get('dV50')
        far_ok = tr_at_cut[a] <= far_lim
        if d is None or not np.isfinite(d) or ci[0] is None: return 'inconclusive', 'dV50 not estimable'
        if (ci[1] < thr) or d <= 0 or not far_ok: return 'discard', f'dV50={d:.3f} CI={ci} far_ok={far_ok}'
        if ci[0] > 0 and d >= thr and dz is not None and np.isfinite(dz) and dz > 0 and tno2_pass[a] >= 2: return 'keep', f'dV50={d:.3f} CI={ci} e2e={dz:.3f} TR@cut={tr_at_cut[a]} TNO2={tno2_pass[a]}/3'
        return 'inconclusive', f'dV50={d:.3f} CI={ci} e2e={dz} TR@cut={tr_at_cut[a]}<= {far_lim:.1f} TNO2={tno2_pass[a]}/3'
    verd = {a: g2v(a, A0, 0.10) for a in ('arm3_subpixel_psf', 'arm3a_bilinear_only', 'arm3b_postfilter_only')}
    verd['arm3c_winsor_subpixel_psf'] = g2v('arm3c_winsor_subpixel_psf', A3, 0.05)
    out['gate2'] = dict(table=g2, counts=R['counts'], test_tr_at_cut=tr_at_cut, test_perm_at_cut_per_real=perm_at_cut, k_exp=k_exp, far_limit=far_lim,
                        tno2={k: {kk: vv for kk, vv in v.items() if kk != 'feats'} for k, v in R['tno2'].items()}, tno2_pass=tno2_pass, verdicts=verd)
    # ---------------- Gate 3
    nf = len(E.FEATS); thr = ops['ml_thr_95']; Xp, Xn, Xt = ML['Xp'], ML['Xn_perm'], ML['Xn_tr']; Kt = R['cfg']['K_test'] * 2
    def fa(X, rule):
        if len(X) == 0: return 0
        if rule in ('logreg', 'hgb'): return int((score(models[rule], X) >= thr[rule]).sum())
        if rule == 'sn_only': return int((X[:, 0] >= thr['sn_only']).sum())
        return int((X[:, nf] > 0).sum())
    rec = lambda rule: float(np.mean(score(models[rule], Xp) >= thr[rule])) if rule in ('logreg', 'hgb') else (float(np.mean(Xp[:, 0] >= thr['sn_only'])) if rule == 'sn_only' else float(np.mean(Xp[:, nf] > 0)))
    tab = {r: dict(test_recall=rec(r) if len(Xp) else None, fa_perm_total=fa(Xn, r), fa_perm_per_real=fa(Xn, r) / Kt, fa_tr=fa(Xt, r)) for r in ('logreg', 'hgb', 'sn_only', 'seg_rule')}
    leak = dict(cal_velocity_auc=ops['cal_auc'].get('leak_velocity'), cal_position_auc=ops['cal_auc'].get('leak_position'),
                test_velocity_auc=float(auc(models['leak_velocity'], Xp, Xn)), test_position_auc=float(auc(models['leak_position'], Xp, Xn)))
    t2 = {}
    for t in ('pc_tno2_s19', 'pc_tno2_s59', 'pc_tno2_s73'):
        f = R['tno2'][f'{t}|{A3}']['feats']
        t2[t] = {k: (float(score(models[k], [f])[0]) if f else None) for k in ('logreg', 'hgb')} | dict(thr=thr)
    t2_ok = sum(1 for v in t2.values() if v['logreg'] is not None and v['logreg'] >= thr['logreg'])
    def g3v():
        if len(Xp) < 20 or len(Xn) < 20: return 'inconclusive', f'too few Test positives/negatives ({len(Xp)}/{len(Xn)})'
        if not all(a is not None and 0.40 <= a <= 0.60 for a in leak.values()): return 'inconclusive', f'leak audit outside [0.40,0.60]: {leak}'
        L, S_, G = tab['logreg'], tab['sn_only'], tab['seg_rule']
        ok = (L['fa_perm_total'] <= 0.5 * min(S_['fa_perm_total'], G['fa_perm_total']) and L['fa_tr'] <= min(S_['fa_tr'], G['fa_tr'])
              and L['test_recall'] >= 0.90 and t2_ok >= 2)
        return ('keep' if ok else 'discard'), f"LR FA perm {L['fa_perm_total']} vs S/N {S_['fa_perm_total']} seg {G['fa_perm_total']}; TR {L['fa_tr']}/{S_['fa_tr']}/{G['fa_tr']}; recall {L['test_recall']:.3f}; TNO2 {t2_ok}/3"
    out['gate3'] = dict(table=tab, leak=leak, tno2=t2, n_test_pos=len(Xp), n_test_perm_neg=len(Xn), n_test_tr_neg=len(Xt), thr=thr, verdict=g3v())
    pre = 'smoke_' if smoke else ''
    E.dump(out, os.path.join(E.RES, pre + 'exp02_test.json'))
    summary = dict(gate1=out['gate1']['verdict'], gate2=verd, gate3=out['gate3']['verdict'])
    print(json.dumps(summary, indent=1, default=str))
    if not smoke:
        import ledger
        ledger.append('result', 'exp02', dict(test='G1 injrec_validity', verdict=out['gate1']['verdict'][0], reason=out['gate1']['verdict'][1]))
        for a, (v, why) in verd.items(): ledger.append('result', 'exp02', dict(test=f'G2 {a}', verdict=v, reason=why))
        ledger.append('result', 'exp02', dict(test='G3 real_bogus_logreg', verdict=out['gate3']['verdict'][0], reason=out['gate3']['verdict'][1]))
    return out
