"""EXP02 pre-prereg development diagnostic on TRAIN tiles only (unscored): detection counts of search / TR / permutation
null per arm and S/N threshold, the blind norms, and local+e2e S/N of one injected realisation per tile."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp02_core as E
out = {}
for tid in ('train_sparse_s003', 'train_crowded_cyg_s14'):
    fr = E.load_tile(tid); fb, _ = E.starsub(fr); b = E.base_cube(fr, fb)
    for arm in ('arm0_baseline', 'arm3_subpixel_psf'):
        d = E.prepare(arm, b); bl = E.blind(d, fr['theta0'], fr['tref']); bp = E.blind(E.permute(d, 5), fr['theta0'], fr['tref'], signs=(1,))
        row = dict(norms=bl['norms'], perm_norms=bp['norms'])
        for th in (5.0, 5.5, 6.0, 7.0):
            for reg in ('fast', 'slow'):
                f = lambda L: sum(x['sn'] >= th and x['regime'] == reg for x in L)
                row[f'{reg}@{th}'] = dict(search=f(bl['search']), tr=f(bl['control']), perm=f(bp['search']))
        out[f'{tid}|{arm}'] = row; print(tid, arm, json.dumps(row), flush=True)
    srcs = E.realization_sources(fr, 0, 999) + E.realization_sources(fr, 1, 999)
    bi = E.base_cube(fr, E.inject_gauss(fr, fb, srcs)); d = E.prepare('arm3_subpixel_psf', bi)
    bl0 = E.blind(E.prepare('arm3_subpixel_psf', b), fr['theta0'], fr['tref'], signs=(1,))
    ln = dict(fast=bl0['norms']['fast+1'], slow=None)
    rows = E.recover_local(d, fr['tref'], [s for s in srcs if s['regime'] == 'fast'], ln['fast'])
    bl = E.blind(d, fr['theta0'], fr['tref'], signs=(1,)); got, _ = E.match(bl['search'], srcs)
    print(tid, 'inj fast local', [(s['V'], round(r['sn'], 2)) for s, r in zip([s for s in srcs if s['regime'] == 'fast'], rows)])
    print(tid, 'inj e2e', [(s['V'], s['regime'], round(g['sn'], 2) if g else None) for s, g in zip(srcs, got)], flush=True)
