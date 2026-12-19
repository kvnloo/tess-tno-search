"""usage: python experiments/exp1b_arm.py <arm|json-flags> <out.json> [--stock] [--nreal N] [--skip-recovery]
Blind search + control + TNO-2 on frozen real cube, then injection-recovery (CRN realisations) for one arm."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_core as D, arms as A, vec_stack as V
arm, outp = sys.argv[1], sys.argv[2]
flags = A.ARMS[arm] if arm in A.ARMS else json.loads(arm)
nR = int(sys.argv[sys.argv.index('--nreal') + 1]) if '--nreal' in sys.argv else 48
fr = D.load_frozen(); fb = D.starsub(fr); ref = np.median(fr['flux'], 0)
base = D.preprocess_sub(fr['t'], fb, ref, fr['mask'])
t0 = time.time(); d = A.prepare(flags, base, fr['mask']); t_prep = time.time() - t0
bl = A.blind(d, fr['theta0'], fr['tref'], vec='--stock' not in sys.argv, verbose=True)
res = dict(arm=arm, flags=flags, frozen_sha256=D.sha256(D.FROZEN), t_prepare_s=round(t_prep, 3), blind=A.summarize(bl),
           stock=('--stock' in sys.argv), search_dets=bl['search'][:60], control_dets=bl['control'][:60])
print(json.dumps({k: v for k, v in res['blind'].items()}, indent=1), flush=True)
if '--skip-recovery' not in sys.argv:
    norm = bl['norms']['fast'][0]; rows = []; t0 = time.time()
    for r in range(nR):
        srcs, b2 = D.__dict__.get('_x', None) or (None, None) if False else A.realization(r, fb, fr)
        d2 = A.prepare(flags, b2, fr['mask'])
        for s, row in zip(srcs, A.recover(d2, fr['tref'], srcs, norm)):
            row.update(real=r, x0=s['x0'], y0=s['y0'], vx=s['vx'], vy=s['vy']); rows.append(row)
        if r % 8 == 0: print('real', r, round(time.time() - t0), 's', flush=True)
    res['recovery'] = rows; res['recovery_norm'] = norm; res['t_recovery_s'] = round(time.time() - t0, 1)
json.dump(res, open(outp, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
