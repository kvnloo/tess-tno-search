"""Exp 1A: parity of vec_stack vs fastsearch.Cube.sn over 50 velocities + full-grid wall-clock (stock vs vec), 3 repeats."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_core as D, arms as A, vec_stack as V, fastsearch as F
fr = D.load_frozen(); fb = D.starsub(fr); base = D.preprocess_sub(fr['t'], fb, np.median(fr['flux'], 0), fr['mask'])
d = A.prepare(A.ARMS['arm0_baseline'], base, fr['mask']); cube = A.build_cube(d, fr['tref'], 6.0)
rng = np.random.default_rng(1); vels = np.c_[rng.uniform(-6, 6, 50) * 0.7, rng.uniform(-3, 3, 50)]
mad = mrd = 0.0
Ms = V.sn_maps(cube, vels)
for j, (vx, vy) in enumerate(vels):
    a = cube.sn(vx, vy); b = Ms[j]; ok = np.isfinite(a) & np.isfinite(b)
    mad = max(mad, float(np.max(np.abs(a[ok] - b[ok])))); nz = ok & (np.abs(a) > 1e-6)
    mrd = max(mrd, float(np.max(np.abs(a[nz] - b[nz]) / np.abs(a[nz]))))
    assert (np.isfinite(a) == np.isfinite(b)).all()
T = {'stock': [], 'vec': []}; ref = None
for rep in range(3):
    for mode in ('stock', 'vec'):
        bl = A.blind(d, fr['theta0'], fr['tref'], vec=(mode == 'vec')); T[mode].append(bl['timing']['total'])
        sig = [(x['sn'], x['x0'], x['y0']) for x in bl['search']]; ref = ref or sig
        assert sig == ref, 'pipeline-level mismatch'
res = dict(parity_n_vel=50, max_abs_diff=mad, max_rel_diff=mrd, pipeline_identical=True, times_s=T,
           stock_mean=float(np.mean(T['stock'])), vec_mean=float(np.mean(T['vec'])), speedup=float(np.mean(T['stock']) / np.mean(T['vec'])),
           nthreads=V.NTHREADS, host='Apple M5 Max')
print(json.dumps(res, indent=1)); json.dump(res, open('experiments/results/exp1a.json', 'w'), indent=1)
