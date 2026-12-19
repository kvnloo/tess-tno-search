"""EXP02 integrity gate (unscored, boat.dev linux): (1) bit-exact parity of libvec_stack.so (gcc -O3 -ffp-contract=off) vs
fastsearch.Cube.sn over 50 velocities, integer shifts, on the Cal crowded tile and on the exp01 frozen S19 cube;
(2) A/A: blind() run twice for arm0 and arm3 on the Cal crowded tile must give identical detection lists;
(3) per-step timings used to size the run. usage: python experiments/exp02_aa_parity.py out.json"""
import sys, os, json, time, platform, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp02_core as E, vec_stack as V, fastsearch as F

def parity(fr):
    fb, _ = E.starsub(fr); b = E.base_cube(fr, fb)
    d = E.prepare('arm0_baseline', b); cube = E.build_cube(d, fr['tref'], 6.0)
    rng = np.random.default_rng(1); vels = np.c_[rng.uniform(-6, 6, 50) * 0.7, rng.uniform(-3, 3, 50)]
    Ms = V.sn_maps(cube, vels); mad = 0.0; fin = True
    for j, (vx, vy) in enumerate(vels):
        a = cube.sn(vx, vy); m = Ms[j]; ok = np.isfinite(a) & np.isfinite(m)
        fin &= bool((np.isfinite(a) == np.isfinite(m)).all()); mad = max(mad, float(np.max(np.abs(a[ok] - m[ok]))))
    return dict(tile=fr['tid'], n_vel=50, max_abs_diff=mad, finite_pattern_equal=fin), b

def key(bl): return [(round(x['sn'], 6), x['x0'], x['y0'], x['vx'], x['vy'], x['seg_ok']) for k in ('search', 'control') for x in bl[k]]

out = dict(host=platform.platform(), machine=platform.machine(), cc_flags='gcc -O3 -ffp-contract=off -fno-fast-math -shared -fPIC',
           nthreads=V.NTHREADS, parity=[], aa={}, timing={})
t0 = time.time(); frc = E.load_tile('cal_crowded_cas_s18'); p, bc = parity(frc); out['parity'].append(p); out['timing']['starsub+pre_cal_crowded'] = round(time.time() - t0, 1)
fs = E.load_tile('pc_tno2_s19'); p2, _ = parity(fs); out['parity'].append(p2)
for arm in ('arm0_baseline', 'arm3_subpixel_psf'):
    d = E.prepare(arm, bc); runs = []
    for rep in range(2):
        t1 = time.time(); bl = E.blind(d, frc['theta0'], frc['tref']); runs.append(key(bl)); out['timing'][f'blind_{arm}_{rep}'] = round(time.time() - t1, 1)
    out['aa'][arm] = dict(identical=runs[0] == runs[1], n_dets=len(runs[0]))
t1 = time.time(); fb, _ = E.starsub(frc); E.base_cube(frc, fb); out['timing']['preprocess_only'] = round(time.time() - t1, 1)
t1 = time.time(); d = E.prepare('arm3_subpixel_psf', bc); E.blind(E.permute(d, 1), frc['theta0'], frc['tref'], signs=(1,)); out['timing']['perm_blind'] = round(time.time() - t1, 1)
out['pass'] = all(p['max_abs_diff'] == 0.0 and p['finite_pattern_equal'] for p in out['parity']) and all(a['identical'] for a in out['aa'].values())
print(json.dumps(out, indent=1)); E.dump(out, sys.argv[1])
