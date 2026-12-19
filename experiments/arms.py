"""Dry-Dock arms (Exp 1B). Every arm consumes the SAME preprocessed cube (dd_core.preprocess_sub) and differs only in the
stacking stage => paired / common-random-number comparison. Flags: wins=k (winsorise per-sample z at +-k sigma),
svd=k (remove top-k temporal SVD modes of the whitened residual cube, re-estimate weights), subpix=True (bilinear
sub-pixel shifts of the UNFILTERED residual cube, Gaussian matched filter applied after stacking)."""
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_core as D, vec_stack as V
import pipeline as P, fastsearch as F

ARMS = {
    'arm0_baseline':        dict(wins=None, svd=None, subpix=False),
    'arm1_robust_temporal': dict(wins=3.0,  svd=None, subpix=False),
    'arm2_pca_whiten':      dict(wins=None, svd=8,    subpix=False),
    'arm3_subpixel_psf':    dict(wins=None, svd=None, subpix=True),
}
PSF_SIGMA = 0.8

def _z(x, sig, pix):
    s = sig[:, None, None] * np.where(np.isfinite(pix), pix, np.inf)[None]
    return np.where(np.isfinite(s) & (s > 0), x / np.where(np.isfinite(s), s, 1), 0).astype(np.float32), s

def prepare(flags, base, mask):
    """base = dd_core.preprocess_sub output -> arm data dict."""
    b = base
    if flags.get('svd'):
        z, _ = _z(b['res'], b['sig_res'], b['pix'])
        T = z.shape[0]; M = z.reshape(T, -1).astype(np.float64)
        U, S_, Vt = np.linalg.svd(M, full_matrices=False)
        k = flags['svd']; M2 = M - (U[:, :k] * S_[:k]) @ Vt[:k]
        z2 = M2.reshape(z.shape).astype(np.float32)
        s = b['sig_res'][:, None, None] * np.where(np.isfinite(b['pix']), b['pix'], 0)[None]
        res2 = (z2 * s).astype(np.float32); res2[:, mask] = 0
        b = D.finish(b['tb'], res2, mask)
    d = dict(tb=b['tb'], img=b['img'], sig=b['sig'], pix=b['pix'], subpix=bool(flags.get('subpix')))
    if d['subpix']:
        x, sg = b['res'], b['sig_res']
    else:
        x, sg = b['img'], b['sig']
    if flags.get('wins'):
        z, s = _z(x, sg, b['pix'])
        x = (np.clip(z, -flags['wins'], flags['wins']) * np.where(np.isfinite(s), s, 0)).astype(np.float32)
    d['stack_x'], d['stack_sig'] = x, sg
    return d

def build_cube(d, tref, vmax, group=1):
    c = F.Cube(d['tb'], d['stack_x'], d['stack_sig'], d['pix'], tref, vmax, group)
    c.bilinear, c.psf_sigma = d['subpix'], PSF_SIGMA
    return c

def _match_tno2(dets, tol_px=3, tol_v=0.4):
    for d in dets:
        if abs(d['x0'] - D.TNO2['x0']) <= tol_px and abs(d['y0'] - D.TNO2['y0']) <= tol_px and \
           np.hypot(d['vx'] - D.TNO2['vx'], d['vy'] - D.TNO2['vy']) < tol_v:
            return d
    return None

def blind(d, theta0, tref, vec=True, thr=5.5, verbose=False):
    """Blind fast+slow search and time-reversed control on one prepared cube. Returns dict with timings and detections."""
    F.search_grid = V.search_grid if vec else _orig_search_grid
    out = dict(search=[], control=[], timing={}, norms={})
    t_all = time.time()
    for reg in ('fast', 'slow'):
        t2 = time.time()
        if reg == 'fast':
            cube = build_cube(d, tref, F.FAST[1])
            rs, rc = F.coarse_to_fine(cube, theta0, F.FAST, 1), F.coarse_to_fine(cube, theta0, F.FAST, -1)
        else:
            cube = build_cube(d, tref, F.SLOW[1], group=4)
            rs, rc = F.full_grid(cube, theta0, F.SLOW, 1), F.full_grid(cube, theta0, F.SLOW, -1)
        ds, dc = F.detections(rs, thr), F.detections(rc, thr)
        for x in ds + dc:
            ok, chi2, frac = F.seg_test(d['tb'], d['img'], d['sig'], d['pix'], x, tref)
            x.update(seg_ok=bool(ok), chi2=float(chi2), keep_frac=float(frac), regime=reg)
        out['search'] += ds; out['control'] += dc
        out['norms'][reg] = (float(rs['norm']), float(rc['norm']))
        out['timing'][reg] = round(time.time() - t2, 3)
        out['timing'][reg + '_trials'] = int(rs['n_coarse'] + rs['n_fine'] + rc['n_coarse'] + rc['n_fine'])
        if verbose: print(reg, out['timing'][reg], out['norms'][reg], flush=True)
    out['timing']['total'] = round(time.time() - t_all, 3)
    for k in ('search', 'control'): out[k].sort(key=lambda x: -x['sn'])
    return out

_orig_search_grid = F.search_grid

def summarize(bl):
    S, C = bl['search'], bl['control']
    cnt = lambda L, thr, seg: sum(1 for x in L if x['sn'] >= thr and (x['seg_ok'] or not seg))
    s = {f'ctrl_n_ge{thr}{"_seg" if seg else ""}': cnt(C, thr, seg) for thr in (7.0, 5.5) for seg in (False, True)}
    s.update({f'search_n_ge{thr}{"_seg" if seg else ""}': cnt(S, thr, seg) for thr in (7.0, 5.5) for seg in (False, True)})
    s['ctrl_max_sn'] = max([x['sn'] for x in C], default=0.0)
    s['ctrl_max_sn_seg'] = max([x['sn'] for x in C if x['seg_ok']], default=0.0)
    t2 = _match_tno2(S)
    s['tno2_sn'] = t2['sn'] if t2 else None; s['tno2_seg_ok'] = t2['seg_ok'] if t2 else None
    s['tno2_chi2'] = t2['chi2'] if t2 else None
    passing = [x for x in S if x['seg_ok']]
    s['tno2_rank_all'] = (1 + sum(x['sn'] > t2['sn'] for x in S)) if t2 else None
    s['tno2_rank_seg'] = (1 + sum(x['sn'] > t2['sn'] for x in passing)) if (t2 and t2['seg_ok']) else None
    s['tno2_over_ctrl_max'] = (t2['sn'] / s['ctrl_max_sn_seg']) if t2 and s['ctrl_max_sn_seg'] else None
    s['timing'] = bl['timing']; s['norms'] = bl['norms']
    return s

def window_vels(vx, vy, half=0.2, step=0.04):
    g = np.arange(-half, half + step / 2, step)
    return np.array([(vx + a, vy + b) for a in g for b in g])

def recover(d, tref, sources, norm, thr=5.5):
    """Local-window recovery (injrec protocol) of each source on prepared cube d. Returns rows."""
    cube = build_cube(d, tref, 4.8)
    rows = []
    for s in sources:
        vels = window_vels(s['vx'], s['vy'])
        best, bxy, _ = V.search_grid(cube, vels, 6, norm=norm, sample_every=10 ** 9)
        sn = best / norm; bst = -1.0; bd = None
        for j in range(len(vels)):
            for q in range(sn.shape[1]):
                bx, by = bxy[j, q]
                if bx >= 0 and np.hypot(bx - s['x0'], by - s['y0']) <= 2 and sn[j, q] > bst:
                    bst = float(sn[j, q]); bd = (int(bx), int(by), float(vels[j][0]), float(vels[j][1]))
        ok, chi2 = False, np.nan
        if bd is not None:
            f, e = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], *bd, tref)
            ok, chi2, _ = P.consistency_ok(f, e)
        rows.append(dict(V=s['V'], sn=bst, seg_ok=bool(ok), chi2=float(chi2) if np.isfinite(chi2) else None, cand=bd))
    return rows

def realization(r, base_fb, fr, nR_levels=(20.5, 20.8, 21.1, 21.4, 21.7, 22.0, 22.2), seed=20261215):
    rng = np.random.default_rng(seed + r)
    levels = list(rng.permutation(nR_levels))
    T, H, W = fr['flux'].shape
    srcs = D.make_sources(rng, H, W, fr['tref'], fr['t'], len(levels), levels, fr['theta0'], mask=fr['mask'])
    fb_inj = D.inject_sources(fr['t'], base_fb, fr['tref'], srcs)
    ref = np.median(fr['flux'], 0)
    return srcs, D.preprocess_sub(fr['t'], fb_inj, ref, fr['mask'])
