"""EXP02 core: multi-tile loader, cached Gaia-ePSF star subtraction (keeps fitted ePSFs), the five Gate-2 arms with the
bilinear shift and the post-stack filter decoupled, blind() with configurable signs and S/N floor, cadence-block permutation
nulls, area-uniform in-cone injections (Gaussian PRF post-subtraction, empirical ePSF PRF post- or pre-subtraction),
blind 1-to-1 truth matching, real/bogus features and the logistic V50 with paired bootstrap.
All heavy work runs inside boat.dev only."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import dd_core as D, vec_stack as V
import pipeline as P, fastsearch as F, starmodel as S
from exp02_freeze import TILES, TNO2, path as tile_path
from scipy.ndimage import distance_transform_edt
SCR = os.path.join(ROOT, 'scratch', 'exp02')
RES = os.path.join(ROOT, 'experiments', 'results')
SN_FLOOR = 4.2                       # control/search collection floor (fast regime is seeded at coarse S/N 4.5)
CUT_MIN = 4.5                        # equal-FAR cut never set below the coarse seed threshold
LEVELS = (20.0, 20.4, 20.8, 21.2, 21.6, 22.0, 22.4)
FAST_R, SLOW_R, CONE = (1.05, 4.5), (0.17, 0.95), 28.0
MATCH_PX, MATCH_V = 2.5, 0.25
PERM_BLOCK = 8                        # 8 x 3-h bins = 1 day cadence blocks
PSF_SIGMA = 0.8
ARMS = {
    'arm0_baseline':             dict(src='img', bil=False, post=0.0, wins=None),
    'arm3a_bilinear_only':       dict(src='img', bil=True,  post=0.0, wins=None),
    'arm3b_postfilter_only':     dict(src='res', bil=False, post=PSF_SIGMA, wins=None),
    'arm3_subpixel_psf':         dict(src='res', bil=True,  post=PSF_SIGMA, wins=None),
    'arm3c_winsor_subpixel_psf': dict(src='res', bil=True,  post=PSF_SIGMA, wins=3.0),
}

# ---------------------------------------------------------------- tiles
def load_tile(tid):
    from astropy.io import fits
    from astropy.wcs import WCS
    z = np.load(tile_path(tid))
    wcs = WCS(fits.Header.fromstring(str(z['hdr2'])))
    m = z['star_mask'].astype(bool)
    return dict(tid=tid, t=z['t'], flux=z['flux'], wcs=wcs, gx=z['gaia_x'], gy=z['gaia_y'], gT=z['gaia_T'], mask=m,
                tref=float(z['tref']), theta0=float(z['theta0']), rate50=float(z['rate50']), dist=distance_transform_edt(~m))

_DM = {}
def design(fr):
    if fr['tid'] not in _DM:
        T, H, W = fr['flux'].shape
        _DM[fr['tid']] = S.design_matrix(fr['gx'], fr['gy'], fr['gT'], H, W)
    return _DM[fr['tid']]

def starsub(fr, flux=None, cache=True):
    """Gaia ePSF star-model fit+subtraction. Returns (fb_sub, psfs). Cached per tile for the uninjected cube."""
    cf = os.path.join(SCR, fr['tid'] + '_starsub.npz')
    if flux is None and cache and os.path.exists(cf):
        z = np.load(cf); return z['fb'], z['psfs']
    A, prior, _ = design(fr)
    fb, psfs = S.fit_and_subtract(fr['flux'] if flux is None else flux, A, prior)
    if flux is None and cache: np.savez(cf, fb=fb, psfs=psfs.astype(np.float32))
    return fb, psfs

def base_cube(fr, fb_sub, ref=None):
    return D.preprocess_sub(fr['t'], fb_sub, np.median(fr['flux'], 0) if ref is None else ref, fr['mask'])

# ---------------------------------------------------------------- arms
def _z(x, sig, pix):
    s = sig[:, None, None] * np.where(np.isfinite(pix), pix, np.inf)[None]
    return np.where(np.isfinite(s) & (s > 0), x / np.where(np.isfinite(s), s, 1), 0).astype(np.float32), s

def prepare(arm, b):
    fl = ARMS[arm]
    x, sg = (b['res'], b['sig_res']) if fl['src'] == 'res' else (b['img'], b['sig'])
    if fl['wins']:
        z, s = _z(x, sg, b['pix'])
        x = (np.clip(z, -fl['wins'], fl['wins']) * np.where(np.isfinite(s), s, 0)).astype(np.float32)
    return dict(arm=arm, tb=b['tb'], img=b['img'], sig=b['sig'], pix=b['pix'], stack_x=x, stack_sig=sg, bil=fl['bil'], post=fl['post'])

def build_cube(d, tref, vmax, group=1):
    c = F.Cube(d['tb'], d['stack_x'], d['stack_sig'], d['pix'], tref, vmax, group)
    c.bilinear, c.psf_sigma, c.post_filter = bool(d['bil']), float(d['post']), bool(d['post'] > 0)
    return c

def permute(d, seed, block=PERM_BLOCK):
    """Cadence-block permutation null: reorder 1-day blocks of the (prepared) cube in time, timestamps fixed."""
    rng = np.random.default_rng(seed); T = len(d['tb'])
    blocks = [np.arange(a, min(T, a + block)) for a in range(0, T, block)]
    order = rng.permutation(len(blocks))
    while len(blocks) > 1 and (order == np.arange(len(blocks))).all(): order = rng.permutation(len(blocks))
    idx = np.concatenate([blocks[i] for i in order])
    e = dict(d); e['perm_seed'] = seed
    for k in ('img', 'stack_x'): e[k] = d[k][idx]
    for k in ('sig', 'stack_sig'): e[k] = d[k][idx]
    return e

def blind(d, theta0, tref, signs=(1, -1), thr=SN_FLOOR):
    """Blind fast+slow search (sign=+1) and/or time-reversed control (sign=-1), dedup, 6-segment test on every detection."""
    F.search_grid = V.search_grid
    out = dict(search=[], control=[], timing={}, norms={})
    t_all = time.time()
    for reg in ('fast', 'slow'):
        cube = build_cube(d, tref, F.FAST[1]) if reg == 'fast' else build_cube(d, tref, F.SLOW[1], group=4)
        for sg in signs:
            r = F.coarse_to_fine(cube, theta0, F.FAST, sg) if reg == 'fast' else F.full_grid(cube, theta0, F.SLOW, sg)
            ds = F.detections(r, thr)
            for x in ds:
                ok, chi2, frac = F.seg_test(d['tb'], d['img'], d['sig'], d['pix'], x, tref)
                x.update(seg_ok=bool(ok), chi2=float(chi2), keep_frac=float(frac), regime=reg)
            out['search' if sg > 0 else 'control'] += ds
            out['norms'][f'{reg}{sg:+d}'] = float(r['norm'])
    out['timing']['total'] = round(time.time() - t_all, 3)
    for k in ('search', 'control'): out[k].sort(key=lambda x: -x['sn'])
    return out

def match_tno2(dets, t2, tol_px=3, tol_v=0.4):
    best = None
    for d in dets:
        if abs(d['x0'] - t2['x0']) <= tol_px and abs(d['y0'] - t2['y0']) <= tol_px and np.hypot(d['vx'] - t2['vx'], d['vy'] - t2['vy']) < tol_v:
            if best is None or d['sn'] > best['sn']: best = d
    return best

# ---------------------------------------------------------------- injections
def make_sources(rng, fr, regime, levels=LEVELS, min_on=0.8, min_sep=16):
    """Area-uniform velocities inside the searched reflex cone (fast 1.05-4.5, slow 0.17-0.95 px/d, +-28 deg)."""
    T, H, W = fr['flux'].shape; dt = fr['t'] - fr['tref']; out = []
    lo, hi = FAST_R if regime == 'fast' else SLOW_R
    for v in levels:
        for _ in range(2000):
            rate = np.sqrt(rng.uniform(lo ** 2, hi ** 2)); ang = np.radians(fr['theta0'] + rng.uniform(-CONE, CONE))
            vx, vy = rate * np.cos(ang), rate * np.sin(ang)
            x0, y0 = rng.uniform(6, W - 6), rng.uniform(6, H - 6)
            xs, ys = x0 + vx * dt, y0 + vy * dt
            if ((xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)).mean() < min_on: continue
            if fr['mask'][int(round(y0)), int(round(x0))]: continue
            if any(np.hypot(x0 - o['x0'], y0 - o['y0']) < min_sep for o in out): continue
            out.append(dict(x0=float(x0), y0=float(y0), vx=float(vx), vy=float(vy), V=float(v), flux=float(D.V_to_flux(v)), regime=regime)); break
    return out

def realization_sources(fr, r, seed):
    rng = np.random.default_rng(seed * 1000 + r)
    reg = 'fast' if r % 2 == 0 else 'slow'
    return make_sources(rng, fr, reg, list(rng.permutation(LEVELS)))

def inject_gauss(fr, cube, srcs):
    return D.inject_sources(fr['t'], cube, fr['tref'], srcs)

def inject_epsf(fr, cube, srcs, psfs, factor=2):
    """Empirical PRF = the per-bin Gaia-fitted ePSF (starmodel.fit_and_subtract, node spacing 1/factor px), bilinearly
    sampled exactly as starmodel.design_matrix samples it for a star, normalised to unit total flux per bin."""
    out = cube.copy(); T, H, W = cube.shape; over = int(round(np.sqrt(psfs.shape[1]))); half = 5
    G = psfs.reshape(T, over, over)
    for s in srcs:
        xs = s['x0'] + s['vx'] * (fr['t'] - fr['tref']); ys = s['y0'] + s['vy'] * (fr['t'] - fr['tref'])
        for k in range(T):
            xr, yr = int(round(xs[k])), int(round(ys[k]))
            px = np.arange(max(xr - half, 0), min(xr + half + 1, W)); py = np.arange(max(yr - half, 0), min(yr + half + 1, H))
            if len(px) == 0 or len(py) == 0: continue
            cx = (px - xs[k]) * factor + over // 2; cy = (py - ys[k]) * factor + over // 2
            CX, CY = np.meshgrid(cx, cy); nx = np.floor(CX).astype(int); ny = np.floor(CY).astype(int); fx = CX - nx; fy = CY - ny
            ok = (nx >= 0) & (nx < over - 1) & (ny >= 0) & (ny < over - 1)
            nx, ny = np.clip(nx, 0, over - 2), np.clip(ny, 0, over - 2); g = G[k]
            val = (g[ny, nx] * (1 - fx) * (1 - fy) + g[ny, nx + 1] * fx * (1 - fy) + g[ny + 1, nx] * (1 - fx) * fy + g[ny + 1, nx + 1] * fx * fy) * ok
            # normalise on the full (untruncated) stamp so off-edge flux is lost, as for the Gaussian PRF
            cxf = (np.arange(xr - half, xr + half + 1) - xs[k]) * factor + over // 2; cyf = (np.arange(yr - half, yr + half + 1) - ys[k]) * factor + over // 2
            CXf, CYf = np.meshgrid(cxf, cyf); nxf = np.clip(np.floor(CXf).astype(int), 0, over - 2); nyf = np.clip(np.floor(CYf).astype(int), 0, over - 2)
            fxf, fyf = CXf - nxf, CYf - nyf
            tot = (g[nyf, nxf] * (1 - fxf) * (1 - fyf) + g[nyf, nxf + 1] * fxf * (1 - fyf) + g[nyf + 1, nxf] * (1 - fxf) * fyf + g[nyf + 1, nxf + 1] * fxf * fyf).sum()
            if not np.isfinite(tot) or tot <= 0: continue
            out[k, py[0]:py[-1] + 1, px[0]:px[-1] + 1] += (s['flux'] * val / tot).astype(cube.dtype)
    return out

def recover_local(d, tref, srcs, norm, thr=0.0):
    """exp01 injrec protocol (arms.recover) on an EXP02 prepared cube: local +-0.2 px/d window, 2 px acceptance."""
    cube = build_cube(d, tref, 4.8); rows = []
    g = np.arange(-0.2, 0.2 + 0.02, 0.04)
    for s in srcs:
        vels = np.array([(s['vx'] + a, s['vy'] + b) for a in g for b in g])
        best, bxy, _ = V.search_grid(cube, vels, 6, norm=norm, sample_every=10 ** 9)
        sn = best / norm; bst = -1.0; bd = None
        for j in range(len(vels)):
            for q in range(sn.shape[1]):
                bx, by = bxy[j, q]
                if bx >= 0 and np.hypot(bx - s['x0'], by - s['y0']) <= 2 and sn[j, q] > bst:
                    bst = float(sn[j, q]); bd = (int(bx), int(by), float(vels[j][0]), float(vels[j][1]))
        ok = False
        if bd is not None:
            f, e = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], *bd, tref); ok = bool(P.consistency_ok(f, e)[0])
        rows.append(dict(V=s['V'], regime=s['regime'], sn=bst, seg_ok=ok))
    return rows

def match(dets, srcs, dpx=MATCH_PX, dv=MATCH_V):
    """Truth-blind 1-to-1 matching AFTER the blind search: detections in descending S/N claim the closest unclaimed
    source within hypot(dx,dy)<=2.5 px AND hypot(dvx,dvy)<=0.25 px/d. Returns (per-source det or None, unmatched dets)."""
    got = [None] * len(srcs); un = []
    for d in sorted(dets, key=lambda x: -x['sn']):
        best, bj = None, None
        for j, s in enumerate(srcs):
            if got[j] is not None: continue
            a, b = np.hypot(d['x0'] - s['x0'], d['y0'] - s['y0']), np.hypot(d['vx'] - s['vx'], d['vy'] - s['vy'])
            if a <= dpx and b <= dv:
                q = a / dpx + b / dv
                if best is None or q < best: best, bj = q, j
        if bj is None: un.append(d)
        else: got[bj] = d
    return got, un

# ---------------------------------------------------------------- real/bogus features (exp01 set)
FEATS = ['sn', 'seg_chi2', 'min_seg_z', 'max_seg_share', 'rel_slope', 'offtrack_ratio', 'log_star_dist']
def feats(d, tref, dist, c):
    x, y, vx, vy, sn = c['x0'], c['y0'], c['vx'], c['vy'], c['sn']
    f, e = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], x, y, vx, vy, tref); f, e = np.asarray(f, float), np.asarray(e, float)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    if ok.sum() < 3: return None
    w = 1 / e[ok] ** 2; m = (f[ok] * w).sum() / w.sum(); ch = (((f[ok] - m) ** 2) * w).sum() / (ok.sum() - 1)
    zs = f[ok] / e[ok]; k = np.arange(len(f))[ok]; slope = np.polyfit(k, f[ok], 1)[0] / (abs(m) + 1e-9)
    off = []
    for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
        g, h = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], x + dx, y + dy, vx, vy, tref); g = np.asarray(g, float); h = np.asarray(h, float)
        o = np.isfinite(g) & np.isfinite(h) & (h > 0); off.append(((g[o] / h[o] ** 2).sum() / (1 / h[o] ** 2).sum()) if o.any() else 0.0)
    H, W = dist.shape; xi, yi = int(np.clip(round(x), 0, W - 1)), int(np.clip(round(y), 0, H - 1))
    return [sn, ch, zs.min(), zs.max() / (abs(zs).sum() + 1e-9), slope, np.mean(off) / (abs(m) + 1e-9), np.log1p(dist[yi, xi])]

def in_support(c):
    r = np.hypot(c['vx'], c['vy'])
    return (FAST_R[0] - 0.05 <= r <= FAST_R[1] + 0.05) or (SLOW_R[0] - 0.05 <= r <= SLOW_R[1] + 0.05)

# ---------------------------------------------------------------- V50
def v50(Vs, h):
    from scipy.optimize import minimize
    Vs, h = np.asarray(Vs, float), np.asarray(h, float)
    if len(h) < 5 or h.min() == h.max(): return np.nan
    def nll(p):
        z = np.clip((Vs - p[0]) * p[1], -30, 30); pr = np.clip(1 / (1 + np.exp(z)), 1e-9, 1 - 1e-9)
        return -(h * np.log(pr) + (1 - h) * np.log(1 - pr)).sum()
    r = min((minimize(nll, [m, 3.], method='Nelder-Mead') for m in (20.4, 21.0, 21.6, 22.2)), key=lambda o: o.fun)
    return float(r.x[0]) if r.x[1] > 0 and 18.5 < r.x[0] < 24.5 else np.nan

def paired_boot(V_, real, H, ref=None, nb=300, seed=7):
    """H: dict name->hit array (same injections). Paired bootstrap over realisations. Returns per-name V50, CI, dV50 vs ref + CI."""
    rng = np.random.default_rng(seed); ids = np.unique(real); idx = {r: np.where(real == r)[0] for r in ids}
    pts = {a: v50(V_, H[a]) for a in H}; boots = []
    for _ in range(nb):
        s = np.concatenate([idx[r] for r in rng.choice(ids, len(ids))]); boots.append({a: v50(V_[s], H[a][s]) for a in H})
    out = {}
    for a in H:
        b = np.array([x[a] for x in boots]); o = dict(V50=pts[a], V50_ci=_ci(b), n=int(len(H[a])), recall=float(np.mean(H[a])))
        if ref and a != ref:
            dd = np.array([x[a] - x[ref] for x in boots]); o.update(dV50=pts[a] - pts[ref], dV50_ci=_ci(dd))
        out[a] = o
    return out, boots

def _ci(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) > 20 else [None, None]

def dump(obj, p):
    json.dump(obj, open(p, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else (o.tolist() if hasattr(o, 'tolist') else str(o)))
