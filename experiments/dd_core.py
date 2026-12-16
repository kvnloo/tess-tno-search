"""Shared Dry-Dock core: load frozen real S19 1-4 cube, preprocess (exact replica of pipeline.preprocess split in two so that
the expensive Gaia star-model fit is done once and injections are added to the star-subtracted cube), arms, injection helpers."""
import sys, os, json, hashlib, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pipeline as P, starmodel as S, fastsearch as F
from scipy import ndimage
SCR = os.path.join(ROOT, 'scratch')
FROZEN = os.path.join(SCR, 'frozen_s19_tno2.npz')
ZP, VMT = 20.44, 0.45
flux_to_V = lambda f: ZP - 2.5 * np.log10(f) + VMT
V_to_flux = lambda V: 10 ** (-(V - ZP - VMT) / 2.5)
TNO2 = dict(x0=109, y0=36, vx=-2.64, vy=0.04)          # blind S19 detection recorded in docs/NOTEBOOK.md / results/tno2_s19_381_1739.json

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def load_frozen():
    z = np.load(FROZEN)
    from astropy.io import fits
    from astropy.wcs import WCS
    wcs = WCS(fits.Header.fromstring(str(z['hdr2'])))
    return dict(t=z['t'], flux=z['flux'], wcs=wcs, gx=z['gaia_x'], gy=z['gaia_y'], gT=z['gaia_T'], mask=z['star_mask'],
                tref=float(z['tref']), theta0=float(z['theta0']), rate50=float(z['rate50']))

def starsub(fr, cache=os.path.join(SCR, 'starsub.npy')):
    """Gaia ePSF star-model subtraction on the raw binned cube (the slow part of preprocess); cached, deterministic."""
    if os.path.exists(cache): return np.load(cache)
    T, H, W = fr['flux'].shape
    A, prior, _ = S.design_matrix(fr['gx'], fr['gy'], fr['gT'], H, W)
    fb, _ = S.fit_and_subtract(fr['flux'], A, prior)
    np.save(cache, fb); return fb

def preprocess_sub(t, fb_sub, ref, mask, k_pca=12, hp_size=15, pix_clip=30.0):
    """pipeline.preprocess from the star-subtracted cube on (donut=False). Returns dict with unfiltered `res`, filtered `img`."""
    res = fb_sub - np.median(fb_sub, 0)
    res = P.pca_star_detrend(res, ref, k=k_pca)
    res = P.clean(res, hp_size=hp_size)
    res[:, mask] = 0.0
    return finish(t, res, mask, pix_clip)

def finish(t, res_pre, mask, pix_clip=30.0):
    """weights + matched filter (second half of pipeline.preprocess)."""
    ok, sig_t, pix = P.weights(res_pre, pix_clip=pix_clip)
    pix[mask] = np.inf
    tb, res = t[ok], res_pre[ok]
    img = P.matched_filter(res)
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
    sig = np.array([mad(im) for im in img], dtype=np.float32)
    pn = pix / np.median(pix[np.isfinite(pix)])
    return dict(tb=tb, res=res, img=img, sig=sig, pix=pn, sig_res=sig_t[ok].astype(np.float32), res_pre=res_pre, ok=ok)

def inject_sources(t, fb_sub, tref, srcs):
    out = fb_sub
    for s in srcs:
        out = P.inject(t, out, s['x0'], s['y0'], s['vx'], s['vy'], tref, s['flux'])
    return out

def make_sources(rng, H, W, tref, t, n, vlist, theta0, rate_rng=(1.5, 4.0), cone=25.0, mask=None, min_sep=18):
    """Random moving sources with CRN: caller supplies rng seed. Keeps source on-chip >=85% of bins."""
    dt = t - tref; out = []
    for v in vlist[:n]:
        for _ in range(500):
            rate = rng.uniform(*rate_rng); ang = np.radians(theta0 + rng.uniform(-cone, cone))
            vx, vy = rate * np.cos(ang), rate * np.sin(ang)
            x0, y0 = rng.uniform(8, W - 8), rng.uniform(8, H - 8)
            xs, ys = x0 + vx * dt, y0 + vy * dt
            on = ((xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)).mean()
            if on < 0.85: continue
            if mask is not None and mask[int(round(y0)), int(round(x0))]: continue
            if any(np.hypot(x0 - o['x0'], y0 - o['y0']) < min_sep for o in out): continue
            out.append(dict(x0=float(x0), y0=float(y0), vx=float(vx), vy=float(vy), V=float(v), flux=float(V_to_flux(v)))); break
    return out
