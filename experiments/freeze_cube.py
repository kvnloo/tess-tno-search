"""Freeze the real S19 1-4 tile (381,1739) used in results/tno2_s19_381_1739.json: TESScut stream (3-h bins),
Gaia DR3 star model (repo's starmodel.query_gaia with GAVO fallback), preprocess -> scratch/frozen_s19_tno2.npz + sha256."""
import sys, os, json, hashlib, time, numpy as np
sys.path.insert(0, 'src')
import stream_cut, pipeline as P, starmodel as S
from run_search import reflex_direction
from astropy.time import Time
RA, DEC, SECTOR = 78.664330, 38.937002, 19
t0 = time.time()
d = stream_cut.fetch(SECTOR, RA, DEC, ny=80, nx=120, timeout=(30, 120), retries=3)
tmp = 'scratch/s19_raw_binned.npz'; stream_cut.save(d, tmp)
t, flux, wcs, hdr = P.load_cutout(tmp)
T0, H, W = flux.shape; tref = 0.5 * (t.min() + t.max())
theta0, rate50 = reflex_direction(wcs, H, W, tref)
g = S.query_gaia(wcs, H, W, 'scratch/gaia_s19_381_1739_G20.json', gmax=20.0)
yr = Time(tref + 2457000.0, format='jd').jyear
x, y, tm = S.star_positions(g, wcs, yr)
A, prior, over = S.design_matrix(x, y, tm, H, W)
mask = P.bright_star_mask(x, y, tm, H, W)
np.savez_compressed('scratch/frozen_s19_tno2.npz', t=t, flux=flux, hdr0=str(hdr.tostring()), hdr2=d['hdr2'].tostring(),
    gaia_x=x, gaia_y=y, gaia_T=tm, star_mask=mask, tref=tref, theta0=theta0, rate50=rate50, ra=RA, dec=DEC, sector=SECTOR)
h = hashlib.sha256(open('scratch/frozen_s19_tno2.npz', 'rb').read()).hexdigest()
open('scratch/frozen_s19_tno2.sha256', 'w').write(h + '\n')
print('shape', flux.shape, 'nframes', d['nframes'], 'bytes', d['bytes'], 'sha256', h, 'secs', round(time.time() - t0))
