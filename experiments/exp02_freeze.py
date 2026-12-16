"""EXP02: freeze every tile used by EXP02 (TESScut stream, 3-h bins, Gaia DR3 G<20 star model inputs, bright-star mask,
reflex direction), exactly as experiments/freeze_cube.py did for the S19 TNO-2 tile, then write the frozen manifest.
Runs ONLY inside the boat.dev sandbox (network + CPU).  usage: python experiments/exp02_freeze.py [tile_id ...] | --manifest
The S19 TNO-2 tile is NOT re-fetched: scratch/frozen_s19_tno2.npz is reused after verifying its exp01 sha256."""
import sys, os, json, hashlib, time, shutil, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
OUT = os.path.join(ROOT, 'scratch', 'exp02'); os.makedirs(OUT, exist_ok=True)
EXP01_S19_SHA = '8412ccb87516909403d6511fb9b912e5931acb570b2ed381ec543d80a8dd6f02'
# tile_id: (split, field_type, sector, ra, dec, camera, ccd)
TILES = {
    'train_crowded_cyg_s14':   ('train', 'crowded', 14, 305.0000, 40.0000, 1, 1),
    'train_sparse_s003':       ('train', 'sparse',   3, 18.4646,   0.2577, 1, 3),
    'cal_crowded_cas_s18':     ('cal',   'crowded', 18, 20.0000,  60.0000, 2, 2),
    'cal_sparse_s042':         ('cal',   'sparse',  42, 30.7893,  12.5124, 3, 3),
    'test_crowded_chaos_s19':  ('test',  'crowded', 19, 84.849460, 30.566910, 1, 4),
    'test_sparse_s045':        ('test',  'sparse',  45, 135.4646, 16.9129, 3, 2),
    'pc_tno2_s19':             ('posctrl', 'tno2',  19, 78.664330, 38.937002, 1, 4),
    'pc_tno2_s59':             ('posctrl', 'tno2',  59, 82.090553, 38.870447, 1, 4),
    'pc_tno2_s73':             ('posctrl', 'tno2',  73, 82.927795, 38.820363, 1, 3),
}
# TNO-2 blind detections (x0, y0 at tref, vx, vy px/d) recorded before EXP02 (S19: results/tno2_s19_381_1739.json; S59/S73 scan logs)
TNO2 = {'pc_tno2_s19': dict(x0=109, y0=36, vx=-2.64, vy=0.04), 'pc_tno2_s59': dict(x0=60, y0=39, vx=-2.72, vy=-0.04),
        'pc_tno2_s73': dict(x0=59, y0=40, vx=-2.72, vy=-0.08)}

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def path(tid): return os.path.join(OUT, tid + '.npz')

def freeze(tid):
    import stream_cut, pipeline as P, starmodel as S
    from run_search import reflex_direction
    from astropy.time import Time
    split, ft, sec, ra, dec, cam, ccd = TILES[tid]
    if tid == 'pc_tno2_s19':
        src = os.path.join(ROOT, 'scratch', 'frozen_s19_tno2.npz'); h = sha256(src)
        assert h == EXP01_S19_SHA, ('S19 frozen cube sha mismatch', h)
        shutil.copyfile(src, path(tid)); print(tid, 'reused exp01 frozen cube', h, flush=True); return
    t0 = time.time()
    d = stream_cut.fetch(sec, ra, dec, ny=80, nx=120, timeout=(30, 180), retries=4, verbose=False)
    tmp = os.path.join(OUT, tid + '_raw_binned.npz'); stream_cut.save(d, tmp)
    t, flux, wcs, hdr = P.load_cutout(tmp)
    T0, H, W = flux.shape; tref = 0.5 * (t.min() + t.max())
    theta0, rate50 = reflex_direction(wcs, H, W, tref)
    g = S.query_gaia(wcs, H, W, os.path.join(OUT, tid + '_gaia_G20.json'), gmax=20.0)
    yr = Time(tref + 2457000.0, format='jd').jyear
    x, y, tm = S.star_positions(g, wcs, yr)
    mask = P.bright_star_mask(x, y, tm, H, W)
    np.savez_compressed(path(tid), t=t, flux=flux, hdr0=str(hdr.tostring()), hdr2=d['hdr2'].tostring(), gaia_x=x, gaia_y=y,
                        gaia_T=tm, star_mask=mask, tref=tref, theta0=theta0, rate50=rate50, ra=ra, dec=dec, sector=sec)
    print(tid, 'shape', flux.shape, 'nframes', d['nframes'], 'ngaia', len(x), 'sha256', sha256(path(tid)), 'secs', round(time.time() - t0), flush=True)

def manifest():
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_area
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    rows = []
    for tid, (split, ft, sec, ra, dec, cam, ccd) in TILES.items():
        z = np.load(path(tid)); wcs = WCS(fits.Header.fromstring(str(z['hdr2'])))
        T, H, W = z['flux'].shape
        rc, dc = wcs.pixel_to_world_values(W / 2, H / 2)
        c = SkyCoord(float(rc) * u.deg, float(dc) * u.deg)
        usable = float(proj_plane_pixel_area(wcs) * (~z['star_mask'].astype(bool)).sum())
        rows.append(dict(tile_id=tid, split=split, field_type=ft, sector=int(sec), camera=cam, ccd=ccd, ra=float(rc), dec=float(dc),
                         req_ra=ra, req_dec=dec, gal_b_deg=round(float(c.galactic.b.deg), 3), usable_deg2=round(usable, 5),
                         shape=[int(T), int(H), int(W)], n_gaia=int(len(z['gaia_x'])), theta0=float(z['theta0']), rate50=float(z['rate50']),
                         tref=float(z['tref']), sha256=sha256(path(tid)), tno2=TNO2.get(tid)))
    # disjointness: centres of different splits > 5 deg apart; train/cal/test > 5 deg from every TNO-2 tile
    C = {r['tile_id']: SkyCoord(r['ra'] * u.deg, r['dec'] * u.deg) for r in rows}
    seps = []
    for a in rows:
        for b in rows:
            if a['tile_id'] < b['tile_id'] and a['split'] != b['split']:
                s = float(C[a['tile_id']].separation(C[b['tile_id']]).deg); seps.append((a['tile_id'], b['tile_id'], round(s, 3)))
    min_sep = min(s for _, _, s in seps)
    checks = dict(min_cross_split_sep_deg=min_sep, cross_split_sep_ok=bool(min_sep > 5.0),
                  b_ok={r['tile_id']: bool((r['field_type'] != 'crowded' or abs(r['gal_b_deg']) < (10 if r['split'] == 'test' else 15)) and
                                           (r['field_type'] != 'sparse' or abs(r['gal_b_deg']) > 25)) for r in rows})
    checks['all_b_ok'] = all(checks['b_ok'].values())
    man = dict(exp='exp02', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host='boat.dev large (linux x86_64)',
               cube_recipe='stream_cut.fetch(sector, ra, dec, ny=80, nx=120) 3-h bins; Gaia DR3 G<20 (starmodel.query_gaia); bright_star_mask Tmag<8',
               usable_deg2_def='proj_plane_pixel_area(wcs) * (~star_mask).sum()', tiles=rows, cross_split_separations_deg=seps, checks=checks)
    json.dump(man, open(os.path.join(ROOT, 'experiments', 'exp02_frozen_manifest.json'), 'w'), indent=1)
    for r in rows: print(r['tile_id'], r['split'], r['field_type'], r['sector'], '%.4f %.4f' % (r['ra'], r['dec']), 'b=%.2f' % r['gal_b_deg'],
                         'A=%.4f' % r['usable_deg2'], r['shape'], r['n_gaia'], r['sha256'][:16])
    print(json.dumps(checks))

if __name__ == '__main__':
    if '--manifest' in sys.argv: manifest()
    else:
        for tid in (sys.argv[1:] or list(TILES)):
            for a in range(3):
                try: freeze(tid); break
                except Exception as e: print(tid, 'attempt', a, 'failed', repr(e)[:200], flush=True); time.sleep(20)
