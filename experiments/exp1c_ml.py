"""Exp 1C: real/bogus on arm0 candidates. Pos = injected recoveries (S/N>=5.5, CRN realisations 0..47), Neg = real-cube time-reversed control peaks S/N>=5.5.
No velocity/position features. Spatial-quadrant cross-fit (leak-free by construction)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_core as D, arms as A, pipeline as P
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
fr = D.load_frozen(); fb = D.starsub(fr); ref = np.median(fr['flux'], 0)
fl = A.ARMS['arm0_baseline']; dist = distance_transform_edt(~fr['mask'].astype(bool)) if fr['mask'].dtype != bool else distance_transform_edt(~fr['mask'])
H, W = dist.shape
def feats(d, tref, x, y, vx, vy, sn):
    f, e = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], x, y, vx, vy, tref); f, e = np.asarray(f, float), np.asarray(e, float)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    if ok.sum() < 3: return None
    w = 1 / e[ok] ** 2; m = (f[ok] * w).sum() / w.sum(); ch = (((f[ok] - m) ** 2) * w).sum() / (ok.sum() - 1)
    zs = f[ok] / e[ok]; k = np.arange(len(f))[ok]; slope = np.polyfit(k, f[ok], 1)[0] / (abs(m) + 1e-9)
    off = []
    for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
        g, h = P.segment_fluxes(d['tb'], d['img'], d['sig'], d['pix'], x + dx, y + dy, vx, vy, tref); g = np.asarray(g, float); h = np.asarray(h, float)
        o = np.isfinite(g) & np.isfinite(h) & (h > 0); off.append(((g[o] / h[o] ** 2).sum() / (1 / h[o] ** 2).sum()) if o.any() else 0.0)
    xi, yi = int(np.clip(round(x), 0, W - 1)), int(np.clip(round(y), 0, H - 1))
    return [sn, ch, zs.min(), zs.max() / (abs(zs).sum() + 1e-9), slope, np.mean(off) / (abs(m) + 1e-9), np.log1p(dist[yi, xi])]
NAMES = ['sn', 'seg_chi2', 'min_seg_z', 'max_seg_share', 'rel_slope', 'offtrack_ratio', 'log_star_dist']
d0 = A.prepare(fl, D.preprocess_sub(fr['t'], fb, ref, fr['mask']), fr['mask'])
bl = A.blind(d0, fr['theta0'], fr['tref'], thr=5.5)
Xn, Gn = [], []
for c in bl['control']:
    v = feats(d0, fr['tref'], c['x0'], c['y0'], c['vx'], c['vy'], c['sn'])
    if v: Xn.append(v); Gn.append(int(c['x0'] >= W / 2) + 2 * int(c['y0'] >= H / 2))
t2 = A._match_tno2(bl['search']); x2 = np.array(feats(d0, fr['tref'], t2['x0'], t2['y0'], t2['vx'], t2['vy'], t2['sn']))
rec = json.load(open('experiments/results/exp1b_arm0_baseline.json'))['recovery']
byreal = {}
for r in rec:
    if r['sn'] >= 5.5 and r['cand']: byreal.setdefault(r['real'], []).append(r)
Xp, Gp = [], []
for r, rows in sorted(byreal.items()):
    srcs, b2 = A.realization(r, fb, fr); d2 = A.prepare(fl, b2, fr['mask'])
    for row in rows:
        bx, by, vx, vy = row['cand']; v = feats(d2, fr['tref'], bx, by, vx, vy, row['sn'])
        if v: Xp.append(v); Gp.append(int(row['x0'] >= W / 2) + 2 * int(row['y0'] >= H / 2))
Xn, Xp, Gn, Gp = map(np.array, (Xn, Xp, Gn, Gp)); print('pos', len(Xp), 'neg', len(Xn), 'neg/quadrant', np.bincount(Gn, minlength=4), 'pos/quadrant', np.bincount(Gp, minlength=4))
X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]; G = np.r_[Gp, Gn]
def mk(kind): return (make_pipeline(StandardScaler(), LR(C=1.0, max_iter=2000, class_weight='balanced')) if kind == 'logreg' else HGB(max_depth=3, learning_rate=0.05, max_iter=150, class_weight='balanced', random_state=0))
def op(score, y, rec=0.95):
    thr = np.quantile(score[y == 1], 1 - rec); return thr, int(((score >= thr) & (y == 0)).sum()), float(((score >= thr) & (y == 1)).sum() / (y == 1).sum())
out = dict(n_pos=len(Xp), n_neg=len(Xn), features=NAMES, neg_per_quadrant=np.bincount(Gn, minlength=4).tolist(), pos_per_quadrant=np.bincount(Gp, minlength=4).tolist())
sn_score = X[:, 0]; thr, nfa, rc = op(sn_score, y); out['sn_only'] = dict(auc=roc_auc_score(y, sn_score), ap=average_precision_score(y, sn_score), neg_at_95=nfa, recall=rc)
segrule = (X[:, 1] < 2.5).astype(float) + 1e-3 * X[:, 0]; thr, nfa, rc = op(segrule, y); out['sn_plus_seg_rule'] = dict(auc=roc_auc_score(y, segrule), ap=average_precision_score(y, segrule), neg_at_95=nfa, recall=rc)
for kind in ('hgb', 'logreg'):
    oof = np.zeros(len(y)); folds = []; t2s = []
    for q in range(4):
        te = G == q; tr = ~te
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2: folds.append(None); continue
        m = mk(kind).fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        folds.append(dict(q=q, auc=roc_auc_score(y[te], oof[te]), n_pos=int(y[te].sum()), n_neg=int((1 - y[te]).sum())))
        t2s.append(float(m.predict_proba(x2[None])[0, 1]))
    thr, nfa, rc = op(oof, y); base_n = out['sn_only']['neg_at_95']
    full = mk(kind).fit(X, y); s2 = float(full.predict_proba(x2[None])[0, 1]); pos_med = float(np.median(oof[y == 1])); pct = float((oof[y == 1] < np.mean(t2s)).mean())
    out[kind] = dict(pooled_auc=roc_auc_score(y, oof), pooled_ap=average_precision_score(y, oof), folds=folds, neg_at_95recall=nfa, recall=rc,
                     far_reduction_vs_sn=1 - nfa / base_n if base_n else None, tno2_oos_fold_scores=t2s, tno2_mean_oos=float(np.mean(t2s)), tno2_full_model=s2,
                     tno2_pct_of_positives_below=pct, tno2_above_thr=bool(np.mean(t2s) >= thr), thr=float(thr))
# leak audit: velocity/position only
Xv = np.r_[[[r['vx'], r['vy']] for rows in byreal.values() for r in rows][:len(Xp)], [[c['vx'], c['vy']] for c in bl['control']][:len(Xn)]]
if len(Xv) == len(y):
    oofv = np.zeros(len(y))
    for q in range(4):
        te = G == q
        if len(set(y[~te])) > 1 and len(set(y[te])) > 1: oofv[te] = HGB(max_depth=3, random_state=0).fit(Xv[~te], y[~te]).predict_proba(Xv[te])[:, 1]
    out['leak_audit_velocity_only_auc'] = roc_auc_score(y, oofv)
print(json.dumps(out, indent=1, default=float)); json.dump(out, open('experiments/results/exp1c.json', 'w'), indent=1, default=float)
