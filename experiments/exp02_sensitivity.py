"""EXP02 post-Test SENSITIVITY DIAGNOSTICS (declared in ledger note seq 10 before the Test read; added after the prereg froze,
so they carry NO verdict and never alter the preregistered verdicts in exp02_test.json).
D1 bootstrap support (finite replicates per Gate 1/2 CI), D2 promotion_eligible, D3 cache binding audit.
Reads only scratch/exp02/exp02_test_raw.pkl, the frozen results and file metadata; never reads a tile.
usage: python experiments/exp02_sensitivity.py"""
import os, sys, json, glob, pickle, hashlib, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp02_core as E
from exp02_analyze import boot_set, sub, ARMN, A0, A3
NB, MIN_FRAC = 300, 0.95
HERE = os.path.dirname(os.path.abspath(__file__))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()

def support(boots, a, ref=None):
    b = np.array([x[a] - (x[ref] if ref else 0.0) for x in boots]); n = int(np.isfinite(b).sum())
    return dict(finite=n, of=len(b), weak=n < MIN_FRAC * len(b), ci_missing=n <= 20)

R = pickle.load(open(os.path.join(E.SCR, 'exp02_test_raw.pkl'), 'rb'))['R']
T = json.load(open(os.path.join(E.RES, 'exp02_test.json'))); cuts = R['cuts']
hitc = lambda a: (lambda x: x['sn'] >= cuts[a])
out = dict(label='SENSITIVITY DIAGNOSTIC: post-prereg, no verdict', declared_ledger_note_seq=10, min_finite_frac=MIN_FRAC)

# ---- D1: replicate support (bootstraps are deterministic: same seed, same draws as exp02_analyze)
g1 = {}
for reg in ('fast', 'slow'):
    loc = [dict(x, kind='local') for x in sub(R['local'], arm=A3, regime=reg) if x['r'] < R['cfg']['R_e2e']]
    e2e = [dict(x, kind='e2e') for x in sub(R['e2e'], arm=A3, regime=reg)]
    _, b = boot_set(loc + e2e, 'kind', ['local', 'e2e'], hitc(A3), ref='e2e'); g1[f'{reg}|local_minus_e2e'] = support(b, 'local', 'e2e')
    _, b = boot_set(sub(R['eprf'], regime=reg), 'mode', ['post', 'pre'], hitc(A3), ref='pre'); g1[f'{reg}|eprf_post_minus_pre'] = support(b, 'post', 'pre')
g2 = {}
for proto, rows in (('local', R['local']), ('e2e', R['e2e'])):
    _, b = boot_set(rows, 'arm', ARMN, lambda x: x['sn'] >= cuts[x['arm']], ref=A0)
    for a in ARMN[1:]: g2[f'{proto}|{a}_minus_arm0'] = support(b, a, A0)
    g2[f'{proto}|arm3c_minus_arm3'] = support(b, 'arm3c_winsor_subpixel_psf', A3)
g1_verdict = T['gate1']['verdict'][0]; g1_weak = any(v['weak'] or v['ci_missing'] for v in g1.values())
out['D1_bootstrap_support'] = dict(gate1=g1, gate2_all_scope=g2, gate1_verdict=g1_verdict,
                                   gate1_keep_weak_support=bool(g1_verdict == 'keep' and g1_weak))

# ---- D2: promotion eligibility (separate from, and never overriding, the preregistered verdicts)
g1_ok = g1_verdict == 'keep' and not g1_weak
v2 = {a: v[0] for a, v in T['gate2']['verdicts'].items()}
pe = {a: bool(v2[a] == 'keep' and g1_ok) for a in ('arm3_subpixel_psf', 'arm3a_bilinear_only', 'arm3b_postfilter_only')}
pe['arm3c_winsor_subpixel_psf'] = bool(v2['arm3c_winsor_subpixel_psf'] == 'keep' and g1_ok and pe['arm3_subpixel_psf'])
pe['gate3_real_bogus_logreg'] = bool(T['gate3']['verdict'][0] == 'keep' and g1_ok)
out['D2_promotion_eligible'] = dict(rule='verdict==keep AND gate1==keep with full bootstrap support (arm3c also needs arm3 eligible)',
                                    gate1_valid=g1_ok, preregistered_verdicts=dict(gate1=g1_verdict, gate2=v2, gate3=T['gate3']['verdict'][0]), promotion_eligible=pe)

# ---- D3: cache binding audit
led = [json.loads(l) for l in open(os.path.join(HERE, 'LEDGER.jsonl'))]
pre = next(e for e in led if e['kind'] == 'prereg' and e['exp'] == 'exp02')
pre_t = datetime.datetime.fromisoformat(pre['ts'].replace('Z', '+00:00')).timestamp()
code_now = {f: sha(os.path.join(HERE, f)) for f in pre['payload']['code_sha256']}
core_mt = os.path.getmtime(os.path.join(HERE, 'exp02_core.py'))
ck = [p for p in sorted(glob.glob(os.path.join(E.SCR, 'ck', '*.pkl'))) if not os.path.basename(p).startswith('smoke_')]
npz = sorted(glob.glob(os.path.join(E.SCR, '*_starsub.npz')))
ck_rows = [dict(file=os.path.basename(p), mtime=iso(os.path.getmtime(p)), sha256=sha(p), after_prereg=os.path.getmtime(p) > pre_t) for p in ck]
npz_rows = [dict(file=os.path.basename(p), mtime=iso(os.path.getmtime(p)), sha256=sha(p), after_core_code=os.path.getmtime(p) > core_mt) for p in npz]
out['D3_cache_binding'] = dict(prereg_seq=pre['seq'], prereg_ts=pre['ts'], code_sha_matches_prereg=code_now == pre['payload']['code_sha256'],
                               exp02_core_mtime=iso(core_mt), ck=ck_rows, starsub_npz=npz_rows,
                               all_ck_after_prereg=all(r['after_prereg'] for r in ck_rows), all_npz_after_core=all(r['after_core_code'] for r in npz_rows),
                               test_tiles_starsub_before_test_pass=[r['file'] for r in npz_rows if r['file'].startswith('test_') and r['mtime'] < next((e['ts'] for e in led if e['kind'] == 'note' and 'Test pass start' in e['payload'].get('what', '')), '0')],
                               disclosed='pc_tno2_s19 starsub cache was created by the unscored C-parity check (exp01 frozen cube; no search or matching) and reused by the Test pass')
out['D3_cache_binding']['pass'] = bool(out['D3_cache_binding']['code_sha_matches_prereg'] and out['D3_cache_binding']['all_ck_after_prereg']
                                       and out['D3_cache_binding']['all_npz_after_core'] and not out['D3_cache_binding']['test_tiles_starsub_before_test_pass'])
E.dump(out, os.path.join(E.RES, 'exp02_sensitivity.json'))
print(json.dumps(dict(D1_g1=g1, gate1_keep_weak_support=out['D1_bootstrap_support']['gate1_keep_weak_support'], D2=pe, D3_pass=out['D3_cache_binding']['pass'],
                      n_ck=len(ck_rows), n_npz=len(npz_rows)), indent=1))
