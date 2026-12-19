"""Hash-chained experiment ledger (JSONL). Entry: seq (contiguous from 0), ts (UTC ISO), prev (sha256 of previous line's
canonical bytes, 64 zeros for seq 0), kind in {prereg,result,note}, exp id, payload. Rules enforced by verify():
 contiguous seq, UTC ts monotone, prev chain intact, every `result` for an exp is preceded by a `prereg` for it,
 result verdict in {keep,discard,inconclusive,null}.
usage: python experiments/ledger.py verify|append <kind> <exp> '<json payload>'"""
import sys, json, hashlib, datetime, os
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'LEDGER.jsonl')
VERDICTS = {'keep', 'discard', 'inconclusive', 'null'}
KINDS = {'prereg', 'result', 'note'}
ZERO = '0' * 64
def _h(line): return hashlib.sha256(line.encode()).hexdigest()
def _lines(path=PATH):
    return [l.rstrip('\n') for l in open(path)] if os.path.exists(path) else []
def append(kind, exp, payload, path=PATH):
    assert kind in KINDS
    L = _lines(path)
    if kind == 'result':
        assert payload.get('verdict') in VERDICTS, 'bad verdict'
        assert any(json.loads(l)['kind'] == 'prereg' and json.loads(l)['exp'] == exp for l in L), 'result before prereg'
    e = dict(seq=len(L), ts=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'),
             prev=_h(L[-1]) if L else ZERO, kind=kind, exp=exp, payload=payload)
    with open(path, 'a') as f: f.write(json.dumps(e, sort_keys=True, separators=(',', ':')) + '\n')
    return e
def verify(path=PATH):
    L = _lines(path); seen = set(); last_ts = ''
    for i, l in enumerate(L):
        e = json.loads(l)
        assert e['seq'] == i, f'seq gap at {i}'
        assert e['prev'] == (_h(L[i - 1]) if i else ZERO), f'chain broken at {i}'
        assert e['ts'].endswith('Z') and e['ts'] >= last_ts, f'ts bad at {i}'; last_ts = e['ts']
        assert e['kind'] in KINDS
        if e['kind'] == 'prereg': seen.add(e['exp'])
        if e['kind'] == 'result':
            assert e['exp'] in seen, f'result before prereg at {i}'
            assert e['payload'].get('verdict') in VERDICTS, f'bad verdict at {i}'
    return len(L)
if __name__ == '__main__':
    if sys.argv[1] == 'verify': print('OK', verify(), 'entries')
    else: print(append(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))['seq'])
